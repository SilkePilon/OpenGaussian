use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::progress::parse_line;
use crate::{Matcher, SfmBinaries, SfmError, SfmEvent, SfmPhase, SfmResult};

const STDERR_TAIL_LINES: usize = 20;

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp"];

pub async fn run_sfm(
    bins: &SfmBinaries,
    images_dir: &Path,
    database: &Path,
    sparse_out: &Path,
    matcher: Matcher,
    events: mpsc::Sender<SfmEvent>,
    cancel: CancellationToken,
) -> Result<SfmResult, SfmError> {
    let total = count_input_images(images_dir)?;
    if !crate::discover::supports_global_mapper(&bins.colmap) {
        return Err(SfmError::ColmapTooOld);
    }
    tokio::fs::create_dir_all(sparse_out).await?;

    tracing::info!(images = total, "starting SfM pipeline");

    let mut cmd = Command::new(&bins.colmap);
    crate::gpu::apply_offload(&mut cmd);
    cmd.arg("feature_extractor")
        .arg("--database_path")
        .arg(database)
        .arg("--image_path")
        .arg(images_dir)
        .arg("--ImageReader.single_camera")
        .arg("1")
        .arg("--ImageReader.camera_model")
        .arg("OPENCV");
    run_phase(cmd, SfmPhase::Features, &events, &cancel).await?;

    let matcher_cmd = match matcher {
        Matcher::Sequential => "sequential_matcher",
        Matcher::Exhaustive => "exhaustive_matcher",
    };
    let mut cmd = Command::new(&bins.colmap);
    crate::gpu::apply_offload(&mut cmd);
    cmd.arg(matcher_cmd).arg("--database_path").arg(database);
    run_phase(cmd, SfmPhase::Matching, &events, &cancel).await?;

    let mut cmd = Command::new(&bins.colmap);
    cmd.arg("global_mapper")
        .arg("--database_path")
        .arg(database)
        .arg("--image_path")
        .arg(images_dir)
        .arg("--output_path")
        .arg(sparse_out);
    run_phase(cmd, SfmPhase::Mapping, &events, &cancel).await?;

    let registered = count_registered(&sparse_out.join("0").join("images.bin")).await?;
    tracing::info!(registered, total, "SfM pipeline finished");

    if registered < 3 || u64::from(registered) * 5 < u64::from(total) {
        return Err(SfmError::TooFewRegistered { registered, total });
    }
    Ok(SfmResult { registered, total })
}

fn count_input_images(images_dir: &Path) -> Result<u32, SfmError> {
    let mut count = 0u32;
    for entry in std::fs::read_dir(images_dir)? {
        let path = entry?.path();
        let is_image = path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()));
        if is_image {
            count += 1;
        }
    }
    Ok(count)
}

async fn count_registered(images_bin: &Path) -> Result<u32, SfmError> {
    let file = tokio::fs::File::open(images_bin).await?;
    let images = colmap_reader::read_images(BufReader::new(file), true, false).await?;
    Ok(images.len() as u32)
}

async fn run_phase(
    mut cmd: Command,
    phase: SfmPhase,
    events: &mpsc::Sender<SfmEvent>,
    cancel: &CancellationToken,
) -> Result<(), SfmError> {
    if cancel.is_cancelled() {
        return Err(SfmError::Cancelled);
    }

    tracing::info!(%phase, ?cmd, "spawning");
    send(events, cancel, SfmEvent::Phase(phase)).await?;

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn()?;

    let mut stdout = BufReader::new(child.stdout.take().expect("stdout piped")).lines();
    let mut stderr = BufReader::new(child.stderr.take().expect("stderr piped")).lines();
    let (mut stdout_done, mut stderr_done) = (false, false);
    let mut tail: VecDeque<String> = VecDeque::with_capacity(STDERR_TAIL_LINES);

    loop {
        let step: Result<(), SfmError> = tokio::select! {
            _ = cancel.cancelled() => Err(SfmError::Cancelled),
            line = stdout.next_line(), if !stdout_done => match line {
                Ok(Some(line)) => forward_line(&line, events, cancel).await,
                Ok(None) => {
                    stdout_done = true;
                    Ok(())
                }
                Err(err) => Err(err.into()),
            },
            line = stderr.next_line(), if !stderr_done => match line {
                Ok(Some(line)) => {
                    if tail.len() == STDERR_TAIL_LINES {
                        tail.pop_front();
                    }
                    tail.push_back(line.clone());
                    forward_line(&line, events, cancel).await
                }
                Ok(None) => {
                    stderr_done = true;
                    Ok(())
                }
                Err(err) => Err(err.into()),
            },
            status = child.wait(), if stdout_done && stderr_done => {
                let status = status?;
                if !status.success() {
                    tracing::warn!(%phase, %status, "subprocess failed");
                    return Err(SfmError::ProcessFailed {
                        phase,
                        stderr_tail: tail.make_contiguous().join("\n"),
                    });
                }
                return Ok(());
            }
        };

        if let Err(err) = step {
            tracing::info!(%phase, %err, "stopping; killing child");
            child.kill().await.ok();
            return Err(err);
        }
    }
}

async fn forward_line(
    line: &str,
    events: &mpsc::Sender<SfmEvent>,
    cancel: &CancellationToken,
) -> Result<(), SfmError> {
    if let Some((done, total)) = parse_line(line) {
        send(events, cancel, SfmEvent::Progress { done, total }).await?;
    }
    send(events, cancel, SfmEvent::Log(line.to_owned())).await
}

async fn send(
    events: &mpsc::Sender<SfmEvent>,
    cancel: &CancellationToken,
    event: SfmEvent,
) -> Result<(), SfmError> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(SfmError::Cancelled),
        result = events.send(event) => {
            let _ = result;
            Ok(())
        }
    }
}
