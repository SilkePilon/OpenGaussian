//! Async pipeline runner: feature extraction → matching → mapping.
//!
//! Each phase spawns a subprocess ([COLMAP] twice, then [GLOMAP]), merges
//! its stdout and stderr line streams, forwards every raw line as
//! [`SfmEvent::Log`], and surfaces `[done/total]` counters as
//! [`SfmEvent::Progress`]. After mapping, the resulting
//! `<sparse_out>/0/images.bin` is read back with `colmap-reader` to count
//! how many input images were registered.
//!
//! [COLMAP]: https://colmap.github.io
//! [GLOMAP]: https://github.com/colmap/glomap

use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::progress::parse_line;
use crate::{Matcher, SfmBinaries, SfmError, SfmEvent, SfmPhase, SfmResult};

/// How many trailing stderr lines to keep for [`SfmError::ProcessFailed`].
const STDERR_TAIL_LINES: usize = 20;

/// Image file extensions counted as pipeline input (matches what COLMAP's
/// feature extractor will pick up from our flat frame directories).
const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp"];

/// Run the full SfM pipeline: `colmap feature_extractor`, `colmap
/// {sequential,exhaustive}_matcher`, `glomap mapper`.
///
/// * `images_dir` — flat directory of input images.
/// * `database` — path for the COLMAP feature/match database (created).
/// * `sparse_out` — output directory; the mapper writes the model to
///   `<sparse_out>/0/`.
/// * `events` — receives [`SfmEvent`]s; a lagging or dropped receiver
///   never fails the run.
/// * `cancel` — cooperative cancellation; the running child process is
///   killed and [`SfmError::Cancelled`] returned.
///
/// No GPU flags are passed: COLMAP autodetects, and the bundled
/// conda-forge build may be CPU-only, which is acceptable.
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
    tokio::fs::create_dir_all(sparse_out).await?;

    tracing::info!(images = total, "starting SfM pipeline");

    let mut cmd = Command::new(&bins.colmap);
    prefer_discrete_gpu(&mut cmd);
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
    prefer_discrete_gpu(&mut cmd);
    cmd.arg(matcher_cmd).arg("--database_path").arg(database);
    run_phase(cmd, SfmPhase::Matching, &events, &cancel).await?;

    let mut cmd = Command::new(&bins.glomap);
    cmd.arg("mapper")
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

/// Optionally route this subprocess's OpenGL onto the dedicated card.
/// COLMAP's SIFT extraction/matching uses SiftGPU via OpenGL even in
/// CUDA-free builds, and OpenGL defaults to the integrated GPU on hybrid
/// laptops. Forcing PRIME offload is OPT-IN via
/// `OPENGAUSSIAN_SFM_GPU_OFFLOAD=1`: on at least one tested
/// Wayland + conda-forge-COLMAP + NVIDIA-proprietary setup the forced GLX
/// vendor made SiftGPU's context creation abort (SIGABRT), while the
/// default (iGPU) path completes a 30-image extraction in seconds — so the
/// safe default is to leave the driver's choice alone. Values already
/// present in the environment are respected either way.
fn prefer_discrete_gpu(cmd: &mut Command) {
    let opted_in = std::env::var("OPENGAUSSIAN_SFM_GPU_OFFLOAD")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if !opted_in {
        return;
    }
    for (key, value) in [
        ("__NV_PRIME_RENDER_OFFLOAD", "1"),
        ("__GLX_VENDOR_LIBRARY_NAME", "nvidia"),
        ("DRI_PRIME", "1"),
    ] {
        if std::env::var_os(key).is_none() {
            cmd.env(key, value);
        }
    }
}

/// Count image files (by extension) directly inside `images_dir`.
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

/// Read `images.bin` of the reconstructed model and count registered images.
async fn count_registered(images_bin: &Path) -> Result<u32, SfmError> {
    let file = tokio::fs::File::open(images_bin).await?;
    let images = colmap_reader::read_images(BufReader::new(file), true, false).await?;
    Ok(images.len() as u32)
}

/// Spawn one pipeline subprocess and pump its output until it exits.
///
/// stdout and stderr are consumed concurrently line-by-line; each line is
/// forwarded as [`SfmEvent::Log`], and any line with a `[done/total]`
/// counter additionally as [`SfmEvent::Progress`]. The last
/// [`STDERR_TAIL_LINES`] stderr lines are retained for error reporting.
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
        // Any Err produced by an arm falls through to the kill below, so a
        // cancellation observed *inside* an arm (e.g. mid-send while the
        // event channel is full) still kills the child promptly.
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
                // The child has already exited here; no kill needed.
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
            // kill() also reaps the child, so no zombie is left behind.
            child.kill().await.ok();
            return Err(err);
        }
    }
}

/// Forward one output line: always as `Log`, plus `Progress` if it carries
/// a `[done/total]` counter. Fails only with [`SfmError::Cancelled`].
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

/// Send an event, ignoring a dropped receiver — event delivery is
/// best-effort and must never fail the pipeline. The send is raced against
/// cancellation so a full channel with a stalled receiver cannot delay a
/// cancel: in that case [`SfmError::Cancelled`] is returned instead.
async fn send(
    events: &mpsc::Sender<SfmEvent>,
    cancel: &CancellationToken,
    event: SfmEvent,
) -> Result<(), SfmError> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(SfmError::Cancelled),
        result = events.send(event) => {
            // A dropped receiver is fine; the pipeline keeps running.
            let _ = result;
            Ok(())
        }
    }
}
