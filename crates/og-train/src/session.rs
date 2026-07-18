//! A running brush training process: event stream, pause/resume/stop, live
//! splat snapshots, and CPU readback/export of the latest splats.

use std::path::{Path, PathBuf};
use std::pin::Pin;

use anyhow::Context as _;
use brush_process::message::{ProcessMessage, TrainMessage};
use brush_process::slot::Slot;
use brush_process::{DataSource, ProcessStream, create_process};
use brush_render::Splats;
use brush_render::sh::sh_coeffs_for_degree;
use tokio::sync::{mpsc, watch};
use tokio_stream::StreamExt as _;
use tokio_util::sync::CancellationToken;

use crate::settings::{TrainSettings, apply_settings};
use crate::{RawSplats, SplatView};

/// High-level training progress events, mapped from brush's
/// [`ProcessMessage`] stream.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainEvent {
    /// The process started / the dataset is being mounted and loaded.
    Loading,
    /// The dataset finished loading; training is about to begin.
    DatasetReady { views: u32 },
    /// A training step completed.
    Step { iter: u32, total: u32 },
    /// A refine (densify/prune) pass ran.
    Refined { splat_count: u32 },
    /// An eval pass ran (only when the dataset has an eval split).
    Eval { iter: u32, psnr: f32, ssim: f32 },
    /// The live splat snapshot ([`TrainSession::splats`]) was updated.
    /// `up_axis` is brush's world-up estimate for the scene (viewers should
    /// orient themselves by it — COLMAP worlds are rarely `+Y`-up).
    SplatsUpdated {
        count: u32,
        up_axis: Option<glam::Vec3>,
    },
    /// A non-fatal problem occurred; training continues.
    Warning(String),
    /// Training finished (or the stream ended).
    Done,
    /// Training aborted with an error.
    Failed(String),
}

/// A handle to a running (or paused/finished) training process.
///
/// Dropping the session aborts the training driver task.
pub struct TrainSession {
    events_rx: Option<mpsc::Receiver<TrainEvent>>,
    splat_view: Slot<Splats>,
    gate: watch::Sender<bool>,
    cancel: CancellationToken,
    driver: tokio::task::JoinHandle<()>,
}

impl TrainSession {
    /// Start training on `project_dir` (a directory brush-dataset can load:
    /// `images/` + `sparse/0/` for COLMAP layouts).
    ///
    /// A burn device must have been registered first (see
    /// [`burn_init_setup`](crate::burn_init_setup) /
    /// [`burn_init_device`](crate::burn_init_device)); the stream waits for
    /// one otherwise. Must be called from within a tokio runtime.
    pub fn start(project_dir: PathBuf, settings: TrainSettings) -> Self {
        let (tx, rx) = mpsc::channel(256);
        let (gate_tx, gate_rx) = watch::channel(true);
        let cancel = CancellationToken::new();
        let total_steps = settings.total_steps;

        let dir = project_dir.clone();
        let running = create_process(
            DataSource::Path(project_dir.to_string_lossy().into_owned()),
            move |mut cfg| async move {
                apply_settings(&mut cfg, &settings, &dir);
                Some(cfg)
            },
        );

        let splat_view = running.splat_view.clone();
        let driver = tokio::spawn(drive(
            running.stream,
            tx,
            gate_rx,
            cancel.clone(),
            total_steps,
        ));

        Self {
            events_rx: Some(rx),
            splat_view,
            gate: gate_tx,
            cancel,
            driver,
        }
    }

    /// Take the training event receiver. May only be called once.
    ///
    /// # Panics
    ///
    /// Panics if called a second time.
    pub fn events(&mut self) -> mpsc::Receiver<TrainEvent> {
        self.events_rx
            .take()
            .expect("TrainSession::events() may only be called once")
    }

    /// Live view of the latest splat snapshot, updated as training runs.
    /// Cloneable and cheap; safe to hand to a viewer.
    pub fn splats(&self) -> Slot<Splats> {
        self.splat_view.clone()
    }

    /// Pause training: the driver stops polling the training stream before
    /// the next message. A step already in flight still completes.
    pub fn pause(&self) {
        let _ = self.gate.send(false);
    }

    /// Resume a paused session.
    pub fn resume(&self) {
        let _ = self.gate.send(true);
    }

    /// Stop training permanently. The driver task exits and the training
    /// stream is dropped; the last published splats stay readable.
    pub fn stop(&self) {
        self.cancel.cancel();
    }

    /// Export the latest splat snapshot as a binary PLY file at `path`
    /// (parent directories are created as needed).
    pub async fn export_ply(&self, path: &Path) -> anyhow::Result<()> {
        export_ply_from(&self.splat_view, path).await
    }

    /// Read the latest splat snapshot back to the CPU in the layout
    /// `og_io::spz::SplatBuffers` expects (log scales, pre-sigmoid alphas,
    /// `[x, y, z, w]` quaternions, DC in `colors`, rest coefficients in `sh`
    /// coefficient-major RGB-interleaved).
    ///
    /// Returns `None` when no splats have been published yet or GPU readback
    /// fails (the failure is logged).
    pub async fn read_splats(&self) -> Option<RawSplats> {
        read_splats_from(&self.splat_view).await
    }
}

/// Export the latest splat snapshot in `view` as a binary PLY file at `path`
/// (parent directories are created as needed).
///
/// Free-function form of [`TrainSession::export_ply`]: a [`SplatView`] clone
/// is `Send` and independent of the session's lifetime, so callers holding
/// the session in main-thread-only storage can clone the view out and run
/// the export on a worker runtime.
pub async fn export_ply_from(view: &SplatView, path: &Path) -> anyhow::Result<()> {
    let splats = view.latest().context("no splats available to export yet")?;
    let bytes = brush_serde::splat_to_ply(splats, None)
        .await
        .context("serializing splats to PLY")?;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    tokio::fs::write(path, bytes)
        .await
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Read the latest splat snapshot in `view` back to the CPU. Free-function
/// form of [`TrainSession::read_splats`]; see there for the layout contract.
///
/// Returns `None` when no splats have been published yet or GPU readback
/// fails (the failure is logged).
pub async fn read_splats_from(view: &SplatView) -> Option<RawSplats> {
    let splats = view.latest()?;
    match read_raw_splats(splats).await {
        Ok(raw) => Some(raw),
        Err(error) => {
            tracing::warn!(%error, "splat readback failed");
            None
        }
    }
}

impl Drop for TrainSession {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.driver.abort();
    }
}

/// Read `splats` back from the GPU into [`RawSplats`].
///
/// brush packs means(3) + rotations(4, `[w, x, y, z]`) + log scales(3) into a
/// single `[N, 10]` `transforms` tensor, and SH coefficients as
/// `[N, coeffs, 3]` (coefficient-major, RGB innermost) — which is exactly the
/// SPZ writer's expected `sh` layout, no permute needed. Rotations are
/// reordered to the SPZ writer's `[x, y, z, w]`. Any Mip-Splatting scale
/// floor is baked into the raw scales/opacities first, mirroring brush's own
/// PLY export.
async fn read_raw_splats(splats: Splats) -> anyhow::Result<RawSplats> {
    let splats = splats.bake_min_scale();
    let n = splats.num_splats() as usize;
    let sh_degree = splats.sh_degree();
    anyhow::ensure!(sh_degree <= 3, "SH degree {sh_degree} not supported by SPZ");
    let coeffs_per_channel = sh_coeffs_for_degree(sh_degree) as usize;

    let transforms: Vec<f32> = splats
        .transforms
        .val()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching transforms from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting transforms to f32: {e:?}"))?;
    let raw_opacities: Vec<f32> = splats
        .raw_opacities
        .val()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching opacities from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting opacities to f32: {e:?}"))?;
    let sh_coeffs: Vec<f32> = splats
        .sh_coeffs
        .val()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching SH coefficients from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting SH coefficients to f32: {e:?}"))?;

    anyhow::ensure!(
        transforms.len() == n * 10
            && raw_opacities.len() == n
            && sh_coeffs.len() == n * coeffs_per_channel * 3,
        "unexpected tensor sizes: transforms={}, opacities={}, sh={} for {n} splats",
        transforms.len(),
        raw_opacities.len(),
        sh_coeffs.len(),
    );

    let mut means = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    let mut colors = Vec::with_capacity(n);
    let mut sh = Vec::with_capacity(n * (coeffs_per_channel - 1) * 3);

    for i in 0..n {
        let t = &transforms[i * 10..(i + 1) * 10];
        means.push([t[0], t[1], t[2]]);
        // brush stores [w, x, y, z]; SPZ wants [x, y, z, w].
        rotations.push([t[4], t[5], t[6], t[3]]);
        scales.push([t[7], t[8], t[9]]);

        let c = &sh_coeffs[i * coeffs_per_channel * 3..(i + 1) * coeffs_per_channel * 3];
        colors.push([c[0], c[1], c[2]]);
        sh.extend_from_slice(&c[3..]);
    }

    Ok(RawSplats {
        means,
        scales,
        rotations,
        alphas: raw_opacities,
        colors,
        sh,
        sh_degree: sh_degree as u8,
    })
}

/// Map a brush [`ProcessMessage`] onto a [`TrainEvent`]. Returns `None` for
/// messages that have no user-facing meaning (initial config echo, PLY-viewer
/// loading milestones).
fn map_message(msg: ProcessMessage, total_steps: u32) -> Option<TrainEvent> {
    match msg {
        ProcessMessage::NewProcess | ProcessMessage::StartLoading { .. } => {
            Some(TrainEvent::Loading)
        }
        ProcessMessage::SplatsUpdated {
            num_splats,
            up_axis,
            ..
        } => Some(TrainEvent::SplatsUpdated {
            count: num_splats,
            up_axis,
        }),
        ProcessMessage::Warning { error } => Some(TrainEvent::Warning(format!("{error:#}"))),
        // Only emitted on the (non-training) PLY-viewing path.
        ProcessMessage::DoneLoading => None,
        ProcessMessage::TrainMessage(msg) => match msg {
            TrainMessage::TrainConfig { .. } => None,
            TrainMessage::Dataset { dataset } => Some(TrainEvent::DatasetReady {
                views: dataset.train.views.len() as u32,
            }),
            TrainMessage::TrainStep { iter, .. } => Some(TrainEvent::Step {
                iter,
                total: total_steps,
            }),
            TrainMessage::RefineStep {
                cur_splat_count, ..
            } => Some(TrainEvent::Refined {
                splat_count: cur_splat_count,
            }),
            TrainMessage::EvalResult {
                iter,
                avg_psnr,
                avg_ssim,
            } => Some(TrainEvent::Eval {
                iter,
                psnr: avg_psnr,
                ssim: avg_ssim,
            }),
            TrainMessage::DoneTraining => Some(TrainEvent::Done),
        },
    }
}

/// Drive the brush process stream, forwarding mapped events to `tx`.
///
/// brush's stream only advances when polled, so pausing is simply not
/// polling: before each `next()` the driver waits until the `gate` watch
/// holds `true`. Cancellation wins over both the gate wait and an in-flight
/// poll.
async fn drive(
    mut stream: Pin<Box<dyn ProcessStream>>,
    tx: mpsc::Sender<TrainEvent>,
    mut gate: watch::Receiver<bool>,
    cancel: CancellationToken,
    total_steps: u32,
) {
    let mut done_sent = false;
    loop {
        // Wait for the gate to open (resume) without missing a stop request.
        while !*gate.borrow() {
            tokio::select! {
                _ = cancel.cancelled() => return,
                changed = gate.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
            }
        }

        tokio::select! {
            _ = cancel.cancelled() => return,
            msg = stream.next() => match msg {
                Some(Ok(msg)) => {
                    if let Some(event) = map_message(msg, total_steps) {
                        done_sent |= event == TrainEvent::Done;
                        if tx.send(event).await.is_err() {
                            return;
                        }
                    }
                }
                Some(Err(error)) => {
                    let _ = tx.send(TrainEvent::Failed(format!("{error:#}"))).await;
                    return;
                }
                None => {
                    if !done_sent {
                        let _ = tx.send(TrainEvent::Done).await;
                    }
                    return;
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brush_dataset::Dataset;
    use brush_dataset::scene::Scene;
    use brush_process::config::TrainStreamConfig;

    const TOTAL: u32 = 30_000;

    #[test]
    fn new_process_and_start_loading_map_to_loading() {
        assert_eq!(
            map_message(ProcessMessage::NewProcess, TOTAL),
            Some(TrainEvent::Loading)
        );
        assert_eq!(
            map_message(
                ProcessMessage::StartLoading {
                    name: "scene".to_owned(),
                    source: DataSource::Path("/tmp/scene".to_owned()),
                    training: true,
                    base_path: None,
                },
                TOTAL,
            ),
            Some(TrainEvent::Loading)
        );
    }

    #[test]
    fn splats_updated_maps_count() {
        let msg = ProcessMessage::SplatsUpdated {
            up_axis: Some(glam::Vec3::NEG_Y),
            frame: 0,
            total_frames: 1,
            num_splats: 42_000,
            sh_degree: 3,
        };
        assert_eq!(
            map_message(msg, TOTAL),
            Some(TrainEvent::SplatsUpdated {
                count: 42_000,
                up_axis: Some(glam::Vec3::NEG_Y),
            })
        );
    }

    #[test]
    fn warning_maps_message_text() {
        let msg = ProcessMessage::Warning {
            error: anyhow::anyhow!("something went sideways"),
        };
        match map_message(msg, TOTAL) {
            Some(TrainEvent::Warning(text)) => {
                assert!(text.contains("something went sideways"));
            }
            other => panic!("expected Warning, got {other:?}"),
        }
    }

    #[test]
    fn done_loading_and_train_config_are_swallowed() {
        assert_eq!(map_message(ProcessMessage::DoneLoading, TOTAL), None);
        let msg = ProcessMessage::TrainMessage(TrainMessage::TrainConfig {
            config: Box::new(TrainStreamConfig::default()),
        });
        assert_eq!(map_message(msg, TOTAL), None);
    }

    #[test]
    fn dataset_maps_to_dataset_ready_with_view_count() {
        let msg = ProcessMessage::TrainMessage(TrainMessage::Dataset {
            dataset: Dataset {
                train: Scene::new(vec![]),
                eval: None,
            },
        });
        assert_eq!(
            map_message(msg, TOTAL),
            Some(TrainEvent::DatasetReady { views: 0 })
        );
    }

    #[test]
    fn train_step_maps_iter_and_total() {
        let msg = ProcessMessage::TrainMessage(TrainMessage::TrainStep {
            iter: 128,
            total_elapsed: std::time::Duration::ZERO,
            lod_progress: None,
        });
        assert_eq!(
            map_message(msg, 200),
            Some(TrainEvent::Step {
                iter: 128,
                total: 200
            })
        );
    }

    #[test]
    fn refine_step_maps_splat_count() {
        let msg = ProcessMessage::TrainMessage(TrainMessage::RefineStep {
            cur_splat_count: 99_999,
            iter: 600,
        });
        assert_eq!(
            map_message(msg, TOTAL),
            Some(TrainEvent::Refined {
                splat_count: 99_999
            })
        );
    }

    #[test]
    fn eval_result_maps_metrics() {
        let msg = ProcessMessage::TrainMessage(TrainMessage::EvalResult {
            iter: 1000,
            avg_psnr: 31.5,
            avg_ssim: 0.93,
        });
        assert_eq!(
            map_message(msg, TOTAL),
            Some(TrainEvent::Eval {
                iter: 1000,
                psnr: 31.5,
                ssim: 0.93
            })
        );
    }

    #[test]
    fn done_training_maps_to_done() {
        assert_eq!(
            map_message(
                ProcessMessage::TrainMessage(TrainMessage::DoneTraining),
                TOTAL
            ),
            Some(TrainEvent::Done)
        );
    }
}
