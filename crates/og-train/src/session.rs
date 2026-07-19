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

#[derive(Debug, Clone, PartialEq)]
pub enum TrainEvent {
    Loading,
    DatasetReady { views: u32 },
    Step { iter: u32, total: u32 },
    Refined { splat_count: u32 },
    Eval { iter: u32, psnr: f32, ssim: f32 },
    SplatsUpdated { count: u32 },
    Warning(String),
    Done,
    Failed(String),
}

pub struct TrainSession {
    events_rx: Option<mpsc::Receiver<TrainEvent>>,
    splat_view: Slot<Splats>,
    gate: watch::Sender<bool>,
    cancel: CancellationToken,
    driver: tokio::task::JoinHandle<()>,
}

impl TrainSession {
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

    pub fn events(&mut self) -> mpsc::Receiver<TrainEvent> {
        self.events_rx
            .take()
            .expect("TrainSession::events() may only be called once")
    }

    pub fn splats(&self) -> Slot<Splats> {
        self.splat_view.clone()
    }

    pub fn pause(&self) {
        let _ = self.gate.send(false);
    }

    pub fn resume(&self) {
        let _ = self.gate.send(true);
    }

    pub fn stop(&self) {
        self.cancel.cancel();
    }

    pub async fn export_ply(&self, path: &Path) -> anyhow::Result<()> {
        export_ply_from(&self.splat_view, path).await
    }

    pub async fn read_splats(&self) -> Option<RawSplats> {
        read_splats_from(&self.splat_view).await
    }
}

pub async fn export_ply_from(view: &SplatView, path: &Path) -> anyhow::Result<()> {
    let splats = view.latest().context("no splats available to export yet")?;
    export_ply_splats(splats, path).await
}

pub async fn splat_means(splats: &Splats) -> anyhow::Result<Vec<glam::Vec3>> {
    let transforms: Vec<f32> = splats
        .transforms
        .val()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching transforms from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting transforms to f32: {e:?}"))?;
    Ok(transforms
        .chunks_exact(10)
        .map(|t| glam::Vec3::new(t[0], t[1], t[2]))
        .collect())
}

pub struct SplatAttributes {
    pub means: Vec<glam::Vec3>,
    pub max_scales: Vec<f32>,
    pub opacities: Vec<f32>,
}

pub async fn splat_attributes(splats: &Splats) -> anyhow::Result<SplatAttributes> {
    let means = splat_means(splats).await?;

    let scales: Vec<f32> = splats
        .scales()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching scales from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting scales to f32: {e:?}"))?;
    let max_scales: Vec<f32> = scales
        .chunks_exact(3)
        .map(|s| s[0].max(s[1]).max(s[2]))
        .collect();

    let opacities: Vec<f32> = splats
        .opacities()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching opacities from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting opacities to f32: {e:?}"))?;

    if means.len() != max_scales.len() || means.len() != opacities.len() {
        anyhow::bail!(
            "splat attribute length mismatch: {} means, {} scales, {} opacities",
            means.len(),
            max_scales.len(),
            opacities.len()
        );
    }
    Ok(SplatAttributes {
        means,
        max_scales,
        opacities,
    })
}

pub async fn export_ply_splats(splats: Splats, path: &Path) -> anyhow::Result<()> {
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

pub async fn read_splats_from(view: &SplatView) -> Option<RawSplats> {
    let splats = view.latest()?;
    match read_splats(splats).await {
        Ok(raw) => Some(raw),
        Err(error) => {
            tracing::warn!(%error, "splat readback failed");
            None
        }
    }
}

pub async fn read_splats_from_checkpoint(
    path: &Path,
    device: burn_wgpu::WgpuDevice,
) -> anyhow::Result<RawSplats> {
    use brush_render::gaussian_splats::SplatRenderMode;

    let file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("opening {}", path.display()))?;
    let message = brush_serde::load_splat_from_ply(file, None)
        .await
        .with_context(|| format!("parsing {}", path.display()))?;
    let splats = message
        .data
        .into_splats(&device.into(), SplatRenderMode::Default);
    read_splats(splats)
        .await
        .with_context(|| format!("reading back splats from {}", path.display()))
}

impl Drop for TrainSession {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.driver.abort();
    }
}

pub async fn read_splats(splats: Splats) -> anyhow::Result<RawSplats> {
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

fn map_message(msg: ProcessMessage, total_steps: u32) -> Option<TrainEvent> {
    match msg {
        ProcessMessage::NewProcess | ProcessMessage::StartLoading { .. } => {
            Some(TrainEvent::Loading)
        }
        ProcessMessage::SplatsUpdated { num_splats, .. } => {
            Some(TrainEvent::SplatsUpdated { count: num_splats })
        }
        ProcessMessage::Warning { error } => Some(TrainEvent::Warning(format!("{error:#}"))),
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

async fn drive(
    mut stream: Pin<Box<dyn ProcessStream>>,
    tx: mpsc::Sender<TrainEvent>,
    mut gate: watch::Receiver<bool>,
    cancel: CancellationToken,
    total_steps: u32,
) {
    let mut done_sent = false;
    loop {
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
            up_axis: None,
            frame: 0,
            total_frames: 1,
            num_splats: 42_000,
            sh_degree: 3,
        };
        assert_eq!(
            map_message(msg, TOTAL),
            Some(TrainEvent::SplatsUpdated { count: 42_000 })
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
