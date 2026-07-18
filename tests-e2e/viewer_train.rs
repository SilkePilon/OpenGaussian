//! Repro / regression test for the freeze seen when the 3D viewer window is
//! open during training: runs a brush training session and the og-viewer
//! `render_scene` loop concurrently (no GTK involved) and asserts both keep
//! making progress.
//!
//! Needs a GPU and a prepared project directory (an `images/` folder plus a
//! `sparse/0` COLMAP model), pointed to by `OPENGAUSSIAN_TEST_PROJECT`. The
//! test never writes into that directory: it builds a temp project that
//! symlinks `images/` and `sparse/` and keeps its own `checkpoints/`.
//!
//! ```sh
//! OPENGAUSSIAN_TEST_PROJECT=~/Pictures/Testing \
//!     cargo test -p tests-e2e --test viewer_train -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use og_train::{TrainEvent, TrainSession, TrainSettings};
use og_viewer::{CameraRig, SceneInput, Viewer};

/// Steps to train for; the freeze reproduced within the first ~100.
const TOTAL_STEPS: u32 = 400;
/// Overall wall-clock budget (dataset load included).
const TEST_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// If neither a train event nor a finished render happens for this long,
/// declare the pipeline stalled (the bug this test exists to catch).
const STALL_AFTER: Duration = Duration::from_secs(120);

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires a GPU and OPENGAUSSIAN_TEST_PROJECT"]
async fn training_and_viewer_progress_concurrently() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let source = PathBuf::from(shellexpand(
        &std::env::var("OPENGAUSSIAN_TEST_PROJECT")
            .expect("OPENGAUSSIAN_TEST_PROJECT not set (project dir with images/ + sparse/0)"),
    ));
    assert!(source.join("images").is_dir(), "no images/ in source");
    assert!(
        source.join("sparse").join("0").is_dir(),
        "no sparse/0 in source"
    );

    // Temp project: symlinked inputs, private checkpoints dir.
    let tmp = tempfile::tempdir().expect("tempdir");
    let project = tmp.path().join("repro");
    std::fs::create_dir_all(project.join("checkpoints")).unwrap();
    std::os::unix::fs::symlink(source.join("images"), project.join("images")).unwrap();
    std::os::unix::fs::symlink(source.join("sparse"), project.join("sparse")).unwrap();

    // Viewer first: registers the shared burn device, exactly like the app.
    let viewer = Viewer::new().await.expect("Viewer::new");
    eprintln!("[repro] GPU: {}", viewer.adapter_name());

    // App-scale knobs (env-overridable so the failing configuration can be
    // bisected): defaults mirror the app's TrainSettings defaults.
    let env_u32 = |name: &str, default: u32| -> u32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let max_resolution = env_u32("REPRO_MAX_RES", 1920);
    let max_splats = env_u32("REPRO_MAX_SPLATS", 3_000_000);
    let render_w = env_u32("REPRO_RENDER_W", 1920);
    let render_h = env_u32("REPRO_RENDER_H", 1080);
    let overlay = std::env::var("REPRO_OVERLAY").is_ok();
    eprintln!(
        "[repro] max_res={max_resolution} max_splats={max_splats} \
         render={render_w}x{render_h} overlay={overlay}"
    );

    // Optional sparse overlay, like the pop-out shows after SfM.
    let (points, frusta) = if overlay {
        let scene = og_viewer::load_sparse(&source.join("sparse").join("0")).expect("load_sparse");
        (scene.points, scene.frusta)
    } else {
        (Vec::new(), Vec::new())
    };
    eprintln!(
        "[repro] overlay: {} points, {} frusta",
        points.len(),
        frusta.len()
    );

    let settings = TrainSettings {
        total_steps: TOTAL_STEPS,
        max_resolution,
        max_splats,
        eval_split_every: None, // no eval passes; pure train steps
        ..TrainSettings::default()
    };
    let mut session = TrainSession::start(project, settings);
    let view = session.splats();
    let mut events = session.events();

    let steps = Arc::new(AtomicU32::new(0));
    let frames = Arc::new(AtomicU32::new(0));
    let last_progress = Arc::new(std::sync::Mutex::new(Instant::now()));

    // Render loop: mirrors the viewport's ~30 fps polling of the live view.
    let render_steps = steps.clone();
    let render_frames = frames.clone();
    let render_progress = last_progress.clone();
    let render_task = tokio::spawn(async move {
        let mut viewer = viewer;
        let camera = CameraRig::default().to_camera(render_w as f32 / render_h as f32);
        while render_steps.load(Ordering::Relaxed) < TOTAL_STEPS {
            tokio::time::sleep(Duration::from_millis(33)).await;
            let Some(splats) = view.latest() else {
                continue;
            };
            let scene = SceneInput {
                splats: Some(&splats),
                points: &points,
                frusta: &frusta,
                show_overlay: overlay,
            };
            match viewer
                .render_scene(scene, &camera, render_w, render_h)
                .await
            {
                Ok(_) => {
                    let n = render_frames.fetch_add(1, Ordering::Relaxed) + 1;
                    *render_progress.lock().unwrap() = Instant::now();
                    if n.is_multiple_of(30) {
                        eprintln!("[repro] {n} frames rendered");
                    }
                }
                Err(e) => eprintln!("[repro] render error: {e:#}"),
            }
        }
    });

    // Event drain + stall watchdog.
    let drain = async {
        loop {
            let event = tokio::time::timeout(Duration::from_secs(5), events.recv()).await;
            match event {
                Ok(Some(TrainEvent::Step { iter, .. })) => {
                    steps.store(iter, Ordering::Relaxed);
                    *last_progress.lock().unwrap() = Instant::now();
                    if iter.is_multiple_of(50) {
                        eprintln!(
                            "[repro] step {iter}, {} frames so far",
                            frames.load(Ordering::Relaxed)
                        );
                    }
                    if iter >= TOTAL_STEPS {
                        break;
                    }
                }
                Ok(Some(TrainEvent::Failed(msg))) => panic!("training failed: {msg}"),
                Ok(Some(TrainEvent::Done)) | Ok(None) => break,
                Ok(Some(_)) => *last_progress.lock().unwrap() = Instant::now(),
                Err(_elapsed) => {
                    let stale = last_progress.lock().unwrap().elapsed();
                    assert!(
                        stale < STALL_AFTER,
                        "STALLED: no train event or finished render for {stale:.0?} \
                         (steps={}, frames={}) — training+viewer deadlock reproduced",
                        steps.load(Ordering::Relaxed),
                        frames.load(Ordering::Relaxed),
                    );
                }
            }
        }
    };

    tokio::time::timeout(TEST_TIMEOUT, drain)
        .await
        .expect("test timed out");
    render_task.abort();

    let frames = frames.load(Ordering::Relaxed);
    let steps = steps.load(Ordering::Relaxed);
    eprintln!("[repro] finished: {steps} steps, {frames} frames");
    assert!(
        steps >= TOTAL_STEPS,
        "training did not finish: {steps} steps"
    );
    assert!(
        frames >= 30,
        "viewer rendered only {frames} frames alongside training"
    );
}

/// Minimal `~` expansion so the env var can be passed unexpanded.
fn shellexpand(path: &str) -> String {
    match (path.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => path.to_owned(),
    }
}
