//! Full-pipeline end-to-end test: import → SfM (COLMAP + GLOMAP) → training
//! (brush, GPU) → PLY + SPZ export.
//!
//! Requires a working GPU, the bundled SfM binaries (`scripts/fetch-sfm.sh`),
//! and a real-photo dataset directory containing an `images/` folder,
//! pointed to by `OPENGAUSSIAN_TEST_DATASET` (`scripts/fetch-test-dataset.sh`
//! provides one). Run with:
//!
//! ```sh
//! OPENGAUSSIAN_TEST_DATASET=$PWD/vendor/testdata/kitchen \
//!     cargo test -p tests-e2e -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::time::{Duration, Instant};

use og_core::project::Project;
use og_sfm::{Matcher, SfmEvent, SfmPhase};
use og_train::{TrainEvent, TrainSession, TrainSettings};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Training length. On the bundled 30-image mipnerf360-kitchen subset the
/// eval PSNR is ~16.9 dB at 250 steps, ~19.1 dB at 500, and ~24.2 dB at
/// 2000, so 2000 steps clears the floor below with a comfortable margin
/// while still training in well under a minute on a midrange GPU.
const TOTAL_STEPS: u32 = 2000;
/// The final eval of the run must clear this.
const PSNR_FLOOR: f32 = 18.0;
/// Wall-clock budget for the training phase.
const TRAIN_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Wall-clock budget for the SfM phase (CPU COLMAP + GLOMAP on ~30 images).
const SFM_TIMEOUT: Duration = Duration::from_secs(15 * 60);

#[tokio::test]
#[ignore = "requires a GPU, vendor/sfm binaries, and OPENGAUSSIAN_TEST_DATASET"]
async fn full_pipeline_import_sfm_train_export() {
    // Also forwards `log` records (e.g. cubecl's "Created wgpu compute
    // server on device ..." adapter line) via tracing-log; run with
    // RUST_LOG=info to see which GPU burn picked.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let dataset = PathBuf::from(
        std::env::var("OPENGAUSSIAN_TEST_DATASET")
            .expect("OPENGAUSSIAN_TEST_DATASET not set; run scripts/fetch-test-dataset.sh"),
    );
    let dataset_images = dataset.join("images");
    assert!(
        dataset_images.is_dir(),
        "{} has no images/ directory",
        dataset.display()
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let project = Project::create(&tmp.path().join("e2e"), "e2e").expect("Project::create");

    // ---- Stage 1: import ------------------------------------------------
    let t0 = Instant::now();
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&dataset_images)
        .expect("reading dataset images dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    sources.sort();
    let report = og_io::images::import_images(&sources, &project.images_dir())
        .expect("import_images failed");
    let import_time = t0.elapsed();
    println!(
        "[e2e] import: {} images in {import_time:.2?} ({} skipped)",
        report.imported,
        report.skipped.len()
    );
    assert!(
        report.imported >= 15,
        "need at least 15 images for a meaningful run, got {}",
        report.imported
    );

    // ---- Stage 2: SfM ----------------------------------------------------
    let bins = og_sfm::discover::find_binaries()
        .expect("SfM binaries not found; run scripts/fetch-sfm.sh");
    let (tx, mut rx) = mpsc::channel::<SfmEvent>(256);
    let collector = tokio::spawn(async move {
        let mut phases: Vec<SfmPhase> = Vec::new();
        while let Some(event) = rx.recv().await {
            if let SfmEvent::Phase(phase) = event {
                println!("[e2e] sfm phase: {phase}");
                phases.push(phase);
            }
        }
        phases
    });

    let t0 = Instant::now();
    let result = tokio::time::timeout(
        SFM_TIMEOUT,
        og_sfm::runner::run_sfm(
            &bins,
            &project.images_dir(),
            &project.database_path(),
            &project.sparse_dir(),
            Matcher::Exhaustive,
            tx,
            CancellationToken::new(),
        ),
    )
    .await
    .expect("SfM timed out")
    .expect("SfM failed");
    let sfm_time = t0.elapsed();

    let phases = collector.await.expect("collector panicked");
    assert_eq!(
        phases,
        vec![SfmPhase::Features, SfmPhase::Matching, SfmPhase::Mapping],
        "expected all three SfM phases, in order"
    );
    println!(
        "[e2e] sfm: {}/{} registered in {sfm_time:.2?}",
        result.registered, result.total
    );
    assert_eq!(
        result.total, report.imported,
        "SfM saw a different image count"
    );
    assert!(
        result.registered as f32 >= 0.8 * result.total as f32,
        "under 80% registered: {}/{}",
        result.registered,
        result.total
    );

    // ---- Stage 3: training -----------------------------------------------
    og_train::burn_init_setup().await;

    let settings = TrainSettings {
        total_steps: TOTAL_STEPS,
        eval_every: TOTAL_STEPS / 2,
        eval_split_every: Some(8),
        ..TrainSettings::default()
    };
    let t0 = Instant::now();
    let mut session = TrainSession::start(project.dir.clone(), settings);
    let mut events = session.events();

    // brush batches Step events (one per handful of iterations), so track
    // the reported iteration counter rather than counting events.
    let mut last_iter = 0u32;
    let mut evals: Vec<(u32, f32, f32)> = Vec::new();
    let mut done = false;
    let mut failed: Option<String> = None;

    tokio::time::timeout(TRAIN_TIMEOUT, async {
        while let Some(event) = events.recv().await {
            match event {
                TrainEvent::DatasetReady { views } => {
                    println!("[e2e] train: dataset ready, {views} views");
                }
                TrainEvent::Step { iter, .. } => last_iter = last_iter.max(iter),
                TrainEvent::Eval { iter, psnr, ssim } => {
                    println!("[e2e] train: eval @{iter}: PSNR {psnr:.2}, SSIM {ssim:.3}");
                    evals.push((iter, psnr, ssim));
                }
                TrainEvent::Done => {
                    done = true;
                    break;
                }
                TrainEvent::Failed(reason) => {
                    failed = Some(reason);
                    break;
                }
                _ => {}
            }
        }
    })
    .await
    .expect("training timed out");
    let train_time = t0.elapsed();
    println!("[e2e] train: {last_iter} steps in {train_time:.2?}");

    assert_eq!(failed, None, "training failed");
    assert!(done, "training event stream ended without Done");
    assert!(
        last_iter >= TOTAL_STEPS,
        "expected {TOTAL_STEPS} steps, saw {last_iter}"
    );
    let (final_iter, final_psnr, _) = *evals.last().expect("no eval ran (eval split missing?)");
    assert!(
        final_psnr >= PSNR_FLOOR,
        "final eval @{final_iter} PSNR {final_psnr:.2} below floor {PSNR_FLOOR}"
    );

    // ---- Stage 4: export ---------------------------------------------------
    let t0 = Instant::now();
    let ply_path = project.dir.join("export").join("splats.ply");
    session
        .export_ply(&ply_path)
        .await
        .expect("export_ply failed");
    let ply_bytes = std::fs::read(&ply_path).expect("reading exported PLY");
    assert!(ply_bytes.starts_with(b"ply\n"), "PLY magic missing");
    assert!(
        ply_bytes.len() > 100_000,
        "PLY suspiciously small: {} bytes",
        ply_bytes.len()
    );

    let raw = session
        .read_splats()
        .await
        .expect("read_splats returned None");
    let spz_path = project.dir.join("export").join("splats.spz");
    let file = std::fs::File::create(&spz_path).expect("creating SPZ file");
    og_io::spz::write_spz(std::io::BufWriter::new(file), &raw).expect("write_spz failed");
    let spz_len = std::fs::metadata(&spz_path).expect("SPZ metadata").len() as usize;
    let export_time = t0.elapsed();

    println!(
        "[e2e] export: PLY {} bytes, SPZ {} bytes in {export_time:.2?}",
        ply_bytes.len(),
        spz_len
    );
    assert!(spz_len > 0, "SPZ is empty");
    assert!(
        spz_len < ply_bytes.len(),
        "SPZ ({spz_len} bytes) should be smaller than PLY ({} bytes)",
        ply_bytes.len()
    );

    session.stop();
    println!(
        "[e2e] PASS: import {import_time:.2?}, sfm {sfm_time:.2?} ({}/{} registered), \
         train {train_time:.2?} ({last_iter} steps, final PSNR {final_psnr:.2}), \
         export {export_time:.2?}",
        result.registered, result.total,
    );
}
