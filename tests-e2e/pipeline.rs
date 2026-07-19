use std::path::PathBuf;
use std::time::{Duration, Instant};

use og_core::project::Project;
use og_sfm::{Matcher, SfmEvent, SfmPhase};
use og_train::{TrainEvent, TrainSession, TrainSettings};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const TOTAL_STEPS: u32 = 2000;
const PSNR_FLOOR: f32 = 18.0;
const TRAIN_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const SFM_TIMEOUT: Duration = Duration::from_secs(15 * 60);

fn dataset_images_dir() -> PathBuf {
    let dataset = PathBuf::from(
        std::env::var("OPENGAUSSIAN_TEST_DATASET")
            .expect("OPENGAUSSIAN_TEST_DATASET not set; run scripts/fetch-test-dataset.sh"),
    );
    let images = dataset.join("images");
    assert!(
        images.is_dir(),
        "{} has no images/ directory",
        dataset.display()
    );
    images
}

fn import_dataset(project: &Project) -> og_io::ImportReport {
    let dataset_images = dataset_images_dir();
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&dataset_images)
        .expect("reading dataset images dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    sources.sort();
    let report = og_io::images::import_images(&sources, &project.images_dir())
        .expect("import_images failed");
    assert!(
        report.imported >= 15,
        "need at least 15 images for a meaningful run, got {}",
        report.imported
    );
    report
}

#[tokio::test]
#[ignore = "requires a GPU, vendor/sfm binaries, and OPENGAUSSIAN_TEST_DATASET"]
async fn full_pipeline_import_sfm_train_export() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let tmp = tempfile::tempdir().expect("tempdir");
    let project = Project::create(&tmp.path().join("e2e"), "e2e").expect("Project::create");

    let t0 = Instant::now();
    let report = import_dataset(&project);
    let import_time = t0.elapsed();
    println!(
        "[e2e] import: {} images in {import_time:.2?} ({} skipped)",
        report.imported,
        report.skipped.len()
    );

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

/// The steps for the checkpoint-export test: just enough training to write a
/// checkpoint. Quality is irrelevant here — only the export path is on trial.
const CHECKPOINT_EXPORT_STEPS: u32 = 400;

/// Regression test for exporting without a live training session: train
/// briefly, drop the session, then decode the newest checkpoint and encode
/// SOG and glTF from it — the path the app takes after a restart.
#[tokio::test]
#[ignore = "requires a GPU, vendor/sfm binaries, and OPENGAUSSIAN_TEST_DATASET"]
async fn export_sog_and_gltf_from_checkpoint_without_live_session() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let tmp = tempfile::tempdir().expect("tempdir");
    let project =
        Project::create(&tmp.path().join("e2e-ckpt"), "e2e-ckpt").expect("Project::create");
    let report = import_dataset(&project);
    println!("[e2e] import: {} images", report.imported);

    let bins = og_sfm::discover::find_binaries()
        .expect("SfM binaries not found; run scripts/fetch-sfm.sh");
    let (tx, mut rx) = mpsc::channel::<SfmEvent>(256);
    let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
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
    drain.await.expect("event drain panicked");
    println!(
        "[e2e] sfm: {}/{} registered",
        result.registered, result.total
    );

    og_train::burn_init_setup().await;
    let settings = TrainSettings {
        total_steps: CHECKPOINT_EXPORT_STEPS,
        eval_every: CHECKPOINT_EXPORT_STEPS,
        eval_split_every: None,
        ..TrainSettings::default()
    };
    let mut session = TrainSession::start(project.dir.clone(), settings);
    let mut events = session.events();
    let mut done = false;
    let mut failed: Option<String> = None;
    tokio::time::timeout(TRAIN_TIMEOUT, async {
        while let Some(event) = events.recv().await {
            match event {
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
    assert_eq!(failed, None, "training failed");
    assert!(done, "training event stream ended without Done");

    // Drop the session before exporting: this is the app-restarted case,
    // where only the checkpoint on disk and a bare burn device exist.
    session.stop();
    drop(session);

    let newest = std::fs::read_dir(project.checkpoints_dir())
        .expect("reading checkpoints dir")
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let iter: u64 = path
                .file_name()?
                .to_str()?
                .strip_prefix("checkpoint_")?
                .strip_suffix(".ply")?
                .parse()
                .ok()?;
            Some((iter, path))
        })
        .max_by_key(|(iter, _)| *iter)
        .map(|(_, path)| path)
        .expect("training wrote no checkpoint");
    println!("[e2e] checkpoint: {}", newest.display());

    let device: burn_wgpu::WgpuDevice = Default::default();
    let raw = og_train::read_splats_from_checkpoint(&newest, device)
        .await
        .expect("read_splats_from_checkpoint failed");
    let count = raw.means.len();
    assert!(count > 0, "checkpoint decoded to zero splats");

    let export_dir = project.dir.join("export");
    std::fs::create_dir_all(&export_dir).expect("creating export dir");

    let sog_path = export_dir.join("splats.sog");
    let sog_file = std::fs::File::create(&sog_path).expect("creating SOG file");
    og_io::export::sog::write_sog(sog_file, &raw).expect("write_sog failed");
    let sog_len = std::fs::metadata(&sog_path).expect("SOG metadata").len();
    assert!(sog_len > 0, "SOG is empty");

    let sog_zip = std::fs::File::open(&sog_path).expect("opening SOG");
    let mut archive = zip::ZipArchive::new(sog_zip).expect("SOG is not a valid ZIP");
    let meta_file = archive.by_name("meta.json").expect("SOG has no meta.json");
    let meta: serde_json::Value = serde_json::from_reader(meta_file).expect("parsing meta.json");
    assert_eq!(
        meta["count"].as_u64(),
        Some(count as u64),
        "meta.json count does not match the checkpoint's splat count"
    );

    let glb_path = export_dir.join("splats.glb");
    let glb_file = std::fs::File::create(&glb_path).expect("creating GLB file");
    og_io::export::gltf::write_glb(glb_file, &raw).expect("write_glb failed");
    let glb_bytes = std::fs::read(&glb_path).expect("reading GLB");
    assert!(!glb_bytes.is_empty(), "GLB is empty");
    assert!(glb_bytes.starts_with(b"glTF"), "GLB magic missing");

    println!(
        "[e2e] PASS: {count} splats from checkpoint, SOG {sog_len} bytes, GLB {} bytes",
        glb_bytes.len()
    );
}
