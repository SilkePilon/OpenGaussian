//! GPU end-to-end smoke test. Requires a working wgpu device and a
//! COLMAP-format dataset directory (`images/` + `sparse/0/`) pointed to by
//! `OPENGAUSSIAN_TEST_DATASET`.
//!
//! Run with: `OPENGAUSSIAN_TEST_DATASET=/path/to/dataset \
//!     cargo test -p og-train -- --ignored`

use std::path::PathBuf;
use std::time::Duration;

use og_train::{TrainEvent, TrainSession, TrainSettings};

#[tokio::test]
#[ignore = "requires a GPU and OPENGAUSSIAN_TEST_DATASET"]
async fn train_200_steps_and_export_ply() {
    let Ok(dataset) = std::env::var("OPENGAUSSIAN_TEST_DATASET") else {
        panic!("OPENGAUSSIAN_TEST_DATASET not set; point it at a COLMAP-format dataset dir");
    };

    og_train::burn_init_setup().await;

    let settings = TrainSettings {
        total_steps: 200,
        ..TrainSettings::default()
    };
    let mut session = TrainSession::start(PathBuf::from(dataset), settings);
    let mut events = session.events();

    let mut steps = 0u32;
    let mut splat_updates = 0u32;
    let mut failed: Option<String> = None;

    let run = tokio::time::timeout(Duration::from_secs(600), async {
        while let Some(event) = events.recv().await {
            match event {
                TrainEvent::Step { .. } => steps += 1,
                TrainEvent::SplatsUpdated { .. } => splat_updates += 1,
                TrainEvent::Failed(reason) => {
                    failed = Some(reason);
                    break;
                }
                TrainEvent::Done => break,
                _ => {}
            }
        }
    })
    .await;

    assert!(run.is_ok(), "training did not finish within 600s");
    assert_eq!(failed, None, "training failed");
    assert!(steps >= 1, "expected at least one Step event");
    assert!(
        splat_updates >= 1,
        "expected at least one SplatsUpdated event"
    );
    assert!(
        session.splats().latest().is_some(),
        "expected a live splat snapshot"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let ply_path = dir.path().join("export.ply");
    session
        .export_ply(&ply_path)
        .await
        .expect("export_ply failed");

    let bytes = std::fs::read(&ply_path).expect("reading exported ply");
    assert!(bytes.starts_with(b"ply\n"), "not a PLY file");
    assert!(
        bytes.len() > 10_000,
        "exported PLY suspiciously small: {} bytes",
        bytes.len()
    );

    // CPU readback should agree with the snapshot and satisfy the SPZ
    // writer's buffer invariants.
    let raw = session
        .read_splats()
        .await
        .expect("read_splats returned None");
    assert!(!raw.means.is_empty());
    assert_eq!(raw.means.len(), raw.alphas.len());
    assert_eq!(raw.means.len(), raw.colors.len());

    session.stop();
}
