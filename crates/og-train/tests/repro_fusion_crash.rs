//! Long-run densification soak test, born from the "Cast element count must
//! match if input is not scalar" fusion panic that fired in the app once
//! training crossed ~1.5M splats. Trains until the splat count passes 1.8M
//! and fails on any Failed event or panic. A bare `TrainSession` on the
//! mipnerf-360 garden scene did NOT reproduce the original app crash on
//! either side of the burn #5134 cherry-pick (the in-app allocator state
//! appears to be part of the trigger), so this is a soak test, not a
//! regression test for that exact panic.

use std::path::PathBuf;
use std::time::Duration;

use og_train::{TrainEvent, TrainSession, TrainSettings};

#[tokio::test]
#[ignore = "long-running GPU repro; needs OPENGAUSSIAN_TEST_DATASET"]
async fn train_past_1_5m_splats_without_fusion_panic() {
    let dataset = std::env::var("OPENGAUSSIAN_TEST_DATASET")
        .expect("OPENGAUSSIAN_TEST_DATASET not set");

    og_train::burn_init_setup().await;

    let settings = TrainSettings {
        total_steps: 30_000,
        ..TrainSettings::default()
    };
    let mut session = TrainSession::start(PathBuf::from(dataset), settings);
    let mut events = session.events();

    let mut max_count = 0u32;
    let mut failed: Option<String> = None;
    let mut last_iter = 0u32;

    let run = tokio::time::timeout(Duration::from_secs(3600), async {
        while let Some(event) = events.recv().await {
            match event {
                TrainEvent::Step { iter, .. } => last_iter = iter,
                TrainEvent::SplatsUpdated { count } | TrainEvent::Refined { splat_count: count } => {
                    if count > max_count {
                        max_count = count;
                        if max_count % 100_000 < 20_000 {
                            eprintln!("splats: {max_count} (iter {last_iter})");
                        }
                    }
                    // Crash zone was ~1.5M; run comfortably past it.
                    if max_count > 1_800_000 {
                        break;
                    }
                }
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

    session.stop();
    eprintln!("final: max splats {max_count}, iter {last_iter}");
    assert!(run.is_ok(), "timed out; reached {max_count} splats");
    assert_eq!(failed, None, "training failed at {max_count} splats");
    assert!(
        max_count > 1_800_000,
        "session ended early at {max_count} splats without crossing the crash zone"
    );
}
