use brush_render::gaussian_splats::SplatRenderMode;
use og_train::cleanup::{CleanupSettings, SplatAttrs, Strength, flag_splats};

#[tokio::test]
#[ignore = "requires a GPU and OPENGAUSSIAN_TEST_CHECKPOINT"]
async fn cleanup_flags_a_minority_of_a_real_model() {
    let Ok(path) = std::env::var("OPENGAUSSIAN_TEST_CHECKPOINT") else {
        panic!("OPENGAUSSIAN_TEST_CHECKPOINT not set; point it at a checkpoint PLY");
    };

    og_train::burn_init_setup().await;
    let device = burn_wgpu::WgpuDevice::DefaultDevice;

    let file = tokio::fs::File::open(&path)
        .await
        .expect("opening checkpoint");
    let message = brush_serde::load_splat_from_ply(file, None)
        .await
        .expect("parsing checkpoint");
    let splats = message
        .data
        .into_splats(&device.into(), SplatRenderMode::Default)
        .bake_min_scale();
    let total = splats.num_splats() as usize;

    let attrs = og_train::splat_attributes(&splats)
        .await
        .expect("reading splat attributes");
    assert_eq!(attrs.means.len(), total);
    assert_eq!(attrs.max_scales.len(), total);
    assert_eq!(attrs.opacities.len(), total);
    assert!(
        attrs.opacities.iter().all(|o| (0.0..=1.0).contains(o)),
        "opacities must already be through the sigmoid"
    );

    for strength in [Strength::Gentle, Strength::Balanced, Strength::Aggressive] {
        let started = std::time::Instant::now();
        let report = flag_splats(
            SplatAttrs {
                means: &attrs.means,
                max_scales: &attrs.max_scales,
                opacities: &attrs.opacities,
            },
            &CleanupSettings::preset(strength),
        );
        let share = f64::from(report.flagged()) / total as f64;
        println!(
            "{strength:?}: flagged {} of {total} ({:.2}%) in {:?} — {:?}",
            report.flagged(),
            share * 100.0,
            started.elapsed(),
            report.breakdown()
        );
        assert_eq!(report.flags.len(), total);
        assert!(
            share < 0.5,
            "{strength:?} flagged {:.1}% of the model — far too aggressive for a trained scene",
            share * 100.0
        );
    }
}
