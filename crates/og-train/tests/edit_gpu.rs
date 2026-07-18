use brush_render::Splats;
use brush_render::gaussian_splats::SplatRenderMode;
use tokio::sync::OnceCell;

static GPU_INIT: OnceCell<()> = OnceCell::const_new();

async fn gpu_setup() {
    GPU_INIT
        .get_or_init(|| async {
            og_train::burn_init_setup().await;
        })
        .await;
}

fn test_splats(n: usize, device: &burn::tensor::Device) -> Splats {
    let pos: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let scale: Vec<f32> = vec![0.0; n * 3];
    let coeffs: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.5, 0.5]).collect();
    let opac: Vec<f32> = vec![0.5; n];
    Splats::from_raw(
        pos,
        rot,
        scale,
        coeffs,
        opac,
        SplatRenderMode::Default,
        device,
    )
}

#[tokio::test]
#[ignore = "requires a GPU"]
async fn splat_means_reads_positions() {
    gpu_setup().await;
    let device: burn_wgpu::WgpuDevice = Default::default();
    let device = device.into();
    let splats = test_splats(3, &device);
    let means = og_train::splat_means(&splats).await.expect("means");
    assert_eq!(
        means,
        vec![
            glam::Vec3::new(0.0, 0.0, 0.0),
            glam::Vec3::new(1.0, 0.0, 0.0),
            glam::Vec3::new(2.0, 0.0, 0.0),
        ]
    );
}

#[tokio::test]
#[ignore = "requires a GPU"]
async fn keep_rows_gathers_and_tint_recolors_dc() {
    gpu_setup().await;
    let device: burn_wgpu::WgpuDevice = Default::default();
    let device = device.into();
    let splats = test_splats(5, &device);

    let kept = og_train::edit::keep_rows(&splats, &[0, 2, 4]);
    assert_eq!(kept.num_splats(), 3);
    let means: Vec<f32> = kept
        .means()
        .into_data_async()
        .await
        .expect("means readback")
        .into_vec()
        .expect("means f32");
    assert_eq!(means, vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0]);

    let tinted = og_train::edit::tint_rows(&kept, &[false, true, false], [1.0, 0.6, 0.1]);
    assert_eq!(tinted.num_splats(), 3);
    let sh: Vec<f32> = tinted
        .sh_coeffs
        .val()
        .into_data_async()
        .await
        .expect("sh readback")
        .into_vec()
        .expect("sh f32");
    const SH_C0: f32 = 0.282_094_79;
    assert!(
        (sh[0] - 0.0).abs() < 1e-5,
        "row0 dc untouched, got {}",
        sh[0]
    );
    assert!(
        (sh[3] - (1.0 - 0.5) / SH_C0).abs() < 1e-4,
        "row1 dc.r = {}",
        sh[3]
    );
    assert!(
        (sh[4] - (0.6 - 0.5) / SH_C0).abs() < 1e-4,
        "row1 dc.g = {}",
        sh[4]
    );
    assert!(
        (sh[6] - 4.0).abs() < 1e-5,
        "row2 dc untouched, got {}",
        sh[6]
    );
}
