//! GPU smoke tests — require a real adapter, so they are `#[ignore]`d by
//! default. Run with: `cargo test -p og-viewer -- --ignored --nocapture`

use brush_render::Splats;
use brush_render::gaussian_splats::SplatRenderMode;
use og_viewer::{CameraRig, SceneInput, Viewer, frustum_lines};
use og_viewer::{FrustumLines, PointVertex};

/// Deterministic pseudo-random f32 in [0, 1) (LCG; no rand dependency).
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32) / (u64::MAX >> 33) as f32
    }
    fn in_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }
}

fn default_camera() -> brush_render::camera::Camera {
    CameraRig::default().to_camera(1.0) // at (0,0,5) looking at the origin
}

fn frame_has_nonzero(frame: &og_viewer::RgbaFrame) -> bool {
    frame.rgba.iter().any(|&b| b != 0)
}

/// 1000 random colored points around the origin must leave visible pixels.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn overlay_renders_random_points() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let mut rng = Lcg(42);
    let points: Vec<PointVertex> = (0..1000)
        .map(|_| PointVertex {
            pos: [
                rng.in_range(-1.0, 1.0),
                rng.in_range(-1.0, 1.0),
                rng.in_range(-1.0, 1.0),
            ],
            color: [
                rng.in_range(0.2, 1.0),
                rng.in_range(0.2, 1.0),
                rng.in_range(0.2, 1.0),
            ],
        })
        .collect();

    let frame = viewer
        .render_scene(
            SceneInput {
                splats: None,
                points: &points,
                frusta: &[],
                show_overlay: true,
            },
            &default_camera(),
            256,
            256,
        )
        .await
        .expect("render_scene");

    assert_eq!(frame.width, 256);
    assert_eq!(frame.height, 256);
    assert_eq!(frame.rgba.len(), 256 * 256 * 4);
    assert!(frame_has_nonzero(&frame), "overlay frame is all zeros");
}

/// Frustum wireframes alone must also produce visible pixels.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn overlay_renders_frusta() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let frusta: Vec<FrustumLines> = (0..4)
        .map(|i| {
            frustum_lines(
                glam::Vec3::new(i as f32 * 0.5 - 0.75, 0.0, 0.0),
                glam::Quat::IDENTITY,
                1.0,
                0.8,
                0.4,
            )
        })
        .collect();
    let frame = viewer
        .render_overlay_rgba(&[], &frusta, &default_camera(), 200, 150)
        .await
        .expect("render_overlay_rgba");
    assert!(frame_has_nonzero(&frame), "frusta frame is all zeros");
}

/// Random splats in front of the camera must render a non-uniform image,
/// both through the composite path and the float readback path.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn splats_render_nonuniform_image() {
    let mut viewer = Viewer::new().await.expect("viewer");

    let n = 200;
    let mut rng = Lcg(7);
    let mut pos = Vec::with_capacity(n * 3);
    let mut sh_dc = Vec::with_capacity(n * 3);
    for _ in 0..n {
        pos.extend([
            rng.in_range(-1.0, 1.0),
            rng.in_range(-1.0, 1.0),
            rng.in_range(-1.0, 1.0),
        ]);
        // DC-only SH; ~[0, 1] color after the 0.5 + C0 * dc transform.
        sh_dc.extend([
            rng.in_range(-1.7, 1.7),
            rng.in_range(-1.7, 1.7),
            rng.in_range(-1.7, 1.7),
        ]);
    }
    // Identity rotations ([w, x, y, z]), uniform scales, opaque-ish alphas.
    let rot: Vec<f32> = std::iter::repeat_n([1.0, 0.0, 0.0, 0.0], n)
        .flatten()
        .collect();
    let log_scales = vec![0.05f32.ln(); n * 3];
    let raw_opac = vec![3.0; n]; // sigmoid(3) ~ 0.95
    let splats = Splats::from_raw(
        pos,
        rot,
        log_scales,
        sh_dc,
        raw_opac,
        SplatRenderMode::Default,
        &viewer.burn_device().clone().into(),
    );

    let cam = default_camera();
    let frame = viewer
        .render_scene(
            SceneInput {
                splats: Some(&splats),
                points: &[],
                frusta: &[],
                show_overlay: false,
            },
            &cam,
            128,
            128,
        )
        .await
        .expect("render_scene");
    assert_eq!(frame.rgba.len(), 128 * 128 * 4);
    let first = &frame.rgba[0..4];
    assert!(
        frame.rgba.chunks_exact(4).any(|px| px != first),
        "composite splat render is uniform"
    );

    let frame = viewer
        .render_splats_rgba(&splats, &cam, 96, 96)
        .await
        .expect("render_splats_rgba");
    assert_eq!(frame.rgba.len(), 96 * 96 * 4);
    let first = &frame.rgba[0..4];
    assert!(
        frame.rgba.chunks_exact(4).any(|px| px != first),
        "float splat render is uniform"
    );
}

/// Splats + overlay composited in one frame.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn composite_splats_and_overlay() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let splats = Splats::from_raw(
        vec![0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.2f32.ln(); 3],
        vec![1.0, 1.0, 1.0],
        vec![5.0],
        SplatRenderMode::Default,
        &viewer.burn_device().clone().into(),
    );
    let points = [PointVertex {
        pos: [0.0, 1.5, 0.0],
        color: [0.0, 1.0, 0.0],
    }];
    let frusta = [frustum_lines(
        glam::Vec3::new(0.0, 0.0, -2.0),
        glam::Quat::IDENTITY,
        1.0,
        0.8,
        0.5,
    )];
    let frame = viewer
        .render_scene(
            SceneInput {
                splats: Some(&splats),
                points: &points,
                frusta: &frusta,
                show_overlay: true,
            },
            &default_camera(),
            160,
            160,
        )
        .await
        .expect("render_scene");
    assert!(frame_has_nonzero(&frame), "composite frame is all zeros");
}
