use brush_render::Splats;
use brush_render::gaussian_splats::SplatRenderMode;
use og_viewer::effects::image::{ImageFx, apply};
use og_viewer::effects::splat::{SplatContext, apply_splat_effects, reveal_alpha};
use og_viewer::effects::{Active, Direction, Effect, Origin, Shape};
use og_viewer::{CameraRig, Grade, SceneInput, Viewer};

const SIZE: u32 = 64;
const TOLERANCE: f32 = 4.0 / 255.0;

fn active(effect: Effect, progress: f32) -> Active {
    Active {
        effect,
        progress,
        time_s: 0.0,
        lane: 0,
    }
}

fn pixel(frame: &og_viewer::RgbaFrame, x: u32, y: u32) -> [f32; 3] {
    let i = ((y * frame.width + x) * 4) as usize;
    [
        f32::from(frame.rgba[i]) / 255.0,
        f32::from(frame.rgba[i + 1]) / 255.0,
        f32::from(frame.rgba[i + 2]) / 255.0,
    ]
}

/// One fat splat fills the frame; whatever the effects do to it must match what
/// the reference does to the colour the same render produces without them.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn the_shader_image_effects_match_the_rust_reference() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let grade = Grade {
        background: [0.5, 0.5, 0.5, 1.0],
        ..Default::default()
    };
    let splats = Splats::from_raw(
        vec![0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![4.0f32.ln(); 3],
        vec![0.4, -0.2, 0.9],
        vec![9.0],
        SplatRenderMode::Default,
        &viewer.burn_device().clone().into(),
    );

    let render = async |viewer: &mut Viewer, effects: &[Active]| {
        viewer
            .render_scene(
                SceneInput {
                    splats: Some(&splats),
                    points: &[],
                    frusta: &[],
                    lines: &[],
                    show_overlay: false,
                    grade,
                    effects,
                    splat_context: SplatContext::default(),
                },
                &CameraRig::default().to_camera(1.0),
                SIZE,
                SIZE,
            )
            .await
            .expect("render_scene")
    };

    let base = render(&mut viewer, &[]).await;

    let cases = [
        (
            "vignette",
            Effect::Vignette {
                amount: 1.0,
                radius: 0.4,
                softness: 0.3,
            },
        ),
        (
            "light leak",
            Effect::LightLeak {
                color: [1.0, 0.6, 0.2],
                angle: 0.25,
                softness: 0.4,
                drift: 0.0,
            },
        ),
        (
            "fade",
            Effect::Fade {
                color: [0.0, 0.0, 1.0],
                direction: Direction::In,
            },
        ),
    ];

    for (name, effect) in cases {
        let effects = [active(effect, 0.75)];
        let frame = render(&mut viewer, &effects).await;

        let fx = ImageFx::from_active(&effects);
        for (x, y) in [(32u32, 32u32), (24, 40), (40, 24)] {
            let uv = [
                (x as f32 + 0.5) / SIZE as f32,
                (y as f32 + 0.5) / SIZE as f32,
            ];
            let want = apply(&fx, uv, pixel(&base, x, y));
            let got = pixel(&frame, x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() <= TOLERANCE,
                    "{name} pixel {x},{y} channel {c}: shader {got:?} vs reference {want:?}"
                );
            }
        }
    }
}

/// Splats on a ring, dissolved halfway: the opacity that comes back out of the
/// tensor path must be the reference alpha times the opacity that went in.
#[tokio::test]
#[ignore = "requires a GPU"]
async fn the_tensor_path_matches_the_rust_reference() {
    let viewer = Viewer::new().await.expect("viewer");
    let device: burn_wgpu::WgpuDevice = viewer.burn_device().clone();

    const N: usize = 8;
    let mut means = Vec::new();
    for i in 0..N {
        let a = i as f32 / N as f32 * std::f32::consts::TAU;
        // Radii from 0.2 to 0.9 so the dissolve front lands between them.
        let r = 0.2 + 0.7 * (i as f32 / (N - 1) as f32);
        means.extend_from_slice(&[r * a.cos(), r * a.sin(), 0.0]);
    }
    let raw_opacity = 2.0f32;
    let splats = Splats::from_raw(
        means.clone(),
        (0..N).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
        vec![0.1f32.ln(); N * 3],
        (0..N).flat_map(|_| [0.4, -0.2, 0.9]).collect(),
        vec![raw_opacity; N],
        SplatRenderMode::Default,
        &device.into(),
    );

    let ctx = SplatContext {
        center: [0.0; 3],
        radius: 1.0,
        camera_pos: [0.0, 0.0, 4.0],
    };
    let effect = Effect::Dissolve {
        shape: Shape::Sphere,
        origin: Origin::Center,
        direction: Direction::In,
        softness: 0.4,
        noise: 0.0,
    };
    let effects = [active(effect, 0.5)];
    let bent = apply_splat_effects(&splats, &effects, ctx);
    assert_eq!(bent.num_splats(), splats.num_splats(), "splats vanished");

    let out = og_train::session::read_splats(bent)
        .await
        .expect("read back");
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    for i in 0..N {
        let p = [means[i * 3], means[i * 3 + 1], means[i * 3 + 2]];
        let want = sigmoid(raw_opacity) * reveal_alpha(&effect, p, i as u32, 0.5, 0.0, ctx);
        let got = sigmoid(out.alphas[i]);
        assert!(
            (got - want).abs() <= 1.0 / 255.0,
            "splat {i} at {p:?}: got {got}, want {want}"
        );
    }
}
