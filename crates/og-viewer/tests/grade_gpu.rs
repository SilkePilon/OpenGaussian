use brush_render::Splats;
use brush_render::gaussian_splats::SplatRenderMode;
use og_viewer::grade::{Grade, Wheel, apply};
use og_viewer::{CameraRig, SceneInput, Viewer};

const SIZE: u32 = 64;
const TOLERANCE: f32 = 4.0 / 255.0;

fn center_pixel(frame: &og_viewer::RgbaFrame) -> [f32; 4] {
    let x = frame.width / 2;
    let y = frame.height / 2;
    let i = ((y * frame.width + x) * 4) as usize;
    [
        f32::from(frame.rgba[i]) / 255.0,
        f32::from(frame.rgba[i + 1]) / 255.0,
        f32::from(frame.rgba[i + 2]) / 255.0,
        f32::from(frame.rgba[i + 3]) / 255.0,
    ]
}

async fn render(viewer: &mut Viewer, splats: &Splats, grade: Grade) -> [f32; 4] {
    let frame = viewer
        .render_scene(
            SceneInput {
                splats: Some(splats),
                points: &[],
                frusta: &[],
                lines: &[],
                show_overlay: false,
                grade,
                effects: &[],
                splat_context: Default::default(),
            },
            &CameraRig::default().to_camera(1.0),
            SIZE,
            SIZE,
        )
        .await
        .expect("render_scene");
    center_pixel(&frame)
}

#[tokio::test]
#[ignore = "requires a GPU"]
async fn the_shader_grade_matches_the_rust_reference() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let splats = Splats::from_raw(
        vec![0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0f32.ln(); 3],
        vec![0.4, -0.2, 0.9],
        vec![9.0],
        SplatRenderMode::Default,
        &viewer.burn_device().clone().into(),
    );

    let ungraded = render(&mut viewer, &splats, Grade::default()).await;
    assert!(
        ungraded[3] > 0.9,
        "test splat should cover the centre opaquely, got {ungraded:?}"
    );

    let cases = [
        (
            "exposure",
            Grade {
                exposure_ev: 0.5,
                ..Default::default()
            },
        ),
        (
            "warm and contrasty",
            Grade {
                temperature: 0.6,
                tint: -0.2,
                contrast: 1.3,
                ..Default::default()
            },
        ),
        (
            "desaturated",
            Grade {
                saturation: 0.25,
                ..Default::default()
            },
        ),
        (
            "wheels",
            Grade {
                shadows: Wheel {
                    level: 0.1,
                    color: [0.7, 0.4, 0.5],
                    strength: 0.3,
                },
                midtones: Wheel {
                    level: -0.2,
                    ..Default::default()
                },
                highlights: Wheel {
                    level: 0.3,
                    color: [0.4, 0.5, 0.8],
                    strength: 0.2,
                },
                ..Default::default()
            },
        ),
        (
            "tone mapped",
            Grade {
                exposure_ev: 1.0,
                tone_map: true,
                ..Default::default()
            },
        ),
    ];

    for (name, grade) in cases {
        let shader = render(&mut viewer, &splats, grade).await;
        let reference = apply(&grade, ungraded);
        for c in 0..4 {
            assert!(
                (shader[c] - reference[c]).abs() < TOLERANCE,
                "{name}: channel {c} shader {shader:?} vs reference {reference:?}"
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires a GPU"]
async fn the_background_fills_an_empty_render() {
    let mut viewer = Viewer::new().await.expect("viewer");
    let grade = Grade {
        background: [0.0, 0.5, 1.0, 1.0],
        ..Default::default()
    };
    let frame = viewer
        .render_scene(
            SceneInput {
                splats: None,
                points: &[],
                frusta: &[],
                lines: &[],
                show_overlay: false,
                grade,
                effects: &[],
                splat_context: Default::default(),
            },
            &CameraRig::default().to_camera(1.0),
            SIZE,
            SIZE,
        )
        .await
        .expect("render_scene");
    let px = center_pixel(&frame);
    assert!(px[3] > 0.99, "background should be opaque: {px:?}");
    assert!(px[0] < 0.01 && px[2] > 0.99, "wrong background: {px:?}");
}
