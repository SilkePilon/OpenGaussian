use brush_render::gaussian_splats::SplatRenderMode;
use og_io::export::video::{EncodeSettings, FrameSink, Quality, VideoFormat, available_formats};
use og_train::Splats;
use og_viewer::grade::{Grade, Wheel};
use og_viewer::{CameraRig, CameraTrack, SceneInput, Viewer};

use std::path::Path;

const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
const FPS: u32 = 24;
const DURATION_S: f32 = 1.0;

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

fn test_splats(device: &burn_wgpu::WgpuDevice) -> Splats {
    let mut rng = Lcg(7);
    let n = 4000;
    let mut means = Vec::with_capacity(n * 3);
    let mut colors = Vec::with_capacity(n * 3);
    for _ in 0..n {
        means.extend([
            rng.in_range(-1.0, 1.0),
            rng.in_range(-1.0, 1.0),
            rng.in_range(-1.0, 1.0),
        ]);
        colors.extend([
            rng.in_range(-1.5, 1.5),
            rng.in_range(-1.5, 1.5),
            rng.in_range(-1.5, 1.5),
        ]);
    }
    Splats::from_raw(
        means,
        std::iter::repeat_n([1.0, 0.0, 0.0, 0.0], n)
            .flatten()
            .collect(),
        vec![0.04f32.ln(); n * 3],
        colors,
        vec![3.0; n],
        SplatRenderMode::Default,
        &device.clone().into(),
    )
}

fn orbit_track() -> CameraTrack {
    let mut track = CameraTrack::default();
    track.duration_s = DURATION_S;
    track.fps = FPS;
    track.set_key(
        0.0,
        CameraRig {
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.2,
            ..Default::default()
        },
    );
    track.set_key(
        DURATION_S,
        CameraRig {
            distance: 3.0,
            yaw: std::f32::consts::PI,
            pitch: -0.2,
            ..Default::default()
        },
    );
    track
}

fn ffprobe(path: &Path, entries: &str, extra: &[&str]) -> String {
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(extra)
        .args([
            "-show_entries",
            entries,
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .expect("ffprobe");
    assert!(out.status.success(), "ffprobe failed on {}", path.display());
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

#[tokio::test]
#[ignore = "requires a GPU and ffmpeg"]
async fn a_camera_move_renders_to_a_video_file() {
    let format = VideoFormat::H264;
    assert!(
        available_formats().contains(&format),
        "this ffmpeg cannot write H.264"
    );

    let mut viewer = Viewer::new().await.expect("Viewer::new");
    eprintln!("[video] GPU: {}", viewer.adapter_name());
    let splats = test_splats(viewer.burn_device());

    let grade = Grade {
        exposure_ev: 0.3,
        temperature: 0.2,
        contrast: 1.1,
        saturation: 1.2,
        shadows: Wheel {
            level: 0.05,
            color: [0.45, 0.5, 0.6],
            strength: 0.3,
        },
        highlights: Wheel {
            level: 0.1,
            ..Default::default()
        },
        tone_map: true,
        background: [0.05, 0.05, 0.08, 1.0],
        ..Default::default()
    };

    let track = orbit_track();
    let frames = track.frame_count();
    assert_eq!(frames, 24, "1s at 24fps");

    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().join("orbit.mp4");
    let mut sink = FrameSink::start(&EncodeSettings {
        format,
        width: WIDTH,
        height: HEIGHT,
        fps: FPS,
        quality: Quality::Medium,
        output: output.clone(),
    })
    .expect("FrameSink::start");

    let mut first: Option<Vec<u8>> = None;
    let mut last: Option<Vec<u8>> = None;
    for index in 0..frames {
        let time = index as f32 / FPS as f32;
        let rig = track.sample(time).expect("the track has keys");
        let frame = viewer
            .render_scene(
                SceneInput {
                    effects: &[],
                    splat_context: Default::default(),
                    splats: Some(&splats),
                    points: &[],
                    frusta: &[],
                    lines: &[],
                    show_overlay: false,
                    grade,
                },
                &rig.to_camera(WIDTH as f32 / HEIGHT as f32),
                WIDTH,
                HEIGHT,
            )
            .await
            .expect("render_scene");
        assert_eq!(frame.rgba.len(), (WIDTH * HEIGHT * 4) as usize);
        assert!(
            frame.rgba.chunks_exact(4).all(|px| px[3] == 255),
            "an opaque background should leave no transparent pixels"
        );
        if index == 0 {
            first = Some(frame.rgba.clone());
        }
        if index + 1 == frames {
            last = Some(frame.rgba.clone());
        }
        sink.push(&frame.rgba).expect("push frame");
    }

    assert_ne!(
        first.expect("first frame"),
        last.expect("last frame"),
        "the camera did not move over the animation"
    );

    let written = sink.finish().expect("finish");
    assert_eq!(written, output);
    assert!(
        std::fs::metadata(&output).expect("metadata").len() > 1000,
        "suspiciously small video"
    );
    assert_eq!(
        ffprobe(&output, "stream=width,height", &[]),
        format!("{WIDTH}\n{HEIGHT}")
    );
    let counted = ffprobe(&output, "stream=nb_read_frames", &["-count_frames"]);
    assert_eq!(counted.parse::<u32>().expect("frame count"), frames);
    eprintln!("[video] wrote {} frames to {}", frames, output.display());
}

/// The same orbit with effects on it: a dissolve that empties the scene and a
/// fade to black, sampled per frame exactly as the render dialog does.
#[tokio::test]
#[ignore = "requires a GPU and ffmpeg"]
async fn timeline_effects_reach_the_rendered_frames() {
    use og_viewer::effects::{Direction, Ease, Effect, EffectClip, EffectTrack, Origin, Shape};

    let mut viewer = Viewer::new().await.expect("viewer");
    let splats = test_splats(viewer.burn_device());
    let track = orbit_track();
    let frames = track.frame_count();

    let mut effects = EffectTrack::default();
    effects.add(EffectClip {
        id: 0,
        lane: 0,
        start_s: 0.0,
        end_s: DURATION_S,
        ease: Ease::Linear,
        effect: Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.2,
            noise: 0.2,
        },
    });
    effects.add(EffectClip {
        id: 0,
        lane: 1,
        start_s: 0.0,
        end_s: DURATION_S,
        ease: Ease::Linear,
        effect: Effect::Fade {
            color: [0.0, 0.0, 0.0],
            direction: Direction::In,
        },
    });

    let grade = Grade {
        background: [0.5, 0.5, 0.5, 1.0],
        ..Default::default()
    };

    let mut brightness = Vec::new();
    for index in 0..frames {
        let time = index as f32 / FPS as f32;
        let rig = track.sample(time).expect("the track has keys");
        let active = effects.active_at(time);
        let frame = viewer
            .render_scene(
                SceneInput {
                    effects: &active,
                    splat_context: Default::default(),
                    splats: Some(&splats),
                    points: &[],
                    frusta: &[],
                    lines: &[],
                    show_overlay: false,
                    grade,
                },
                &rig.to_camera(WIDTH as f32 / HEIGHT as f32),
                WIDTH,
                HEIGHT,
            )
            .await
            .expect("render_scene");
        let sum: u64 = frame.rgba.chunks_exact(4).map(|px| u64::from(px[0])).sum();
        brightness.push(sum / (WIDTH * HEIGHT) as u64);
    }

    let first = brightness.first().copied().expect("frames");
    let last = brightness.last().copied().expect("frames");
    assert!(
        last < first / 4,
        "a dissolve into a fade should end dark: {first} then {last}"
    );
    assert!(
        brightness.windows(2).all(|w| w[1] <= w[0] + 4),
        "brightness should fall steadily: {brightness:?}"
    );
    eprintln!("[video] effects brightness {first} -> {last}");
}
