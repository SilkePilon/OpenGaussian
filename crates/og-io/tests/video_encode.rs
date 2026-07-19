use og_io::export::video::{
    EncodeSettings, FfmpegStatus, FrameSink, Quality, VideoFormat, available_formats, ffmpeg_status,
};
use std::path::Path;

const W: u32 = 64;
const H: u32 = 48;
const FPS: u32 = 10;
const FRAMES: u32 = 10;

fn frame(i: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            out.extend([
                ((x + i * 8) % 256) as u8,
                (y % 256) as u8,
                (i * 20 % 256) as u8,
                255,
            ]);
        }
    }
    out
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

fn encode(format: VideoFormat, dir: &Path) -> std::path::PathBuf {
    let output = og_io::export::video::default_output(dir, "clip", format);
    let settings = EncodeSettings {
        format,
        width: W,
        height: H,
        fps: FPS,
        quality: Quality::Medium,
        output,
    };
    let mut sink = FrameSink::start(&settings).expect("start sink");
    for i in 0..FRAMES {
        sink.push(&frame(i)).expect("push frame");
    }
    sink.finish().expect("finish")
}

#[test]
#[ignore = "requires ffmpeg"]
fn every_available_format_encodes_a_playable_clip() {
    assert!(
        matches!(ffmpeg_status(), FfmpegStatus::Available { .. }),
        "ffmpeg is not installed"
    );
    let dir = tempfile::tempdir().expect("tempdir");

    for format in available_formats() {
        let sub = dir.path().join(format!("{format:?}"));
        std::fs::create_dir_all(&sub).expect("mkdir");
        let out = encode(format, &sub);

        if format == VideoFormat::PngSequence {
            let count = std::fs::read_dir(&out).expect("read dir").count();
            assert_eq!(count, FRAMES as usize, "{format:?} wrote {count} frames");
            continue;
        }

        assert!(out.is_file(), "{format:?} produced no file");
        assert!(
            std::fs::metadata(&out).expect("metadata").len() > 0,
            "{format:?} produced an empty file"
        );
        let size = ffprobe(&out, "stream=width,height", &[]);
        assert_eq!(size, format!("{W}\n{H}"), "{format:?} wrong dimensions");
        let frames = ffprobe(&out, "stream=nb_read_frames", &["-count_frames"]);
        assert_eq!(
            frames.parse::<u32>().expect("frame count"),
            FRAMES,
            "{format:?} wrong frame count"
        );
    }
}

#[test]
#[ignore = "requires ffmpeg"]
fn a_frame_of_the_wrong_size_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut sink = FrameSink::start(&EncodeSettings {
        format: VideoFormat::H264,
        width: W,
        height: H,
        fps: FPS,
        quality: Quality::Low,
        output: dir.path().join("clip.mp4"),
    })
    .expect("start sink");
    let err = sink.push(&[0; 16]).expect_err("short frame");
    assert!(err.to_string().contains("expected"), "{err}");
    sink.abort();
}

#[test]
#[ignore = "requires ffmpeg"]
fn aborting_leaves_no_output_behind() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().join("clip.mp4");
    let mut sink = FrameSink::start(&EncodeSettings {
        format: VideoFormat::H264,
        width: W,
        height: H,
        fps: FPS,
        quality: Quality::Low,
        output: output.clone(),
    })
    .expect("start sink");
    sink.push(&frame(0)).expect("push");
    sink.abort();
    assert!(!output.exists(), "abort left a partial file behind");
}
