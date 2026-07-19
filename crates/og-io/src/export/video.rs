use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("ffmpeg is not installed")]
    FfmpegMissing,
    #[error("this ffmpeg has no {0} encoder")]
    EncoderMissing(&'static str),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("encoding failed: {0}")]
    Encode(String),
    #[error("png: {0}")]
    Png(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VideoFormat {
    H264,
    H265,
    Vp9,
    PngSequence,
}

impl VideoFormat {
    pub const ALL: [VideoFormat; 4] = [
        VideoFormat::H264,
        VideoFormat::H265,
        VideoFormat::Vp9,
        VideoFormat::PngSequence,
    ];

    pub fn label(self) -> &'static str {
        match self {
            VideoFormat::H264 => "MP4 (H.264)",
            VideoFormat::H265 => "MP4 (H.265)",
            VideoFormat::Vp9 => "WebM (VP9)",
            VideoFormat::PngSequence => "PNG sequence",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            VideoFormat::H264 | VideoFormat::H265 => "mp4",
            VideoFormat::Vp9 => "webm",
            VideoFormat::PngSequence => "",
        }
    }

    pub fn encoder(self) -> Option<&'static str> {
        match self {
            VideoFormat::H264 => Some("libx264"),
            VideoFormat::H265 => Some("libx265"),
            VideoFormat::Vp9 => Some("libvpx-vp9"),
            VideoFormat::PngSequence => None,
        }
    }

    pub fn keeps_alpha(self) -> bool {
        self == VideoFormat::PngSequence
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Quality {
    Low,
    Medium,
    High,
}

impl Quality {
    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "Draft — small file",
            Quality::Medium => "Standard",
            Quality::High => "High — large file",
        }
    }

    fn crf(self, format: VideoFormat) -> u32 {
        match (format, self) {
            (VideoFormat::H265, Quality::Low) => 32,
            (VideoFormat::H265, Quality::Medium) => 26,
            (VideoFormat::H265, Quality::High) => 20,
            (VideoFormat::Vp9, Quality::Low) => 40,
            (VideoFormat::Vp9, Quality::Medium) => 33,
            (VideoFormat::Vp9, Quality::High) => 26,
            (_, Quality::Low) => 30,
            (_, Quality::Medium) => 23,
            (_, Quality::High) => 17,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeSettings {
    pub format: VideoFormat,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub quality: Quality,
    pub output: PathBuf,
}

impl EncodeSettings {
    pub fn frame_bytes(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfmpegStatus {
    Missing,
    Available { encoders: Vec<String> },
}

impl FfmpegStatus {
    pub fn has(&self, encoder: &str) -> bool {
        match self {
            FfmpegStatus::Missing => false,
            FfmpegStatus::Available { encoders } => encoders.iter().any(|e| e == encoder),
        }
    }
}

pub fn ffmpeg_status() -> &'static FfmpegStatus {
    static STATUS: OnceLock<FfmpegStatus> = OnceLock::new();
    STATUS.get_or_init(|| {
        let output = Command::new("ffmpeg")
            .args(["-hide_banner", "-encoders"])
            .stdin(Stdio::null())
            .output();
        match output {
            Ok(out) if out.status.success() => FfmpegStatus::Available {
                encoders: parse_encoders(&String::from_utf8_lossy(&out.stdout)),
            },
            _ => FfmpegStatus::Missing,
        }
    })
}

pub fn available_formats() -> Vec<VideoFormat> {
    let status = ffmpeg_status();
    VideoFormat::ALL
        .into_iter()
        .filter(|f| match f.encoder() {
            Some(encoder) => status.has(encoder),
            None => true,
        })
        .collect()
}

fn parse_encoders(text: &str) -> Vec<String> {
    text.lines()
        .skip_while(|l| !l.trim_start().starts_with("------"))
        .skip(1)
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let flags = parts.next()?;
            if !flags.starts_with('V') || flags.len() < 6 {
                return None;
            }
            Some(parts.next()?.to_owned())
        })
        .collect()
}

fn ffmpeg_args(settings: &EncodeSettings) -> Vec<String> {
    let mut args: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    args.push("-video_size".into());
    args.push(format!("{}x{}", settings.width, settings.height));
    args.push("-framerate".into());
    args.push(settings.fps.max(1).to_string());
    args.push("-i".into());
    args.push("-".into());
    args.push("-an".into());
    args.push("-c:v".into());

    let crf = settings.quality.crf(settings.format).to_string();
    match settings.format {
        VideoFormat::H264 => args.extend([
            "libx264".into(),
            "-crf".into(),
            crf,
            "-preset".into(),
            "medium".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
            "-movflags".into(),
            "+faststart".into(),
        ]),
        VideoFormat::H265 => args.extend([
            "libx265".into(),
            "-crf".into(),
            crf,
            "-preset".into(),
            "medium".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
            "-tag:v".into(),
            "hvc1".into(),
            "-movflags".into(),
            "+faststart".into(),
        ]),
        VideoFormat::Vp9 => args.extend([
            "libvpx-vp9".into(),
            "-crf".into(),
            crf,
            "-b:v".into(),
            "0".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]),
        VideoFormat::PngSequence => unreachable!("the PNG sequence does not run ffmpeg"),
    }
    args.push(settings.output.to_string_lossy().into_owned());
    args
}

#[derive(Debug)]
pub enum FrameSink {
    Ffmpeg {
        child: Child,
        expected: usize,
        output: PathBuf,
    },
    Png {
        dir: PathBuf,
        width: u32,
        height: u32,
        index: u32,
    },
}

impl FrameSink {
    pub fn start(settings: &EncodeSettings) -> Result<Self, VideoError> {
        if settings.width == 0 || settings.height == 0 {
            return Err(VideoError::Encode("frame size must be non-zero".into()));
        }
        if settings.format == VideoFormat::PngSequence {
            std::fs::create_dir_all(&settings.output)?;
            return Ok(FrameSink::Png {
                dir: settings.output.clone(),
                width: settings.width,
                height: settings.height,
                index: 0,
            });
        }

        let encoder = settings.format.encoder().expect("video format");
        match ffmpeg_status() {
            FfmpegStatus::Missing => return Err(VideoError::FfmpegMissing),
            status if !status.has(encoder) => {
                return Err(VideoError::EncoderMissing(encoder));
            }
            _ => {}
        }
        if let Some(parent) = settings.output.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let child = Command::new("ffmpeg")
            .args(ffmpeg_args(settings))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        Ok(FrameSink::Ffmpeg {
            child,
            expected: settings.frame_bytes(),
            output: settings.output.clone(),
        })
    }

    pub fn push(&mut self, frame: &[u8]) -> Result<(), VideoError> {
        match self {
            FrameSink::Ffmpeg {
                child, expected, ..
            } => {
                if frame.len() != *expected {
                    return Err(VideoError::Encode(format!(
                        "frame is {} bytes, expected {expected}",
                        frame.len()
                    )));
                }
                let stdin = child.stdin.as_mut().expect("piped stdin");
                if let Err(e) = stdin.write_all(frame) {
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        return Err(VideoError::Encode(wait_for_error(child)));
                    }
                    return Err(e.into());
                }
                Ok(())
            }
            FrameSink::Png {
                dir,
                width,
                height,
                index,
            } => {
                let expected = *width as usize * *height as usize * 4;
                if frame.len() != expected {
                    return Err(VideoError::Encode(format!(
                        "frame is {} bytes, expected {expected}",
                        frame.len()
                    )));
                }
                let path = dir.join(format!("frame_{index:05}.png"));
                let image = image::RgbaImage::from_raw(*width, *height, frame.to_vec())
                    .ok_or_else(|| VideoError::Png("frame did not fit the image".into()))?;
                image
                    .save(&path)
                    .map_err(|e| VideoError::Png(e.to_string()))?;
                *index += 1;
                Ok(())
            }
        }
    }

    pub fn finish(self) -> Result<PathBuf, VideoError> {
        match self {
            FrameSink::Ffmpeg {
                mut child, output, ..
            } => {
                drop(child.stdin.take());
                let status = child.wait()?;
                if !status.success() {
                    let message = read_stderr(&mut child);
                    let _ = std::fs::remove_file(&output);
                    return Err(VideoError::Encode(message));
                }
                Ok(output)
            }
            FrameSink::Png { dir, .. } => Ok(dir),
        }
    }

    pub fn abort(self) {
        match self {
            FrameSink::Ffmpeg {
                mut child, output, ..
            } => {
                drop(child.stdin.take());
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&output);
            }
            FrameSink::Png { dir, index, .. } => {
                for i in 0..index {
                    let _ = std::fs::remove_file(dir.join(format!("frame_{i:05}.png")));
                }
            }
        }
    }
}

fn wait_for_error(child: &mut Child) -> String {
    let _ = child.wait();
    read_stderr(child)
}

fn read_stderr(child: &mut Child) -> String {
    use std::io::Read as _;
    let mut buf = String::new();
    if let Some(stderr) = child.stderr.as_mut() {
        let _ = stderr.read_to_string(&mut buf);
    }
    buf.lines()
        .rfind(|l| !l.trim().is_empty())
        .unwrap_or("ffmpeg exited with an error")
        .to_owned()
}

pub fn default_output(dir: &Path, stem: &str, format: VideoFormat) -> PathBuf {
    match format.extension() {
        "" => dir.join(format!("{stem}_frames")),
        ext => dir.join(format!("{stem}.{ext}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(format: VideoFormat) -> EncodeSettings {
        EncodeSettings {
            format,
            width: 64,
            height: 32,
            fps: 30,
            quality: Quality::Medium,
            output: PathBuf::from("/tmp/out.mp4"),
        }
    }

    #[test]
    fn the_input_is_always_raw_rgba_at_the_frame_size() {
        let args = ffmpeg_args(&settings(VideoFormat::H264));
        let joined = args.join(" ");
        assert!(joined.contains("-f rawvideo"), "{joined}");
        assert!(joined.contains("-pixel_format rgba"), "{joined}");
        assert!(joined.contains("-video_size 64x32"), "{joined}");
        assert!(joined.contains("-framerate 30"), "{joined}");
        assert_eq!(args.last().unwrap(), "/tmp/out.mp4");
    }

    #[test]
    fn each_format_picks_its_own_encoder() {
        for (format, encoder) in [
            (VideoFormat::H264, "libx264"),
            (VideoFormat::H265, "libx265"),
            (VideoFormat::Vp9, "libvpx-vp9"),
        ] {
            let args = ffmpeg_args(&settings(format));
            let at = args.iter().position(|a| a == "-c:v").expect("-c:v");
            assert_eq!(args[at + 1], encoder);
            assert_eq!(format.encoder(), Some(encoder));
        }
    }

    #[test]
    fn quality_moves_the_crf_the_right_way() {
        for format in [VideoFormat::H264, VideoFormat::H265, VideoFormat::Vp9] {
            let low = Quality::Low.crf(format);
            let medium = Quality::Medium.crf(format);
            let high = Quality::High.crf(format);
            assert!(
                low > medium && medium > high,
                "{format:?}: {low} {medium} {high}"
            );
        }
    }

    #[test]
    fn h264_output_is_widely_playable() {
        let joined = ffmpeg_args(&settings(VideoFormat::H264)).join(" ");
        assert!(joined.contains("-pix_fmt yuv420p"), "{joined}");
        assert!(joined.contains("-movflags +faststart"), "{joined}");
        assert!(joined.contains("-an"), "audio must be off: {joined}");
    }

    #[test]
    fn extensions_match_their_container() {
        assert_eq!(VideoFormat::H264.extension(), "mp4");
        assert_eq!(VideoFormat::H265.extension(), "mp4");
        assert_eq!(VideoFormat::Vp9.extension(), "webm");
        assert_eq!(VideoFormat::PngSequence.extension(), "");
        let dir = Path::new("/p");
        assert_eq!(
            default_output(dir, "scene", VideoFormat::Vp9),
            PathBuf::from("/p/scene.webm")
        );
        assert_eq!(
            default_output(dir, "scene", VideoFormat::PngSequence),
            PathBuf::from("/p/scene_frames")
        );
    }

    #[test]
    fn only_the_png_sequence_keeps_alpha() {
        assert!(VideoFormat::PngSequence.keeps_alpha());
        assert!(!VideoFormat::H264.keeps_alpha());
        assert_eq!(VideoFormat::PngSequence.encoder(), None);
    }

    #[test]
    fn the_encoder_list_is_parsed_out_of_ffmpegs_table() {
        let sample = "\
Encoders:
 V..... = Video
 ------
 V....D libx264              libx264 H.264 / AVC (codec h264)
 V....D libx265              libx265 H.265 / HEVC (codec hevc)
 A....D aac                  AAC (Advanced Audio Coding)
 V....D libvpx-vp9           libvpx VP9 (codec vp9)
";
        let encoders = parse_encoders(sample);
        assert_eq!(encoders, vec!["libx264", "libx265", "libvpx-vp9"]);
        let status = FfmpegStatus::Available { encoders };
        assert!(status.has("libx264"));
        assert!(!status.has("aac"), "audio encoders are not listed");
        assert!(!status.has("libaom-av1"));
        assert!(!FfmpegStatus::Missing.has("libx264"));
    }

    #[test]
    fn a_png_sequence_is_always_offered() {
        assert!(available_formats().contains(&VideoFormat::PngSequence));
    }

    #[test]
    fn the_png_sink_numbers_frames_and_keeps_alpha() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("frames");
        let mut sink = FrameSink::start(&EncodeSettings {
            format: VideoFormat::PngSequence,
            width: 2,
            height: 1,
            fps: 30,
            quality: Quality::Medium,
            output: out.clone(),
        })
        .expect("start");
        sink.push(&[255, 0, 0, 128, 0, 255, 0, 255]).expect("push");
        sink.push(&[0, 0, 255, 255, 255, 255, 255, 0])
            .expect("push");
        assert_eq!(sink.finish().expect("finish"), out);

        let first = image::open(out.join("frame_00000.png"))
            .expect("open")
            .to_rgba8();
        assert_eq!(first.get_pixel(0, 0).0, [255, 0, 0, 128]);
        assert!(out.join("frame_00001.png").exists());
    }

    #[test]
    fn the_png_sink_rejects_a_frame_of_the_wrong_size() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut sink = FrameSink::start(&EncodeSettings {
            format: VideoFormat::PngSequence,
            width: 2,
            height: 1,
            fps: 30,
            quality: Quality::Medium,
            output: dir.path().join("frames"),
        })
        .expect("start");
        let err = sink.push(&[0; 4]).expect_err("short frame");
        assert!(err.to_string().contains("expected 8"), "{err}");
    }

    #[test]
    fn aborting_a_png_sequence_removes_the_frames() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("frames");
        let mut sink = FrameSink::start(&EncodeSettings {
            format: VideoFormat::PngSequence,
            width: 1,
            height: 1,
            fps: 30,
            quality: Quality::Medium,
            output: out.clone(),
        })
        .expect("start");
        sink.push(&[1, 2, 3, 4]).expect("push");
        sink.abort();
        assert!(!out.join("frame_00000.png").exists());
    }

    #[test]
    fn a_zero_sized_render_is_refused() {
        let err = FrameSink::start(&EncodeSettings {
            width: 0,
            ..settings(VideoFormat::PngSequence)
        })
        .expect_err("zero width");
        assert!(err.to_string().contains("non-zero"), "{err}");
    }
}
