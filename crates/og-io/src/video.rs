//! Video frame extraction via GStreamer: decode every frame, sample on
//! an interval, optionally keep the sharpest frame per interval window
//! (variance-of-Laplacian), and write the survivors as JPEGs.

use crate::{ImportError, ImportReport, sharpness::variance_of_laplacian};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::AppSink;
use image::RgbImage;
use std::path::Path;

const JPEG_QUALITY: u8 = 92;

/// Frame extraction parameters.
///
/// `every_nth` is the sampling interval: the decoded frame stream is
/// split into consecutive windows of `every_nth` frames and one frame
/// is kept per window (`0` is treated as `1`, i.e. keep everything).
///
/// `sharpness_window` toggles sharpness selection: when `> 0` the
/// sharpest frame of each window (by variance-of-Laplacian) is kept;
/// when `0` the first frame of each window is kept directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractOptions {
    pub every_nth: u32,
    pub sharpness_window: u32,
}

/// Decode `video` and write selected frames into `dest_dir` as
/// `frame_00001.jpg`, `frame_00002.jpg`, … (JPEG quality 92), creating
/// `dest_dir` if needed. See [`ExtractOptions`] for the selection
/// semantics. `progress` is called with the running count of decoded
/// frames (once per decoded frame).
pub fn extract_frames(
    video: &Path,
    dest_dir: &Path,
    opts: &ExtractOptions,
    mut progress: impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    gst::init().map_err(|e| ImportError::Gst(format!("init failed: {e}")))?;

    // Canonicalize up front: rejects missing files with a clear io error
    // instead of a pipeline stall, and yields the absolute path a file://
    // URI requires.
    let video = video.canonicalize()?;
    std::fs::create_dir_all(dest_dir)?;

    let uri = gst::glib::filename_to_uri(&video, None)
        .map_err(|e| ImportError::Gst(format!("bad video path: {e}")))?;
    let desc = format!(
        "uridecodebin uri={uri} ! videoconvert ! video/x-raw,format=RGB \
         ! appsink name=sink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .map_err(|e| ImportError::Gst(format!("pipeline construction failed: {e}")))?;

    // From here on the pipeline exists: every exit path — including
    // setup failures inside `run_pipeline` — must go through the Null
    // teardown below, or streaming threads may be left running.
    let result = run_pipeline(&pipeline, dest_dir, opts, &mut progress);
    let _ = pipeline.set_state(gst::State::Null);
    result
}

/// Post-construction phase: locate the appsink, start the pipeline and
/// pump frames. Fallible so that [`extract_frames`] can capture any
/// failure and still run the unconditional `set_state(Null)` teardown.
fn run_pipeline(
    pipeline: &gst::Element,
    dest_dir: &Path,
    opts: &ExtractOptions,
    progress: &mut impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    let bin = pipeline
        .clone()
        .downcast::<gst::Bin>()
        .map_err(|_| ImportError::Gst("parsed pipeline is not a bin".into()))?;
    let sink = bin
        .by_name("sink")
        .and_then(|e| e.downcast::<AppSink>().ok())
        .ok_or_else(|| ImportError::Gst("appsink not found in pipeline".into()))?;
    sink.set_max_buffers(4);

    let bus = pipeline
        .bus()
        .ok_or_else(|| ImportError::Gst("pipeline has no bus".into()))?;
    pipeline
        .set_state(gst::State::Playing)
        .map_err(|e| ImportError::Gst(format!("failed to start pipeline: {e}")))?;

    pump_frames(&sink, &bus, dest_dir, opts, progress)
}

/// Pull decoded frames from `sink` until EOS, applying the window
/// selection from `opts` and writing kept frames to `dest_dir`.
fn pump_frames(
    sink: &AppSink,
    bus: &gst::Bus,
    dest_dir: &Path,
    opts: &ExtractOptions,
    progress: &mut impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    let every_nth = opts.every_nth.max(1);
    let score_sharpness = opts.sharpness_window > 0;

    let mut decoded: u32 = 0;
    let mut written: u32 = 0;
    // Best frame of the current window (score, frame); flushed when the
    // window closes.
    let mut best: Option<(f64, RgbImage)> = None;

    loop {
        if let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_mseconds(100)) {
            let frame = sample_to_rgb(&sample)?;
            let window_pos = decoded % every_nth;
            decoded += 1;
            progress(decoded);

            if score_sharpness {
                let score = variance_of_laplacian(
                    image::imageops::grayscale(&frame).as_raw(),
                    frame.width(),
                    frame.height(),
                );
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, frame));
                }
                if window_pos == every_nth - 1
                    && let Some((_, img)) = best.take()
                {
                    written += 1;
                    write_jpeg(&img, dest_dir, written)?;
                }
            } else if window_pos == 0 {
                written += 1;
                write_jpeg(&frame, dest_dir, written)?;
            }
        } else if sink.is_eos() {
            break;
        } else if let Some(msg) = bus.pop_filtered(&[gst::MessageType::Error]) {
            let text = match msg.view() {
                gst::MessageView::Error(e) => format!(
                    "{} ({})",
                    e.error(),
                    e.debug().map(|d| d.to_string()).unwrap_or_default()
                ),
                _ => "unknown pipeline error".into(),
            };
            return Err(ImportError::Decode(text));
        }
    }

    // Flush a trailing partial window.
    if let Some((_, img)) = best.take() {
        written += 1;
        write_jpeg(&img, dest_dir, written)?;
    }

    if decoded == 0 {
        return Err(ImportError::Decode("video produced no frames".into()));
    }

    Ok(ImportReport {
        imported: written,
        skipped: Vec::new(),
    })
}

/// Convert an appsink RGB sample into an [`RgbImage`], honoring the
/// row stride (rows may be padded to a 4-byte boundary).
fn sample_to_rgb(sample: &gst::Sample) -> Result<RgbImage, ImportError> {
    let caps = sample
        .caps()
        .ok_or_else(|| ImportError::Decode("sample has no caps".into()))?;
    let s = caps
        .structure(0)
        .ok_or_else(|| ImportError::Decode("caps have no structure".into()))?;
    let width = s
        .get::<i32>("width")
        .map_err(|e| ImportError::Decode(format!("caps missing width: {e}")))?;
    let height = s
        .get::<i32>("height")
        .map_err(|e| ImportError::Decode(format!("caps missing height: {e}")))?;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Err(ImportError::Decode(format!("bad frame size {w}x{h}")));
    }

    let buffer = sample
        .buffer()
        .ok_or_else(|| ImportError::Decode("sample has no buffer".into()))?;
    let map = buffer
        .map_readable()
        .map_err(|e| ImportError::Decode(format!("buffer not readable: {e}")))?;
    let data = map.as_slice();

    let row = w * 3;
    let stride = data.len() / h;
    if stride < row {
        return Err(ImportError::Decode(format!(
            "buffer too small: {} bytes for {w}x{h} RGB",
            data.len()
        )));
    }

    let mut pixels = Vec::with_capacity(row * h);
    for y in 0..h {
        pixels.extend_from_slice(&data[y * stride..y * stride + row]);
    }
    RgbImage::from_raw(width as u32, height as u32, pixels)
        .ok_or_else(|| ImportError::Decode("frame buffer size mismatch".into()))
}

/// Write `img` as `dest_dir/frame_{index:05}.jpg` at quality 92.
fn write_jpeg(img: &RgbImage, dest_dir: &Path, index: u32) -> Result<(), ImportError> {
    let path = dest_dir.join(format!("frame_{index:05}.jpg"));
    let file = std::fs::File::create(&path)?;
    let mut writer = std::io::BufWriter::new(file);
    let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, JPEG_QUALITY);
    img.write_with_encoder(encoder)
        .map_err(|e| ImportError::Decode(format!("jpeg encode failed: {e}")))
}
