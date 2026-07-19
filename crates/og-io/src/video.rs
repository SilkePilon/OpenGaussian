use crate::{ImportError, ImportReport, sharpness::variance_of_laplacian_par};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::AppSink;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::VideoFrameExt;
use image::RgbImage;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};

const JPEG_QUALITY: u8 = 85;
const SCORE_MAX_EDGE: usize = 640;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Section {
    pub start_s: f64,
    pub end_s: f64,
}

impl Section {
    pub fn new(a: f64, b: f64) -> Self {
        Self {
            start_s: a.min(b).max(0.0),
            end_s: a.max(b).max(0.0),
        }
    }

    pub fn duration_s(&self) -> f64 {
        self.end_s - self.start_s
    }

    pub fn contains(&self, t: f64) -> bool {
        t >= self.start_s && t <= self.end_s
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Start,
    End,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SectionList(Vec<Section>);

impl SectionList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_sections(sections: Vec<Section>) -> Self {
        let mut list = Self::default();
        for section in sections {
            list.insert(section);
        }
        list
    }

    pub fn as_slice(&self) -> &[Section] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn total_duration_s(&self) -> f64 {
        self.0.iter().map(Section::duration_s).sum()
    }

    pub fn insert(&mut self, section: Section) {
        if section.duration_s() <= 0.0 {
            return;
        }
        self.0.push(section);
        self.normalise();
    }

    pub fn remove(&mut self, index: usize) {
        if index < self.0.len() {
            self.0.remove(index);
        }
    }

    pub fn set_edge(&mut self, index: usize, edge: Edge, t: f64) -> (usize, Edge) {
        let Some(current) = self.0.get(index).copied() else {
            return (index, edge);
        };
        let anchor = match edge {
            Edge::Start => current.end_s,
            Edge::End => current.start_s,
        };
        let moved = Section::new(anchor, t);
        if moved.duration_s() <= 0.0 {
            return (index, edge);
        }
        let dragged = if t <= anchor { Edge::Start } else { Edge::End };
        self.0[index] = moved;
        self.normalise();
        let index = self
            .0
            .iter()
            .position(|s| s.contains(moved.start_s) && s.contains(moved.end_s))
            .unwrap_or(0);
        (index, dragged)
    }

    pub fn index_at(&self, t: f64) -> Option<usize> {
        self.0.iter().position(|s| s.contains(t))
    }

    pub fn edge_at(&self, t: f64, tolerance_s: f64) -> Option<(usize, Edge)> {
        let mut best: Option<(usize, Edge, f64)> = None;
        for (index, section) in self.0.iter().enumerate() {
            for (edge, at) in [(Edge::Start, section.start_s), (Edge::End, section.end_s)] {
                let distance = (at - t).abs();
                if distance <= tolerance_s && best.as_ref().is_none_or(|(_, _, b)| distance < *b) {
                    best = Some((index, edge, distance));
                }
            }
        }
        best.map(|(index, edge, _)| (index, edge))
    }

    fn normalise(&mut self) {
        self.0.sort_by(|a, b| {
            a.start_s
                .partial_cmp(&b.start_s)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut merged: Vec<Section> = Vec::with_capacity(self.0.len());
        for section in self.0.drain(..) {
            match merged.last_mut() {
                Some(last) if section.start_s <= last.end_s => {
                    last.end_s = last.end_s.max(section.end_s);
                }
                _ => merged.push(section),
            }
        }
        self.0 = merged;
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExtractOptions {
    pub every_nth: u32,
    pub sharpness_window: u32,
    pub sections: SectionList,
}

pub fn extract_frames(
    video: &Path,
    dest_dir: &Path,
    opts: &ExtractOptions,
    mut progress: impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    gst::init().map_err(|e| ImportError::Gst(format!("init failed: {e}")))?;

    let video = video.canonicalize()?;
    std::fs::create_dir_all(dest_dir)?;

    let uri = gst::glib::filename_to_uri(&video, None)
        .map_err(|e| ImportError::Gst(format!("bad video path: {e}")))?;
    let desc = format!(
        "uridecodebin uri={uri} ! videoconvert ! video/x-raw,format={{ NV12, I420 }} \
         ! appsink name=sink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .map_err(|e| ImportError::Gst(format!("pipeline construction failed: {e}")))?;

    let result = run_pipeline(&pipeline, &video, dest_dir, opts, &mut progress);
    let _ = pipeline.set_state(gst::State::Null);
    result
}

fn run_pipeline(
    pipeline: &gst::Element,
    video: &Path,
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

    let mut state = ExtractState::new(opts);
    let mut skipped: Vec<(PathBuf, String)> = Vec::new();
    if opts.sections.is_empty() {
        pump_frames(&sink, &bus, dest_dir, &mut state, None, progress)?;
    } else {
        let (change, reached, _pending) = pipeline.state(gst::ClockTime::from_seconds(10));
        if change.is_err() || reached != gst::State::Playing {
            return pump_linear(&sink, &bus, video, dest_dir, opts, progress);
        }
        for section in opts.sections.as_slice() {
            if !seek_to(pipeline, section.start_s) {
                if state.written == 0 && state.decoded == 0 {
                    return pump_linear(&sink, &bus, video, dest_dir, opts, progress);
                }
                return Err(ImportError::Decode(format!(
                    "seek to section {} failed after {} frames were written",
                    section_label(section),
                    state.written
                )));
            }
            let before = state.written;
            state.start_window();
            pump_frames(&sink, &bus, dest_dir, &mut state, Some(*section), progress)?;
            if state.written == before {
                skipped.push((video.to_path_buf(), empty_section_reason(section)));
            }
        }
    }

    state.finish()?;
    if state.decoded == 0 {
        return Err(ImportError::Decode("video produced no frames".into()));
    }
    Ok(ImportReport {
        imported: state.written,
        skipped,
    })
}

fn section_label(section: &Section) -> String {
    format!("{:.2}s-{:.2}s", section.start_s, section.end_s)
}

fn empty_section_reason(section: &Section) -> String {
    format!("no frames in section {}", section_label(section))
}

fn seek_to(pipeline: &gst::Element, seconds: f64) -> bool {
    let position = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1e9) as u64);
    pipeline
        .seek_simple(gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE, position)
        .is_ok()
}

struct EncodeQueue {
    tx: Sender<Result<(), ImportError>>,
    rx: Receiver<Result<(), ImportError>>,
}

impl EncodeQueue {
    fn new() -> Self {
        let (tx, rx) = channel();
        Self { tx, rx }
    }

    fn submit(&mut self, frame: RawFrame, dest_dir: &Path, index: u32) -> Result<(), ImportError> {
        let path = dest_dir.join(format!("frame_{index:05}.jpg"));
        let tx = self.tx.clone();
        rayon::spawn(move || {
            let _ = tx.send(write_jpeg(frame, &path));
        });
        self.poll()
    }

    fn poll(&mut self) -> Result<(), ImportError> {
        while let Ok(result) = self.rx.try_recv() {
            result?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), ImportError> {
        let fresh = channel();
        let tx = std::mem::replace(&mut self.tx, fresh.0);
        let rx = std::mem::replace(&mut self.rx, fresh.1);
        drop(tx);
        let mut failure = None;
        for result in rx {
            if let Err(e) = result
                && failure.is_none()
            {
                failure = Some(e);
            }
        }
        match failure {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for EncodeQueue {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

struct ExtractState {
    every_nth: u32,
    score_sharpness: bool,
    window_pos: u32,
    decoded: u32,
    written: u32,
    best: Option<(f64, RawFrame)>,
    encoder: EncodeQueue,
}

impl ExtractState {
    fn new(opts: &ExtractOptions) -> Self {
        Self {
            every_nth: opts.every_nth.max(1),
            score_sharpness: opts.sharpness_window > 0,
            window_pos: 0,
            decoded: 0,
            written: 0,
            best: None,
            encoder: EncodeQueue::new(),
        }
    }

    fn start_window(&mut self) {
        self.window_pos = 0;
        self.best = None;
    }

    fn accept(&mut self, sample: &gst::Sample, dest_dir: &Path) -> Result<(), ImportError> {
        self.decoded += 1;
        let position = self.window_pos;
        self.window_pos = (self.window_pos + 1) % self.every_nth;

        if !self.score_sharpness {
            if position == 0 {
                let frame = map_sample(sample)?.into_raw()?;
                self.written += 1;
                self.encoder.submit(frame, dest_dir, self.written)?;
            }
            return Ok(());
        }

        let mapped = map_sample(sample)?;
        let score = mapped.score()?;
        if self.best.as_ref().is_none_or(|(s, _)| score > *s) {
            self.best = Some((score, mapped.into_raw()?));
        }
        if position == self.every_nth - 1 {
            self.flush(dest_dir)?;
        }
        Ok(())
    }

    fn flush(&mut self, dest_dir: &Path) -> Result<(), ImportError> {
        if let Some((_, frame)) = self.best.take() {
            self.written += 1;
            self.encoder.submit(frame, dest_dir, self.written)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), ImportError> {
        self.encoder.finish()
    }
}

fn pump_frames(
    sink: &AppSink,
    bus: &gst::Bus,
    dest_dir: &Path,
    state: &mut ExtractState,
    section: Option<Section>,
    progress: &mut impl FnMut(u32),
) -> Result<(), ImportError> {
    loop {
        if let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_mseconds(100)) {
            if let Some(section) = section {
                let Some(t) = sample_seconds(&sample) else {
                    continue;
                };
                if t > section.end_s {
                    state.flush(dest_dir)?;
                    return Ok(());
                }
                if t < section.start_s {
                    continue;
                }
            }
            state.accept(&sample, dest_dir)?;
            progress(state.decoded);
        } else if sink.is_eos() {
            state.flush(dest_dir)?;
            return Ok(());
        } else if let Some(msg) = bus.pop_filtered(&[gst::MessageType::Error]) {
            return Err(ImportError::Decode(bus_error_text(&msg)));
        }
    }
}

fn pump_linear(
    sink: &AppSink,
    bus: &gst::Bus,
    video: &Path,
    dest_dir: &Path,
    opts: &ExtractOptions,
    progress: &mut impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    let mut state = ExtractState::new(opts);
    let mut per_section = vec![0u32; opts.sections.len()];
    let mut inside: Option<usize> = None;
    loop {
        if let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_mseconds(100)) {
            let Some(t) = sample_seconds(&sample) else {
                continue;
            };
            let wanted = opts.sections.index_at(t);
            if wanted != inside {
                if let Some(index) = inside {
                    let before = state.written;
                    state.flush(dest_dir)?;
                    per_section[index] += state.written - before;
                }
                state.start_window();
            }
            inside = wanted;
            if let Some(index) = wanted {
                let before = state.written;
                state.accept(&sample, dest_dir)?;
                per_section[index] += state.written - before;
                progress(state.decoded);
            }
        } else if sink.is_eos() {
            break;
        } else if let Some(msg) = bus.pop_filtered(&[gst::MessageType::Error]) {
            return Err(ImportError::Decode(bus_error_text(&msg)));
        }
    }
    if let Some(index) = inside {
        let before = state.written;
        state.flush(dest_dir)?;
        per_section[index] += state.written - before;
    }
    state.finish()?;
    if state.decoded == 0 {
        return Err(ImportError::Decode(
            "the selected sections produced no frames".into(),
        ));
    }
    let skipped = opts
        .sections
        .as_slice()
        .iter()
        .zip(per_section)
        .filter(|(_, written)| *written == 0)
        .map(|(section, _)| (video.to_path_buf(), empty_section_reason(section)))
        .collect();
    Ok(ImportReport {
        imported: state.written,
        skipped,
    })
}

fn sample_seconds(sample: &gst::Sample) -> Option<f64> {
    let pts = sample.buffer()?.pts()?;
    Some(pts.nseconds() as f64 / 1e9)
}

fn bus_error_text(msg: &gst::Message) -> String {
    match msg.view() {
        gst::MessageView::Error(e) => format!(
            "{} ({})",
            e.error(),
            e.debug().map(|d| d.to_string()).unwrap_or_default()
        ),
        _ => "unknown pipeline error".into(),
    }
}

const FIXED_ONE: f64 = 65536.0;

#[derive(Clone, Copy)]
struct YuvCoeffs {
    y_mul: i32,
    y_off: i32,
    r_v: i32,
    g_u: i32,
    g_v: i32,
    b_u: i32,
}

impl YuvCoeffs {
    fn from_info(info: &gst_video::VideoInfo) -> Self {
        let colorimetry = info.colorimetry();
        let (kr, kb) = match colorimetry.matrix() {
            gst_video::VideoColorMatrix::Bt709 => (0.2126, 0.0722),
            gst_video::VideoColorMatrix::Bt2020 => (0.2627, 0.0593),
            gst_video::VideoColorMatrix::Smpte240m => (0.212, 0.087),
            gst_video::VideoColorMatrix::Fcc => (0.3, 0.11),
            gst_video::VideoColorMatrix::Bt601 => (0.299, 0.114),
            _ if info.height() >= 720 => (0.2126, 0.0722),
            _ => (0.299, 0.114),
        };
        let kg = 1.0 - kr - kb;
        let full_range = colorimetry.range() == gst_video::VideoColorRange::Range0_255;
        let (y_scale, c_scale, y_off) = if full_range {
            (1.0, 1.0, 0)
        } else {
            (255.0 / 219.0, 255.0 / 224.0, 16)
        };
        Self {
            y_mul: (y_scale * FIXED_ONE).round() as i32,
            y_off,
            r_v: (2.0 * (1.0 - kr) * c_scale * FIXED_ONE).round() as i32,
            g_u: (-2.0 * kb * (1.0 - kb) / kg * c_scale * FIXED_ONE).round() as i32,
            g_v: (-2.0 * kr * (1.0 - kr) / kg * c_scale * FIXED_ONE).round() as i32,
            b_u: (2.0 * (1.0 - kb) * c_scale * FIXED_ONE).round() as i32,
        }
    }

    fn pixel(&self, y: u8, u: u8, v: u8) -> [u8; 3] {
        let luma = (i32::from(y) - self.y_off) * self.y_mul;
        let cb = i32::from(u) - 128;
        let cr = i32::from(v) - 128;
        [
            from_fixed(luma + cr * self.r_v),
            from_fixed(luma + cb * self.g_u + cr * self.g_v),
            from_fixed(luma + cb * self.b_u),
        ]
    }
}

fn from_fixed(value: i32) -> u8 {
    ((value + 32768) >> 16).clamp(0, 255) as u8
}

enum RawPixels {
    Rgb(Vec<u8>),
    I420 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        coeffs: YuvCoeffs,
    },
    Nv12 {
        y: Vec<u8>,
        uv: Vec<u8>,
        coeffs: YuvCoeffs,
    },
}

struct RawFrame {
    width: usize,
    height: usize,
    pixels: RawPixels,
}

impl RawFrame {
    fn score(&self) -> f64 {
        let (w, h) = (self.width, self.height);
        match &self.pixels {
            RawPixels::Rgb(data) => score_rgb(data, w * 3, w, h),
            RawPixels::I420 { y, .. } | RawPixels::Nv12 { y, .. } => score_luma(y, w, w, h),
        }
    }

    fn into_rgb(self) -> Result<RgbImage, ImportError> {
        let (w, h) = (self.width, self.height);
        let chroma_w = w.div_ceil(2);
        let data = match self.pixels {
            RawPixels::Rgb(data) => data,
            RawPixels::I420 { y, u, v, coeffs } => {
                planar_to_rgb(&y, w, &u, chroma_w, 1, &v, chroma_w, 1, w, h, coeffs)
            }
            RawPixels::Nv12 { y, uv, coeffs } => planar_to_rgb(
                &y,
                w,
                &uv,
                chroma_w * 2,
                2,
                &uv[1..],
                chroma_w * 2,
                2,
                w,
                h,
                coeffs,
            ),
        };
        RgbImage::from_raw(w as u32, h as u32, data)
            .ok_or_else(|| ImportError::Decode("frame buffer size mismatch".into()))
    }
}

#[allow(clippy::too_many_arguments)]
fn planar_to_rgb(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    u_step: usize,
    v: &[u8],
    v_stride: usize,
    v_step: usize,
    w: usize,
    h: usize,
    coeffs: YuvCoeffs,
) -> Vec<u8> {
    let chroma_w = w.div_ceil(2);
    let chroma_h = h.div_ceil(2);
    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(row, out_row)| {
            let luma = &y[row * y_stride..row * y_stride + w];
            let chroma_row = (row / 2).min(chroma_h - 1);
            let u_row = &u[chroma_row * u_stride..];
            let v_row = &v[chroma_row * v_stride..];
            for (x, out_pixel) in out_row.chunks_exact_mut(3).enumerate() {
                let cx = (x / 2).min(chroma_w - 1);
                out_pixel.copy_from_slice(&coeffs.pixel(
                    luma[x],
                    u_row[cx * u_step],
                    v_row[cx * v_step],
                ));
            }
        });
    out
}

fn subsample_step(w: usize, h: usize) -> usize {
    w.max(h).div_ceil(SCORE_MAX_EDGE).max(1)
}

fn score_luma(y: &[u8], stride: usize, w: usize, h: usize) -> f64 {
    let step = subsample_step(w, h);
    let (small_w, small_h) = (w.div_ceil(step), h.div_ceil(step));
    let mut small = Vec::with_capacity(small_w * small_h);
    for row in 0..small_h {
        let base = row * step * stride;
        for col in 0..small_w {
            small.push(y[base + col * step]);
        }
    }
    variance_of_laplacian_par(&small, small_w as u32, small_h as u32)
}

fn score_rgb(data: &[u8], stride: usize, w: usize, h: usize) -> f64 {
    let step = subsample_step(w, h);
    let (small_w, small_h) = (w.div_ceil(step), h.div_ceil(step));
    let mut small = Vec::with_capacity(small_w * small_h);
    for row in 0..small_h {
        let base = row * step * stride;
        for col in 0..small_w {
            let at = base + col * step * 3;
            let luma = 77 * u32::from(data[at])
                + 150 * u32::from(data[at + 1])
                + 29 * u32::from(data[at + 2]);
            small.push((luma >> 8) as u8);
        }
    }
    variance_of_laplacian_par(&small, small_w as u32, small_h as u32)
}

fn copy_plane(
    src: &[u8],
    stride: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<Vec<u8>, ImportError> {
    if rows == 0 || row_bytes == 0 {
        return Ok(Vec::new());
    }
    if stride < row_bytes || src.len() < (rows - 1) * stride + row_bytes {
        return Err(ImportError::Decode(format!(
            "plane too small: {} bytes for {rows} rows of {row_bytes} at stride {stride}",
            src.len()
        )));
    }
    let mut out = Vec::with_capacity(row_bytes * rows);
    for row in 0..rows {
        out.extend_from_slice(&src[row * stride..row * stride + row_bytes]);
    }
    Ok(out)
}

type VideoFrame<'a> = gst_video::VideoFrameRef<&'a gst::BufferRef>;

enum Mapped<'a> {
    Video(Box<VideoFrame<'a>>),
    Owned(RawFrame),
}

impl Mapped<'_> {
    fn score(&self) -> Result<f64, ImportError> {
        match self {
            Mapped::Owned(frame) => Ok(frame.score()),
            Mapped::Video(frame) => {
                let (w, h) = frame_size(frame)?;
                let stride = plane_stride(frame, 0)?;
                let plane = plane_data(frame, 0)?;
                match frame.format() {
                    gst_video::VideoFormat::Nv12 | gst_video::VideoFormat::I420 => {
                        check_plane(plane, stride, w, h)?;
                        Ok(score_luma(plane, stride, w, h))
                    }
                    gst_video::VideoFormat::Rgb => {
                        check_plane(plane, stride, w * 3, h)?;
                        Ok(score_rgb(plane, stride, w, h))
                    }
                    other => Err(unsupported_format(other)),
                }
            }
        }
    }

    fn into_raw(self) -> Result<RawFrame, ImportError> {
        let frame = match self {
            Mapped::Owned(frame) => return Ok(frame),
            Mapped::Video(frame) => frame,
        };
        let (w, h) = frame_size(&frame)?;
        let chroma_w = w.div_ceil(2);
        let chroma_h = h.div_ceil(2);
        let pixels = match frame.format() {
            gst_video::VideoFormat::I420 => RawPixels::I420 {
                y: copy_plane(plane_data(&frame, 0)?, plane_stride(&frame, 0)?, w, h)?,
                u: copy_plane(
                    plane_data(&frame, 1)?,
                    plane_stride(&frame, 1)?,
                    chroma_w,
                    chroma_h,
                )?,
                v: copy_plane(
                    plane_data(&frame, 2)?,
                    plane_stride(&frame, 2)?,
                    chroma_w,
                    chroma_h,
                )?,
                coeffs: YuvCoeffs::from_info(frame.info()),
            },
            gst_video::VideoFormat::Nv12 => RawPixels::Nv12 {
                y: copy_plane(plane_data(&frame, 0)?, plane_stride(&frame, 0)?, w, h)?,
                uv: copy_plane(
                    plane_data(&frame, 1)?,
                    plane_stride(&frame, 1)?,
                    chroma_w * 2,
                    chroma_h,
                )?,
                coeffs: YuvCoeffs::from_info(frame.info()),
            },
            gst_video::VideoFormat::Rgb => RawPixels::Rgb(copy_plane(
                plane_data(&frame, 0)?,
                plane_stride(&frame, 0)?,
                w * 3,
                h,
            )?),
            other => return Err(unsupported_format(other)),
        };
        Ok(RawFrame {
            width: w,
            height: h,
            pixels,
        })
    }
}

fn unsupported_format(format: gst_video::VideoFormat) -> ImportError {
    ImportError::Decode(format!("unsupported frame format {format:?}"))
}

fn frame_size(frame: &VideoFrame<'_>) -> Result<(usize, usize), ImportError> {
    let (w, h) = (frame.width() as usize, frame.height() as usize);
    if w == 0 || h == 0 {
        return Err(ImportError::Decode(format!("bad frame size {w}x{h}")));
    }
    Ok((w, h))
}

fn plane_stride(frame: &VideoFrame<'_>, plane: usize) -> Result<usize, ImportError> {
    let strides = frame.plane_stride();
    let stride = strides
        .get(plane)
        .copied()
        .ok_or_else(|| ImportError::Decode(format!("frame has no plane {plane}")))?;
    if stride <= 0 {
        return Err(ImportError::Decode(format!(
            "plane {plane} has a non-positive stride {stride}"
        )));
    }
    Ok(stride as usize)
}

fn plane_data<'a>(frame: &'a VideoFrame<'a>, plane: u32) -> Result<&'a [u8], ImportError> {
    frame
        .plane_data(plane)
        .map_err(|e| ImportError::Decode(format!("plane {plane} not readable: {e}")))
}

fn check_plane(
    plane: &[u8],
    stride: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<(), ImportError> {
    if stride < row_bytes || plane.len() < (rows - 1) * stride + row_bytes {
        return Err(ImportError::Decode(format!(
            "plane too small: {} bytes for {rows} rows of {row_bytes} at stride {stride}",
            plane.len()
        )));
    }
    Ok(())
}

fn map_sample(sample: &gst::Sample) -> Result<Mapped<'_>, ImportError> {
    let caps = sample
        .caps()
        .ok_or_else(|| ImportError::Decode("sample has no caps".into()))?;
    let buffer = sample
        .buffer()
        .ok_or_else(|| ImportError::Decode("sample has no buffer".into()))?;
    let Ok(info) = gst_video::VideoInfo::from_caps(caps) else {
        return Ok(Mapped::Owned(packed_rgb(caps, buffer)?));
    };
    match gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &info) {
        Ok(frame) => Ok(Mapped::Video(Box::new(frame))),
        Err(e) => Err(ImportError::Decode(format!("frame not mappable: {e}"))),
    }
}

fn packed_rgb(caps: &gst::CapsRef, buffer: &gst::BufferRef) -> Result<RawFrame, ImportError> {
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
    Ok(RawFrame {
        width: w,
        height: h,
        pixels: RawPixels::Rgb(copy_plane(data, stride, row, h)?),
    })
}

fn write_jpeg(frame: RawFrame, path: &Path) -> Result<(), ImportError> {
    let img = frame.into_rgb()?;
    let file = std::fs::File::create(path)?;
    let mut writer = std::io::BufWriter::new(file);
    let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, JPEG_QUALITY);
    img.write_with_encoder(encoder)
        .map_err(|e| ImportError::Decode(format!("jpeg encode failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_orders_the_pair() {
        assert_eq!(Section::new(3.0, 1.0), Section::new(1.0, 3.0));
        assert_eq!(Section::new(1.0, 3.0).duration_s(), 2.0);
    }

    #[test]
    fn insert_keeps_the_list_sorted() {
        let mut list = SectionList::new();
        list.insert(Section::new(5.0, 6.0));
        list.insert(Section::new(1.0, 2.0));
        assert_eq!(
            list.as_slice(),
            &[Section::new(1.0, 2.0), Section::new(5.0, 6.0)]
        );
    }

    #[test]
    fn overlapping_inserts_merge() {
        let mut list = SectionList::new();
        list.insert(Section::new(1.0, 3.0));
        list.insert(Section::new(2.0, 5.0));
        assert_eq!(list.as_slice(), &[Section::new(1.0, 5.0)]);

        list.insert(Section::new(7.0, 8.0));
        list.insert(Section::new(4.0, 7.5));
        assert_eq!(list.as_slice(), &[Section::new(1.0, 8.0)]);
    }

    #[test]
    fn touching_sections_merge() {
        let mut list = SectionList::new();
        list.insert(Section::new(1.0, 2.0));
        list.insert(Section::new(2.0, 3.0));
        assert_eq!(list.as_slice(), &[Section::new(1.0, 3.0)]);
    }

    #[test]
    fn zero_length_inserts_are_ignored() {
        let mut list = SectionList::new();
        list.insert(Section::new(2.0, 2.0));
        assert!(list.is_empty());
    }

    #[test]
    fn remove_drops_one_section() {
        let mut list =
            SectionList::from_sections(vec![Section::new(1.0, 2.0), Section::new(4.0, 5.0)]);
        list.remove(0);
        assert_eq!(list.as_slice(), &[Section::new(4.0, 5.0)]);
        list.remove(9);
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn set_edge_moves_one_side_and_reports_the_new_index() {
        let mut list =
            SectionList::from_sections(vec![Section::new(1.0, 2.0), Section::new(4.0, 5.0)]);
        let (index, edge) = list.set_edge(0, Edge::End, 3.0);
        assert_eq!((index, edge), (0, Edge::End));
        assert_eq!(list.as_slice()[0], Section::new(1.0, 3.0));

        let (index, edge) = list.set_edge(0, Edge::End, 4.5);
        assert_eq!(list.as_slice(), &[Section::new(1.0, 5.0)]);
        assert_eq!(index, 0, "the merged section keeps the dragged index");
        assert_eq!(edge, Edge::End);
    }

    #[test]
    fn set_edge_dragged_past_the_far_side_flips_it() {
        let mut list = SectionList::from_sections(vec![Section::new(1.0, 2.0)]);
        let (index, edge) = list.set_edge(0, Edge::Start, 3.0);
        assert_eq!(list.as_slice(), &[Section::new(2.0, 3.0)]);
        assert_eq!((index, edge), (0, Edge::End));
    }

    #[test]
    fn dragging_an_edge_past_the_far_side_keeps_the_anchor() {
        let mut list = SectionList::from_sections(vec![Section::new(2.0, 8.0)]);
        let mut held = (0usize, Edge::End);
        for (t, want) in [
            (7.0, Section::new(2.0, 7.0)),
            (5.0, Section::new(2.0, 5.0)),
            (3.0, Section::new(2.0, 3.0)),
            (1.5, Section::new(1.5, 2.0)),
            (1.0, Section::new(1.0, 2.0)),
            (0.5, Section::new(0.5, 2.0)),
            (4.0, Section::new(2.0, 4.0)),
            (9.0, Section::new(2.0, 9.0)),
        ] {
            held = list.set_edge(held.0, held.1, t);
            assert_eq!(list.as_slice(), &[want], "after dragging to {t}");
        }
    }

    #[test]
    fn set_edge_on_a_missing_index_is_a_no_op() {
        let mut list = SectionList::from_sections(vec![Section::new(1.0, 2.0)]);
        assert_eq!(list.set_edge(7, Edge::Start, 5.0), (7, Edge::Start));
        assert_eq!(list.as_slice(), &[Section::new(1.0, 2.0)]);
    }

    #[test]
    fn index_at_finds_the_covering_section() {
        let list = SectionList::from_sections(vec![Section::new(1.0, 2.0), Section::new(4.0, 5.0)]);
        assert_eq!(list.index_at(1.5), Some(0));
        assert_eq!(list.index_at(4.5), Some(1));
        assert_eq!(list.index_at(3.0), None);
    }

    #[test]
    fn edge_at_prefers_the_nearest_edge_in_tolerance() {
        let list = SectionList::from_sections(vec![Section::new(1.0, 2.0)]);
        assert_eq!(list.edge_at(1.05, 0.1), Some((0, Edge::Start)));
        assert_eq!(list.edge_at(1.97, 0.1), Some((0, Edge::End)));
        assert_eq!(list.edge_at(1.5, 0.1), None);
    }

    #[test]
    fn total_duration_sums_the_sections() {
        let list = SectionList::from_sections(vec![Section::new(1.0, 2.0), Section::new(4.0, 6.0)]);
        assert_eq!(list.total_duration_s(), 3.0);
    }

    const TEST_W: u32 = 8;
    const TEST_H: u32 = 8;

    fn rgb_buffer(pts: Option<gst::ClockTime>) -> gst::Buffer {
        let mut buffer = gst::Buffer::with_size((TEST_W * TEST_H * 3) as usize)
            .expect("allocate an RGB test buffer");
        {
            let b = buffer.get_mut().expect("buffer is uniquely owned");
            b.set_pts(pts);
            b.set_dts(gst::ClockTime::NONE);
            b.map_writable()
                .expect("buffer is writable")
                .as_mut_slice()
                .fill(0x40);
        }
        buffer
    }

    fn pump_with_timestamps(
        section: Option<Section>,
        stamps: &[Option<gst::ClockTime>],
    ) -> (u32, u32) {
        gst::init().expect("gst init");
        let pipeline = gst::parse::launch(
            "appsrc name=src format=time is-live=false \
             ! appsink name=sink sync=false",
        )
        .expect("parse appsrc pipeline");
        let bin = pipeline
            .clone()
            .downcast::<gst::Bin>()
            .expect("pipeline is a bin");
        let src = bin
            .by_name("src")
            .and_then(|e| e.downcast::<gstreamer_app::AppSrc>().ok())
            .expect("appsrc");
        let sink = bin
            .by_name("sink")
            .and_then(|e| e.downcast::<AppSink>().ok())
            .expect("appsink");
        src.set_caps(Some(
            &gst::Caps::builder("video/x-raw")
                .field("format", "RGB")
                .field("width", TEST_W as i32)
                .field("height", TEST_H as i32)
                .field("framerate", gst::Fraction::new(30, 1))
                .build(),
        ));

        let bus = pipeline.bus().expect("bus");
        pipeline
            .set_state(gst::State::Playing)
            .expect("appsrc pipeline to playing");
        for stamp in stamps {
            src.push_buffer(rgb_buffer(*stamp)).expect("push buffer");
        }
        src.end_of_stream().expect("end of stream");

        let tmp = tempfile::tempdir().expect("tempdir");
        let opts = ExtractOptions {
            every_nth: 1,
            sharpness_window: 0,
            sections: SectionList::new(),
        };
        let mut state = ExtractState::new(&opts);
        let result = pump_frames(&sink, &bus, tmp.path(), &mut state, section, &mut |_| {});
        let _ = pipeline.set_state(gst::State::Null);
        result.expect("pump_frames");
        (state.decoded, state.written)
    }

    #[test]
    fn a_section_drops_samples_without_a_timestamp() {
        let (decoded, written) = pump_with_timestamps(
            Some(Section::new(0.0, 1.0)),
            &[
                Some(gst::ClockTime::from_mseconds(500)),
                None,
                Some(gst::ClockTime::from_seconds(5)),
            ],
        );
        assert_eq!(
            decoded, 1,
            "only the in-section stamped buffer may be decoded"
        );
        assert_eq!(written, 1);
    }

    #[test]
    fn whole_video_mode_still_accepts_samples_without_a_timestamp() {
        let (decoded, written) = pump_with_timestamps(
            None,
            &[
                Some(gst::ClockTime::from_mseconds(500)),
                None,
                Some(gst::ClockTime::from_seconds(5)),
            ],
        );
        assert_eq!(decoded, 3, "with no section every buffer is kept");
        assert_eq!(written, 3);
    }
}
