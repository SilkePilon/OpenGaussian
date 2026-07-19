use crate::{ImportError, ImportReport, sharpness::variance_of_laplacian};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::AppSink;
use image::RgbImage;
use std::path::Path;

const JPEG_QUALITY: u8 = 92;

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

    pub fn set_edge(&mut self, index: usize, edge: Edge, t: f64) -> usize {
        let Some(current) = self.0.get(index).copied() else {
            return index;
        };
        let moved = match edge {
            Edge::Start => Section::new(t, current.end_s),
            Edge::End => Section::new(current.start_s, t),
        };
        if moved.duration_s() <= 0.0 {
            return index;
        }
        self.0[index] = moved;
        self.normalise();
        self.0
            .iter()
            .position(|s| s.contains(moved.start_s) && s.contains(moved.end_s))
            .unwrap_or(0)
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
        "uridecodebin uri={uri} ! videoconvert ! video/x-raw,format=RGB \
         ! appsink name=sink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .map_err(|e| ImportError::Gst(format!("pipeline construction failed: {e}")))?;

    let result = run_pipeline(&pipeline, dest_dir, opts, &mut progress);
    let _ = pipeline.set_state(gst::State::Null);
    result
}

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

    let mut state = ExtractState::new(opts);
    if opts.sections.is_empty() {
        pump_frames(&sink, &bus, dest_dir, &mut state, None, progress)?;
    } else {
        if pipeline.state(gst::ClockTime::from_seconds(10)).0.is_err() {
            return pump_linear(&sink, &bus, dest_dir, opts, progress);
        }
        for section in opts.sections.as_slice() {
            if !seek_to(pipeline, section.start_s) {
                return pump_linear(&sink, &bus, dest_dir, opts, progress);
            }
            state.start_window();
            pump_frames(&sink, &bus, dest_dir, &mut state, Some(*section), progress)?;
        }
    }
    state.flush(dest_dir)?;

    if state.decoded == 0 {
        return Err(ImportError::Decode("video produced no frames".into()));
    }
    Ok(ImportReport {
        imported: state.written,
        skipped: Vec::new(),
    })
}

fn seek_to(pipeline: &gst::Element, seconds: f64) -> bool {
    let position = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1e9) as u64);
    pipeline
        .seek_simple(gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE, position)
        .is_ok()
}

struct ExtractState {
    every_nth: u32,
    score_sharpness: bool,
    window_pos: u32,
    decoded: u32,
    written: u32,
    best: Option<(f64, RgbImage)>,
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
        }
    }

    fn start_window(&mut self) {
        self.window_pos = 0;
        self.best = None;
    }

    fn accept(&mut self, frame: RgbImage, dest_dir: &Path) -> Result<(), ImportError> {
        self.decoded += 1;
        let position = self.window_pos;
        self.window_pos = (self.window_pos + 1) % self.every_nth;

        if !self.score_sharpness {
            if position == 0 {
                self.written += 1;
                write_jpeg(&frame, dest_dir, self.written)?;
            }
            return Ok(());
        }

        let score = variance_of_laplacian(
            image::imageops::grayscale(&frame).as_raw(),
            frame.width(),
            frame.height(),
        );
        if self.best.as_ref().is_none_or(|(s, _)| score > *s) {
            self.best = Some((score, frame));
        }
        if position == self.every_nth - 1 {
            self.flush(dest_dir)?;
        }
        Ok(())
    }

    fn flush(&mut self, dest_dir: &Path) -> Result<(), ImportError> {
        if let Some((_, img)) = self.best.take() {
            self.written += 1;
            write_jpeg(&img, dest_dir, self.written)?;
        }
        Ok(())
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
            let seconds = sample_seconds(&sample);
            if let (Some(section), Some(t)) = (section, seconds) {
                if t > section.end_s {
                    state.flush(dest_dir)?;
                    return Ok(());
                }
                if t < section.start_s {
                    continue;
                }
            }
            let frame = sample_to_rgb(&sample)?;
            state.accept(frame, dest_dir)?;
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
    dest_dir: &Path,
    opts: &ExtractOptions,
    progress: &mut impl FnMut(u32),
) -> Result<ImportReport, ImportError> {
    let mut state = ExtractState::new(opts);
    let mut inside = false;
    loop {
        if let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_mseconds(100)) {
            let Some(t) = sample_seconds(&sample) else {
                continue;
            };
            let wanted = opts.sections.index_at(t).is_some();
            if wanted && !inside {
                state.start_window();
            }
            if !wanted && inside {
                state.flush(dest_dir)?;
            }
            inside = wanted;
            if wanted {
                let frame = sample_to_rgb(&sample)?;
                state.accept(frame, dest_dir)?;
                progress(state.decoded);
            }
        } else if sink.is_eos() {
            break;
        } else if let Some(msg) = bus.pop_filtered(&[gst::MessageType::Error]) {
            return Err(ImportError::Decode(bus_error_text(&msg)));
        }
    }
    state.flush(dest_dir)?;
    if state.decoded == 0 {
        return Err(ImportError::Decode(
            "the selected sections produced no frames".into(),
        ));
    }
    Ok(ImportReport {
        imported: state.written,
        skipped: Vec::new(),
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

fn write_jpeg(img: &RgbImage, dest_dir: &Path, index: u32) -> Result<(), ImportError> {
    let path = dest_dir.join(format!("frame_{index:05}.jpg"));
    let file = std::fs::File::create(&path)?;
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
        let index = list.set_edge(0, Edge::End, 3.0);
        assert_eq!(index, 0);
        assert_eq!(list.as_slice()[0], Section::new(1.0, 3.0));

        let index = list.set_edge(0, Edge::End, 4.5);
        assert_eq!(list.as_slice(), &[Section::new(1.0, 5.0)]);
        assert_eq!(index, 0, "the merged section keeps the dragged index");
    }

    #[test]
    fn set_edge_dragged_past_the_far_side_flips_it() {
        let mut list = SectionList::from_sections(vec![Section::new(1.0, 2.0)]);
        list.set_edge(0, Edge::Start, 3.0);
        assert_eq!(list.as_slice(), &[Section::new(2.0, 3.0)]);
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
}
