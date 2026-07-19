use crate::{ImportError, ImportReport, sharpness::variance_of_laplacian};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::AppSink;
use image::RgbImage;
use std::path::{Path, PathBuf};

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
        "uridecodebin uri={uri} ! videoconvert ! video/x-raw,format=RGB \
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
                let frame = sample_to_rgb(&sample)?;
                state.accept(frame, dest_dir)?;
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
