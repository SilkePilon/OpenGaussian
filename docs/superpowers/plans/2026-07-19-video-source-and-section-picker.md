# Video Source Picker and Section Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user import video from a local file or a YouTube URL and extract frames from any number of chosen sections instead of the whole clip.

**Architecture:** `og-io` gains a pure `SectionList` model plus a section-aware `extract_frames` that seeks per section, and a GTK-free `youtube` module wrapping `yt-dlp`. The app gains three focused modules — a source dialog, a yt-dlp installer, and a picker window with live playback via `gtk4paintablesink` — that hand `(PathBuf, ExtractOptions)` back to the existing import job in `stages/import.rs`.

**Tech Stack:** Rust 2024, GTK4 0.11 / libadwaita 0.9, GStreamer 0.25 (`gstreamer`, `gstreamer-app`, `gst-plugin-gtk4` 0.15), `ureq` 2 for downloads, `serde_json`, `tokio` for blocking work off the GLib main loop.

## Global Constraints

- **No code comments anywhere.** No `//`, `///`, `//!`, or `/* */` in any `.rs` or `.wgsl` file. This is a standing user requirement across the repo.
- Workspace dependency versions are pinned in the root `Cargo.toml`; new crate deps must use `{ workspace = true }` after being added there.
- `gst-plugin-gtk4 = "0.15"` is the only version compatible with the pinned `gstreamer 0.25` + `gtk4 0.11`; do not bump either to satisfy it.
- Downloads use `ureq` with the same timeouts as `og-sfm::install` (20 s connect, 300 s total).
- Long-running work never blocks the GLib main loop: use `crate::runtime().spawn_blocking` plus a `tokio::sync::mpsc` channel drained by `glib::spawn_future_local`, as in `stages/import.rs`.
- Cancellation uses `Arc<AtomicBool>`, matching `og_sfm::install::install`.
- No automated test may touch the network.
- After every task: `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.

---

## File Structure

**Created:**
- `crates/og-io/src/youtube.rs` — yt-dlp resolve/install/probe/download. No GTK.
- `apps/opengaussian/src/ytdlp_installer.rs` — install/update dialog pages.
- `apps/opengaussian/src/video_source.rs` — source dialog, URL entry, download progress.
- `apps/opengaussian/src/video_picker.rs` — picker window: playback, timeline, sections.
- `crates/og-io/tests/video_sections.rs` — section extraction against a colour-coded fixture.

**Modified:**
- `crates/og-io/src/video.rs` — `Section`, `SectionList`, section-aware extraction.
- `crates/og-io/src/lib.rs` — `pub mod youtube;`.
- `crates/og-io/Cargo.toml` — add `ureq`.
- `crates/og-core/src/project.rs` — `source_dir()`, delete it in `delete_artifacts`.
- `apps/opengaussian/src/main.rs` — declare the three new modules, register the GTK sink.
- `apps/opengaussian/src/stages/import.rs` — route "Add Video…" and video drops to the new flow.
- `apps/opengaussian/src/window.rs` — `OPENGAUSSIAN_AUTORUN_VIDEO_PICKER` debug hook.
- `apps/opengaussian/Cargo.toml` — add `gstreamer`, `gst-plugin-gtk4`.
- `crates/og-io/tests/video_extract.rs` — existing `ExtractOptions` literals gain `sections`.
- `README.md`, `docs/DEVELOPMENT.md` — document yt-dlp and the picker.

---

### Task 1: Section model

**Files:**
- Modify: `crates/og-io/src/video.rs:10-14`
- Modify: `crates/og-io/tests/video_extract.rs` (four `ExtractOptions` literals)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `og_io::video::Section { pub start_s: f64, pub end_s: f64 }` — `Clone, Copy, Debug, PartialEq`
  - `Section::new(start_s: f64, end_s: f64) -> Section` (orders the pair, so `new(3.0, 1.0) == new(1.0, 3.0)`)
  - `Section::duration_s(&self) -> f64`
  - `Section::contains(&self, t: f64) -> bool`
  - `SectionList` — `Clone, Debug, Default, PartialEq`
  - `SectionList::new() -> Self`, `SectionList::from_sections(Vec<Section>) -> Self`
  - `SectionList::insert(&mut self, Section)`, `remove(&mut self, index: usize)`
  - `SectionList::set_edge(&mut self, index: usize, edge: Edge, t: f64) -> usize`
  - `SectionList::as_slice(&self) -> &[Section]`, `len`, `is_empty`, `total_duration_s`
  - `SectionList::index_at(&self, t: f64) -> Option<usize>`
  - `SectionList::edge_at(&self, t: f64, tolerance_s: f64) -> Option<(usize, Edge)>`
  - `Edge { Start, End }` — `Clone, Copy, Debug, PartialEq, Eq`
  - `ExtractOptions { pub every_nth: u32, pub sharpness_window: u32, pub sections: SectionList }` — `Clone, Debug`, no longer `Copy`

- [ ] **Step 1: Write the failing tests**

Append to `crates/og-io/src/video.rs`:

```rust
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
        let mut list = SectionList::from_sections(vec![
            Section::new(1.0, 2.0),
            Section::new(4.0, 5.0),
        ]);
        list.remove(0);
        assert_eq!(list.as_slice(), &[Section::new(4.0, 5.0)]);
        list.remove(9);
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn set_edge_moves_one_side_and_reports_the_new_index() {
        let mut list = SectionList::from_sections(vec![
            Section::new(1.0, 2.0),
            Section::new(4.0, 5.0),
        ]);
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
        let list = SectionList::from_sections(vec![
            Section::new(1.0, 2.0),
            Section::new(4.0, 5.0),
        ]);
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
        let list = SectionList::from_sections(vec![
            Section::new(1.0, 2.0),
            Section::new(4.0, 6.0),
        ]);
        assert_eq!(list.total_duration_s(), 3.0);
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p og-io --lib video::`
Expected: FAIL — `cannot find type Section in this scope`.

- [ ] **Step 3: Implement the model**

Replace the `ExtractOptions` declaration at `crates/og-io/src/video.rs:10-14` with:

```rust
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
            for (edge, at) in [
                (Edge::Start, section.start_s),
                (Edge::End, section.end_s),
            ] {
                let distance = (at - t).abs();
                if distance <= tolerance_s
                    && best.as_ref().is_none_or(|(_, _, b)| distance < *b)
                {
                    best = Some((index, edge, distance));
                }
            }
        }
        best.map(|(index, edge, _)| (index, edge))
    }

    fn normalise(&mut self) {
        self.0
            .sort_by(|a, b| a.start_s.partial_cmp(&b.start_s).unwrap_or(std::cmp::Ordering::Equal));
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
```

- [ ] **Step 4: Fix the existing callers**

`ExtractOptions` is no longer `Copy`, and it has a third field. In `crates/og-io/tests/video_extract.rs` add `sections: SectionList::new()` to all four literals and extend the import to `use og_io::video::{ExtractOptions, SectionList, extract_frames};`.

In `apps/opengaussian/src/stages/import.rs:334-337`, add the field:

```rust
            let opts = ExtractOptions {
                every_nth,
                sharpness_window: if sharp.is_active() { every_nth } else { 0 },
                sections: og_io::video::SectionList::new(),
            };
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cargo test -p og-io --lib video::` — expect 11 passing.
Run: `cargo build --workspace` — expect success.

- [ ] **Step 6: Commit**

```bash
git add crates/og-io/src/video.rs crates/og-io/tests/video_extract.rs apps/opengaussian/src/stages/import.rs
git commit -m "feat(io): add a sorted, self-merging section list for video extraction"
```

---

### Task 2: Section-aware extraction

**Files:**
- Modify: `crates/og-io/src/video.rs` (`extract_frames`, `run_pipeline`, `pump_frames`)
- Test: `crates/og-io/tests/video_sections.rs` (create)

**Interfaces:**
- Consumes: `Section`, `SectionList`, `ExtractOptions` from Task 1.
- Produces: `extract_frames(video: &Path, dest_dir: &Path, opts: &ExtractOptions, progress: impl FnMut(u32)) -> Result<ImportReport, ImportError>` — unchanged signature, now honouring `opts.sections`. An empty `SectionList` means the whole video.

- [ ] **Step 1: Write the failing test**

Create `crates/og-io/tests/video_sections.rs`:

```rust
use gstreamer as gst;
use gstreamer::prelude::*;
use og_io::video::{ExtractOptions, Section, SectionList, extract_frames};
use std::path::Path;

const RED: u32 = 0xffff0000;
const GREEN: u32 = 0xff00ff00;
const BLUE: u32 = 0xff0000ff;

fn build_colour_clip(out: &Path) -> bool {
    if let Err(e) = gst::init() {
        eprintln!("SKIP: gst::init() failed: {e}");
        return false;
    }
    for element in ["videotestsrc", "concat", "x264enc", "mp4mux", "filesink"] {
        if gst::ElementFactory::find(element).is_none() {
            eprintln!("SKIP: GStreamer element `{element}` not available");
            return false;
        }
    }

    let mut desc = format!(
        "concat name=c ! videoconvert ! x264enc key-int-max=10 ! mp4mux ! filesink location={}",
        out.display()
    );
    for colour in [RED, GREEN, BLUE] {
        desc.push_str(&format!(
            " videotestsrc pattern=solid-color foreground-color={colour} num-buffers=30 \
             ! video/x-raw,width=64,height=64,framerate=30/1 ! c."
        ));
    }

    let pipeline = gst::parse::launch(&desc).expect("parse encode pipeline");
    pipeline
        .set_state(gst::State::Playing)
        .expect("encode pipeline to playing");
    let bus = pipeline.bus().expect("encode pipeline has a bus");
    let msg = bus.timed_pop_filtered(
        gst::ClockTime::from_seconds(60),
        &[gst::MessageType::Eos, gst::MessageType::Error],
    );
    pipeline
        .set_state(gst::State::Null)
        .expect("encode pipeline to null");

    match msg {
        Some(msg) => match msg.view() {
            gst::MessageView::Eos(_) => true,
            gst::MessageView::Error(e) => panic!("encode pipeline error: {}", e.error()),
            _ => unreachable!("filtered to Eos/Error"),
        },
        None => panic!("encode pipeline timed out"),
    }
}

fn dominant_channel(path: &Path) -> char {
    let img = image::open(path).expect("decode extracted jpg").to_rgb8();
    let mut sums = [0u64; 3];
    for pixel in img.pixels() {
        for c in 0..3 {
            sums[c] += u64::from(pixel.0[c]);
        }
    }
    let max = sums.iter().copied().max().expect("three channels");
    match sums.iter().position(|s| *s == max) {
        Some(0) => 'r',
        Some(1) => 'g',
        _ => 'b',
    }
}

fn frames(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect("read dest dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    paths.sort();
    paths
}

#[test]
fn sections_extract_only_their_own_footage() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames");
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 0,
        sections: SectionList::from_sections(vec![
            Section::new(1.1, 1.9),
            Section::new(2.1, 2.9),
        ]),
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");

    let paths = frames(&dest);
    assert_eq!(paths.len() as u32, report.imported);
    assert!(
        report.imported >= 4,
        "two 0.8 s sections at 30 fps, every 10th => at least 4 frames, got {}",
        report.imported
    );

    let colours: String = paths.iter().map(|p| dominant_channel(p)).collect();
    assert!(
        colours.chars().all(|c| c == 'g' || c == 'b'),
        "sections cover only the green and blue seconds, got {colours}"
    );
    assert!(colours.contains('g'), "first section is green: {colours}");
    assert!(colours.contains('b'), "second section is blue: {colours}");
    assert_eq!(
        colours.find('b').expect("a blue frame"),
        colours.rfind('g').expect("a green frame") + 1,
        "output is ordered by time, greens then blues: {colours}"
    );
}

#[test]
fn an_empty_section_list_extracts_the_whole_clip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames_all");
    let opts = ExtractOptions {
        every_nth: 10,
        sharpness_window: 0,
        sections: SectionList::new(),
    };
    let report = extract_frames(&clip, &dest, &opts, |_| {}).expect("extract_frames");
    assert_eq!(report.imported, 9, "90 frames, every 10th");
}

#[test]
fn a_section_past_the_end_yields_an_error_not_a_hang() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clip = tmp.path().join("colours.mp4");
    if !build_colour_clip(&clip) {
        return;
    }

    let dest = tmp.path().join("frames_void");
    let opts = ExtractOptions {
        every_nth: 1,
        sharpness_window: 0,
        sections: SectionList::from_sections(vec![Section::new(60.0, 70.0)]),
    };
    assert!(extract_frames(&clip, &dest, &opts, |_| {}).is_err());
}
```

Add `image = { workspace = true }` to `[dev-dependencies]` in `crates/og-io/Cargo.toml` if it is not already reachable — it is a normal dependency, so no change should be needed; verify with `cargo test -p og-io --test video_sections` compiling.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p og-io --test video_sections`
Expected: FAIL — `sections_extract_only_their_own_footage` extracts red frames too, because `opts.sections` is ignored.

- [ ] **Step 3: Implement section seeking**

In `crates/og-io/src/video.rs`, replace `run_pipeline` and `pump_frames` with:

```rust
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
        pump_frames(&sink, &bus, dest_dir, opts, &mut state, None, progress)?;
    } else {
        for section in opts.sections.as_slice() {
            if !seek_to(pipeline, section.start_s) {
                return pump_linear(&sink, &bus, dest_dir, opts, progress);
            }
            state.start_window();
            pump_frames(
                &sink,
                &bus,
                dest_dir,
                opts,
                &mut state,
                Some(*section),
                progress,
            )?;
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
        .seek_simple(
            gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
            position,
        )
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
    opts: &ExtractOptions,
    state: &mut ExtractState,
    section: Option<Section>,
    progress: &mut impl FnMut(u32),
) -> Result<(), ImportError> {
    let _ = opts;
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
```

Note the two behaviour requirements this encodes: the window counter and sharpest-frame buffer reset at every section boundary (`start_window`), and the output counter (`written`) does not, so frames stay one continuous sequence.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p og-io --test video_sections --test video_extract`
Expected: PASS, 7 tests. If `sections_extract_only_their_own_footage` sees a red frame, the seek used `KEY_UNIT` instead of `ACCURATE` — recheck `seek_to`.

- [ ] **Step 5: Commit**

```bash
git add crates/og-io/src/video.rs crates/og-io/tests/video_sections.rs
git commit -m "feat(io): extract frames from selected video sections"
```

---

### Task 3: yt-dlp backend

**Files:**
- Create: `crates/og-io/src/youtube.rs`
- Modify: `crates/og-io/src/lib.rs:3-6`
- Modify: `crates/og-io/Cargo.toml`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `og_io::youtube::YoutubeError` — variants `Missing`, `Download(String)`, `Failed(String)`, `Stale(String)`, `Cancelled`, `Io(std::io::Error)`
  - `VideoInfo { pub id: String, pub title: String, pub duration_s: f64 }`
  - `Progress { pub percent: f64, pub eta: Option<String> }`
  - `default_bin_dir() -> Option<PathBuf>`
  - `resolve() -> Option<PathBuf>`
  - `binary_url(arch: &str) -> Option<&'static str>`
  - `install(dest_dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, YoutubeError>`
  - `update(bin: &Path) -> Result<String, YoutubeError>`
  - `probe(bin: &Path, url: &str) -> Result<VideoInfo, YoutubeError>`
  - `download(bin: &Path, url: &str, dest_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<PathBuf, YoutubeError>`
  - `download_args(url: &str, dest_dir: &Path) -> Vec<String>`
  - `parse_progress(line: &str) -> Option<Progress>`
  - `parse_info(json: &str) -> Result<VideoInfo, YoutubeError>`
  - `classify_failure(stderr_tail: &str) -> YoutubeError`

- [ ] **Step 1: Write the failing tests**

Create `crates/og-io/src/youtube.rs` containing only this test module for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_url_covers_the_supported_arches() {
        assert!(binary_url("x86_64").unwrap().ends_with("yt-dlp_linux"));
        assert!(
            binary_url("aarch64")
                .unwrap()
                .ends_with("yt-dlp_linux_aarch64")
        );
        assert!(binary_url("riscv64").is_none());
    }

    #[test]
    fn download_args_request_the_best_video_stream() {
        let args = download_args("https://youtu.be/abc", std::path::Path::new("/out"));
        let joined = args.join(" ");
        assert!(joined.contains("-f bv*/b"), "{joined}");
        assert!(joined.contains("--no-playlist"), "{joined}");
        assert!(joined.contains("--newline"), "{joined}");
        assert!(joined.contains("/out/%(id)s.%(ext)s"), "{joined}");
        assert_eq!(args.last().unwrap(), "https://youtu.be/abc");
    }

    #[test]
    fn parse_progress_reads_the_template_lines() {
        let p = parse_progress("dl:42.7%:00:31").expect("progress");
        assert!((p.percent - 42.7).abs() < 1e-6);
        assert_eq!(p.eta.as_deref(), Some("00:31"));

        let p = parse_progress("dl:  7.0%:NA").expect("progress");
        assert!((p.percent - 7.0).abs() < 1e-6);
        assert_eq!(p.eta, None);

        assert!(parse_progress("[youtube] abc: Downloading webpage").is_none());
        assert!(parse_progress("dl:NA%:NA").is_none());
    }

    #[test]
    fn parse_info_reads_the_dump_json_fields() {
        let json = r#"{"id":"dQw4w9WgXcQ","title":"Test Clip","duration":212.0,"extra":1}"#;
        let info = parse_info(json).expect("info");
        assert_eq!(info.id, "dQw4w9WgXcQ");
        assert_eq!(info.title, "Test Clip");
        assert!((info.duration_s - 212.0).abs() < 1e-6);
    }

    #[test]
    fn parse_info_rejects_a_missing_id() {
        assert!(parse_info(r#"{"title":"no id"}"#).is_err());
        assert!(parse_info("not json").is_err());
    }

    #[test]
    fn parse_info_tolerates_a_live_stream_without_duration() {
        let info = parse_info(r#"{"id":"live1","title":"Live"}"#).expect("info");
        assert_eq!(info.duration_s, 0.0);
    }

    #[test]
    fn a_signature_failure_is_reported_as_stale() {
        let err = classify_failure("ERROR: unable to extract player signature nsig");
        assert!(matches!(err, YoutubeError::Stale(_)), "{err:?}");
        let err = classify_failure("ERROR: Private video. Sign in if you've been granted access");
        assert!(matches!(err, YoutubeError::Failed(_)), "{err:?}");
    }
}
```

- [ ] **Step 2: Run the tests to verify they fail**

First wire the module up. In `crates/og-io/src/lib.rs`, add `pub mod youtube;` after `pub mod video;`. In `crates/og-io/Cargo.toml`, add `ureq = { workspace = true }` to `[dependencies]`.

Run: `cargo test -p og-io --lib youtube::`
Expected: FAIL — `cannot find function binary_url in this scope`.

- [ ] **Step 3: Implement the module**

Prepend to `crates/og-io/src/youtube.rs`:

```rust
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, thiserror::Error)]
pub enum YoutubeError {
    #[error("yt-dlp is not installed")]
    Missing,
    #[error("download failed: {0}")]
    Download(String),
    #[error("yt-dlp failed: {0}")]
    Failed(String),
    #[error("yt-dlp is out of date: {0}")]
    Stale(String),
    #[error("cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    pub id: String,
    pub title: String,
    pub duration_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    pub percent: f64,
    pub eta: Option<String>,
}

pub fn binary_url(arch: &str) -> Option<&'static str> {
    match arch {
        "x86_64" => {
            Some("https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux")
        }
        "aarch64" => Some(
            "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64",
        ),
        _ => None,
    }
}

pub fn default_bin_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("opengaussian/bin"))
}

pub fn resolve() -> Option<PathBuf> {
    if let Some(managed) = default_bin_dir().map(|d| d.join("yt-dlp"))
        && is_executable_file(&managed)
    {
        return Some(managed);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("yt-dlp"))
        .find(|candidate| is_executable_file(candidate))
}

fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

pub fn install(dest_dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, YoutubeError> {
    let arch = std::env::consts::ARCH;
    let url = binary_url(arch)
        .ok_or_else(|| YoutubeError::Download(format!("unsupported architecture {arch}")))?;
    std::fs::create_dir_all(dest_dir)?;

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(300))
        .build();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| YoutubeError::Download(e.to_string()))?;
    let mut bytes = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| YoutubeError::Download(e.to_string()))?;
    if cancel.load(Ordering::Relaxed) {
        return Err(YoutubeError::Cancelled);
    }

    let tmp = dest_dir.join("yt-dlp.partial");
    std::fs::write(&tmp, &bytes)?;
    make_executable(&tmp)?;
    let final_path = dest_dir.join("yt-dlp");
    std::fs::rename(&tmp, &final_path)?;
    Ok(final_path)
}

fn make_executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)
}

pub fn update(bin: &Path) -> Result<String, YoutubeError> {
    let output = Command::new(bin).arg("-U").output()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if output.status.success() {
        Ok(text)
    } else {
        Err(classify_failure(&last_line(&String::from_utf8_lossy(
            &output.stderr,
        ))))
    }
}

pub fn probe(bin: &Path, url: &str) -> Result<VideoInfo, YoutubeError> {
    let output = Command::new(bin)
        .args(["--dump-json", "--no-playlist", "--no-warnings", url])
        .output()?;
    if !output.status.success() {
        return Err(classify_failure(&last_line(&String::from_utf8_lossy(
            &output.stderr,
        ))));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_info(stdout.lines().next().unwrap_or_default())
}

pub fn parse_info(json: &str) -> Result<VideoInfo, YoutubeError> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| YoutubeError::Failed(e.to_string()))?;
    let id = value
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| YoutubeError::Failed("yt-dlp returned no video id".into()))?;
    Ok(VideoInfo {
        id: id.to_owned(),
        title: value
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_owned(),
        duration_s: value.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0),
    })
}

pub fn download_args(url: &str, dest_dir: &Path) -> Vec<String> {
    vec![
        "-f".into(),
        "bv*/b".into(),
        "--no-playlist".into(),
        "--no-warnings".into(),
        "--newline".into(),
        "--progress-template".into(),
        "dl:%(progress._percent_str)s:%(progress._eta_str)s".into(),
        "-o".into(),
        dest_dir.join("%(id)s.%(ext)s").to_string_lossy().into_owned(),
        url.to_owned(),
    ]
}

pub fn parse_progress(line: &str) -> Option<Progress> {
    let rest = line.strip_prefix("dl:")?;
    let (percent, eta) = rest.split_once(':')?;
    let percent = percent.trim().trim_end_matches('%').parse::<f64>().ok()?;
    let eta = eta.trim();
    Some(Progress {
        percent,
        eta: (eta != "NA" && !eta.is_empty()).then(|| eta.to_owned()),
    })
}

pub fn classify_failure(stderr_tail: &str) -> YoutubeError {
    let lowered = stderr_tail.to_ascii_lowercase();
    let stale = ["signature", "nsig", "unable to extract", "player response"]
        .iter()
        .any(|needle| lowered.contains(needle));
    if stale {
        YoutubeError::Stale(stderr_tail.trim().to_owned())
    } else {
        YoutubeError::Failed(stderr_tail.trim().to_owned())
    }
}

fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("no output")
        .to_owned()
}

pub fn download(
    bin: &Path,
    url: &str,
    dest_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<PathBuf, YoutubeError> {
    std::fs::create_dir_all(dest_dir)?;
    let before = listing(dest_dir);

    let mut child = Command::new(bin)
        .args(download_args(url, dest_dir))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout = child.stdout.take().expect("piped stdout");
    let reader = BufReader::new(stdout);
    for line in reader.lines() {
        let line = line?;
        if let Some(p) = parse_progress(&line) {
            progress(p);
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            clean_new_files(dest_dir, &before);
            return Err(YoutubeError::Cancelled);
        }
    }

    let mut stderr_text = String::new();
    if let Some(mut stderr) = child.stderr.take() {
        let _ = stderr.read_to_string(&mut stderr_text);
    }
    let status = child.wait()?;
    if !status.success() {
        clean_new_files(dest_dir, &before);
        return Err(classify_failure(&last_line(&stderr_text)));
    }

    listing(dest_dir)
        .into_iter()
        .find(|p| !before.contains(p) && p.extension().is_some_and(|e| e != "part"))
        .ok_or_else(|| YoutubeError::Failed("yt-dlp wrote no output file".into()))
}

fn listing(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

fn clean_new_files(dir: &Path, before: &[PathBuf]) {
    for path in listing(dir) {
        if !before.contains(&path) {
            let _ = std::fs::remove_file(path);
        }
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p og-io --lib youtube::`
Expected: PASS, 7 tests.

- [ ] **Step 5: Commit**

```bash
git add crates/og-io/src/youtube.rs crates/og-io/src/lib.rs crates/og-io/Cargo.toml
git commit -m "feat(io): wrap yt-dlp for probing and downloading source video"
```

---

### Task 4: Project source directory

**Files:**
- Modify: `crates/og-core/src/project.rs:94-130`

**Interfaces:**
- Consumes: nothing.
- Produces: `Project::source_dir(&self) -> PathBuf` returning `<dir>/source`.

- [ ] **Step 1: Write the failing test**

Add to the `tests` module in `crates/og-core/src/project.rs`:

```rust
    #[test]
    fn delete_artifacts_removes_downloaded_source_video() {
        let tmp = tempfile::tempdir().unwrap();
        let p = Project::create(tmp.path(), "x").unwrap();
        std::fs::create_dir_all(p.source_dir()).unwrap();
        std::fs::write(p.source_dir().join("abc.mp4"), b"video").unwrap();

        Project::delete_artifacts(tmp.path()).unwrap();

        assert!(!p.source_dir().exists());
    }
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p og-core project::tests::delete_artifacts_removes_downloaded_source_video`
Expected: FAIL — `no method named source_dir`.

- [ ] **Step 3: Implement**

Add after `checkpoints_dir` in `crates/og-core/src/project.rs`:

```rust
    pub fn source_dir(&self) -> PathBuf {
        self.dir.join("source")
    }
```

and extend the subdir loop in `delete_artifacts`:

```rust
        for subdir in ["images", "sparse", "checkpoints", "source"] {
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p og-core`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/og-core/src/project.rs
git commit -m "feat(core): keep downloaded source video in the project source dir"
```

---

### Task 5: yt-dlp installer dialog

**Files:**
- Create: `apps/opengaussian/src/ytdlp_installer.rs`
- Modify: `apps/opengaussian/src/main.rs` (module list)

**Interfaces:**
- Consumes: `og_io::youtube::{install, update, resolve, default_bin_dir, YoutubeError}` from Task 3.
- Produces: `crate::ytdlp_installer::ensure(win: &crate::window::Window, on_ready: impl Fn(std::path::PathBuf) + 'static)` — calls `on_ready` immediately if yt-dlp resolves, otherwise shows the install dialog and calls `on_ready` once installed.

- [ ] **Step 1: Read the pattern to follow**

Read `apps/opengaussian/src/sfm_installer.rs` in full. This task mirrors its structure — an `adw::Dialog` holding a `gtk::Stack` of pages, work on `crate::runtime().spawn_blocking`, results delivered over a `tokio::sync::mpsc` channel drained in `glib::spawn_future_local`.

- [ ] **Step 2: Implement the installer**

Create `apps/opengaussian/src/ytdlp_installer.rs`:

```rust
use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::youtube;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

enum Msg {
    Installed(Result<PathBuf, youtube::YoutubeError>),
    Updated(Result<String, youtube::YoutubeError>),
}

pub fn ensure<F: Fn(PathBuf) + 'static>(win: &crate::window::Window, on_ready: F) {
    if let Some(bin) = youtube::resolve() {
        on_ready(bin);
        return;
    }
    present(win, Some(Box::new(on_ready)));
}

pub fn present_standalone(win: &crate::window::Window) {
    present(win, None);
}

type ReadyFn = Box<dyn Fn(PathBuf)>;

fn present(win: &crate::window::Window, on_ready: Option<ReadyFn>) {
    let Some(dir) = youtube::default_bin_dir() else {
        win.show_toast("Could not determine the data directory for yt-dlp");
        return;
    };

    let status = adw::StatusPage::builder()
        .icon_name("folder-download-symbolic")
        .title("yt-dlp Required")
        .description(
            "Downloading from YouTube needs yt-dlp. \
             OpenGaussian can install it for this user only.",
        )
        .build();

    let install_btn = gtk::Button::with_label("Install yt-dlp");
    install_btn.add_css_class("suggested-action");
    install_btn.add_css_class("pill");
    install_btn.set_halign(gtk::Align::Center);

    let update_btn = gtk::Button::with_label("Update yt-dlp");
    update_btn.add_css_class("pill");
    update_btn.set_halign(gtk::Align::Center);
    update_btn.set_visible(youtube::resolve().is_some());

    let buttons = gtk::Box::new(gtk::Orientation::Vertical, 8);
    buttons.append(&install_btn);
    buttons.append(&update_btn);
    status.set_child(Some(&buttons));

    let spinner = adw::Spinner::new();
    spinner.set_size_request(48, 48);
    let progress_status = adw::StatusPage::builder()
        .title("Installing yt-dlp…")
        .child(&spinner)
        .build();

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();
    stack.add_named(&status, Some("choose"));
    stack.add_named(&progress_status, Some("progress"));

    let dialog = adw::Dialog::builder()
        .title("yt-dlp")
        .content_width(460)
        .child(&stack)
        .build();

    let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(on_ready);

    install_btn.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[weak]
        stack,
        #[strong]
        dir,
        #[strong]
        cancel,
        #[strong]
        ready,
        move |_| {
            stack.set_visible_child_name("progress");
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
            let flag = cancel.clone();
            let dest = dir.clone();
            crate::runtime().spawn_blocking(move || {
                let _ = tx.send(Msg::Installed(youtube::install(&dest, &flag)));
            });
            let ready = ready.clone();
            glib::spawn_future_local(async move {
                while let Some(msg) = rx.recv().await {
                    let Msg::Installed(result) = msg else { continue };
                    dialog.close();
                    match result {
                        Ok(bin) => {
                            win.show_toast("yt-dlp installed");
                            if let Some(f) = ready.as_ref() {
                                f(bin);
                            }
                        }
                        Err(e) => win.show_toast(&format!("yt-dlp install failed: {e}")),
                    }
                }
            });
        }
    ));

    update_btn.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        stack,
        move |_| {
            let Some(bin) = youtube::resolve() else {
                win.show_toast("yt-dlp is not installed");
                return;
            };
            stack.set_visible_child_name("progress");
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
            crate::runtime().spawn_blocking(move || {
                let _ = tx.send(Msg::Updated(youtube::update(&bin)));
            });
            glib::spawn_future_local(async move {
                while let Some(msg) = rx.recv().await {
                    let Msg::Updated(result) = msg else { continue };
                    stack.set_visible_child_name("choose");
                    match result {
                        Ok(text) => win.show_toast(&summarise_update(&text)),
                        Err(e) => win.show_toast(&format!("yt-dlp update failed: {e}")),
                    }
                }
            });
        }
    ));

    dialog.connect_closed(move |_| cancel.store(true, Ordering::Relaxed));
    dialog.present(Some(win));
}

fn summarise_update(text: &str) -> String {
    text.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("yt-dlp updated")
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::summarise_update;

    #[test]
    fn summarise_update_takes_the_last_useful_line() {
        assert_eq!(
            summarise_update("Current version: 1\nUpdating to 2\n\n"),
            "Updating to 2"
        );
        assert_eq!(summarise_update("   "), "yt-dlp updated");
    }
}
```

Add `mod ytdlp_installer;` to the module list in `apps/opengaussian/src/main.rs`.

- [ ] **Step 3: Verify it builds and the unit test passes**

Run: `cargo test -p opengaussian ytdlp_installer::`
Expected: PASS, 1 test.
Run: `cargo clippy -p opengaussian --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 4: Commit**

```bash
git add apps/opengaussian/src/ytdlp_installer.rs apps/opengaussian/src/main.rs
git commit -m "feat(app): add a managed installer for yt-dlp"
```

---

### Task 6: Video source dialog

**Files:**
- Create: `apps/opengaussian/src/video_source.rs`
- Modify: `apps/opengaussian/src/main.rs` (module list)

**Interfaces:**
- Consumes: `crate::ytdlp_installer::ensure` (Task 5), `og_io::youtube::{probe, download, Progress, VideoInfo}` (Task 3), `Project::source_dir` (Task 4).
- Produces: `crate::video_source::present(win: &crate::window::Window, on_video: impl Fn(std::path::PathBuf) + Clone + 'static)` — shows the source dialog and calls `on_video` with a local path once a file is chosen or a YouTube download completes.

- [ ] **Step 1: Write the failing test for the URL check**

Create `apps/opengaussian/src/video_source.rs` with only:

```rust
#[cfg(test)]
mod tests {
    use super::looks_like_url;

    #[test]
    fn looks_like_url_accepts_youtube_forms() {
        assert!(looks_like_url("https://www.youtube.com/watch?v=abc"));
        assert!(looks_like_url("https://youtu.be/abc"));
        assert!(looks_like_url("http://youtube.com/shorts/abc"));
    }

    #[test]
    fn looks_like_url_rejects_junk() {
        assert!(!looks_like_url(""));
        assert!(!looks_like_url("   "));
        assert!(!looks_like_url("just some words"));
        assert!(!looks_like_url("/home/me/clip.mp4"));
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p opengaussian video_source::`
Expected: FAIL — `unresolved import super::looks_like_url`.

- [ ] **Step 3: Implement the dialog**

Prepend to `apps/opengaussian/src/video_source.rs`:

```rust
use gtk::{gio, glib};
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::youtube;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm"];

enum Msg {
    Probed(Result<youtube::VideoInfo, youtube::YoutubeError>),
    Progress(youtube::Progress),
    Done(Result<PathBuf, youtube::YoutubeError>),
}

fn looks_like_url(text: &str) -> bool {
    let text = text.trim();
    (text.starts_with("http://") || text.starts_with("https://")) && text.len() > 10
}

pub fn present<F>(win: &crate::window::Window, on_video: F)
where
    F: Fn(PathBuf) + Clone + 'static,
{
    let local = adw::ActionRow::builder()
        .title("Local video file…")
        .subtitle("MP4, MOV, MKV, AVI, or WebM on this computer")
        .activatable(true)
        .build();
    local.add_prefix(&gtk::Image::from_icon_name("video-x-generic-symbolic"));
    local.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));

    let youtube_row = adw::ActionRow::builder()
        .title("YouTube link…")
        .subtitle("Downloads the highest-quality video stream")
        .activatable(true)
        .build();
    youtube_row.add_prefix(&gtk::Image::from_icon_name("web-browser-symbolic"));
    youtube_row.add_suffix(&gtk::Image::from_icon_name("go-next-symbolic"));

    let list = gtk::ListBox::new();
    list.add_css_class("boxed-list");
    list.set_selection_mode(gtk::SelectionMode::None);
    list.append(&local);
    list.append(&youtube_row);

    let choose = gtk::Box::new(gtk::Orientation::Vertical, 12);
    choose.set_margin_top(12);
    choose.set_margin_bottom(12);
    choose.set_margin_start(12);
    choose.set_margin_end(12);
    choose.append(&list);

    let entry = adw::EntryRow::builder().title("YouTube URL").build();
    let fetch = gtk::Button::with_label("Fetch");
    fetch.add_css_class("suggested-action");
    fetch.add_css_class("pill");
    fetch.set_halign(gtk::Align::End);
    let url_list = gtk::ListBox::new();
    url_list.add_css_class("boxed-list");
    url_list.set_selection_mode(gtk::SelectionMode::None);
    url_list.append(&entry);
    let url_page = gtk::Box::new(gtk::Orientation::Vertical, 12);
    url_page.set_margin_top(12);
    url_page.set_margin_bottom(12);
    url_page.set_margin_start(12);
    url_page.set_margin_end(12);
    url_page.append(&url_list);
    url_page.append(&fetch);

    let bar = gtk::ProgressBar::new();
    bar.set_show_text(true);
    let detail = gtk::Label::new(Some("Starting…"));
    detail.add_css_class("dim-label");
    let cancel_btn = gtk::Button::with_label("Cancel");
    cancel_btn.add_css_class("pill");
    cancel_btn.set_halign(gtk::Align::Center);
    let progress_page = gtk::Box::new(gtk::Orientation::Vertical, 12);
    progress_page.set_margin_top(24);
    progress_page.set_margin_bottom(24);
    progress_page.set_margin_start(24);
    progress_page.set_margin_end(24);
    progress_page.append(&bar);
    progress_page.append(&detail);
    progress_page.append(&cancel_btn);

    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::Crossfade)
        .build();
    stack.add_named(&choose, Some("choose"));
    stack.add_named(&url_page, Some("url"));
    stack.add_named(&progress_page, Some("progress"));

    let dialog = adw::Dialog::builder()
        .title("Add Video")
        .content_width(480)
        .child(&stack)
        .build();

    local.connect_activated(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[strong]
        on_video,
        move |_| {
            dialog.close();
            pick_local_file(&win, on_video.clone());
        }
    ));

    youtube_row.connect_activated(clone!(
        #[weak]
        stack,
        move |_| stack.set_visible_child_name("url")
    ));

    let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    cancel_btn.connect_clicked(clone!(
        #[strong]
        cancel,
        move |btn| {
            cancel.store(true, Ordering::Relaxed);
            btn.set_sensitive(false);
        }
    ));

    fetch.connect_clicked(clone!(
        #[weak]
        win,
        #[weak]
        dialog,
        #[weak]
        stack,
        #[weak]
        entry,
        #[weak]
        bar,
        #[weak]
        detail,
        #[strong]
        cancel,
        #[strong]
        on_video,
        move |_| {
            let url = entry.text().trim().to_owned();
            if !looks_like_url(&url) {
                win.show_toast("Enter a full https:// video URL");
                return;
            }
            cancel.store(false, Ordering::Relaxed);
            let ui = DownloadUi {
                win: win.clone(),
                dialog: dialog.clone(),
                stack: stack.clone(),
                bar: bar.clone(),
                detail: detail.clone(),
            };
            crate::ytdlp_installer::ensure(&win, {
                let ui = ui.clone();
                let cancel = cancel.clone();
                let on_video = on_video.clone();
                move |bin| start_download(&ui, bin, url.clone(), cancel.clone(), on_video.clone())
            });
        }
    ));

    dialog.present(Some(win));
}

#[derive(Clone)]
struct DownloadUi {
    win: crate::window::Window,
    dialog: adw::Dialog,
    stack: gtk::Stack,
    bar: gtk::ProgressBar,
    detail: gtk::Label,
}

fn start_download<F>(
    ui: &DownloadUi,
    bin: PathBuf,
    url: String,
    cancel: Arc<AtomicBool>,
    on_video: F,
) where
    F: Fn(PathBuf) + Clone + 'static,
{
    let Some(project) = ui.win.project() else {
        ui.win.show_toast("Open a project first");
        return;
    };
    let dest = project.borrow().source_dir();

    ui.stack.set_visible_child_name("progress");
    ui.bar.set_fraction(0.0);
    ui.bar.set_text(Some("Fetching video details…"));
    ui.detail.set_text(&url);

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
    let flag = cancel.clone();
    crate::runtime().spawn_blocking(move || {
        let info = youtube::probe(&bin, &url);
        let _ = tx.send(Msg::Probed(info));
        if flag.load(Ordering::Relaxed) {
            let _ = tx.send(Msg::Done(Err(youtube::YoutubeError::Cancelled)));
            return;
        }
        let progress_tx = tx.clone();
        let mut progress = move |p: youtube::Progress| {
            let _ = progress_tx.send(Msg::Progress(p));
        };
        let result = youtube::download(&bin, &url, &dest, &flag, &mut progress);
        let _ = tx.send(Msg::Done(result));
    });

    let ui = ui.clone();
    glib::spawn_future_local(async move {
        while let Some(msg) = rx.recv().await {
            match msg {
                Msg::Probed(Ok(info)) => {
                    ui.detail.set_text(&info.title);
                    ui.bar.set_text(Some("Downloading…"));
                }
                Msg::Probed(Err(e)) => ui.detail.set_text(&format!("{e}")),
                Msg::Progress(p) => {
                    ui.bar.set_fraction((p.percent / 100.0).clamp(0.0, 1.0));
                    ui.bar.set_text(Some(&match p.eta {
                        Some(eta) => format!("Downloading — {:.0}% ({eta} left)", p.percent),
                        None => format!("Downloading — {:.0}%", p.percent),
                    }));
                }
                Msg::Done(result) => {
                    ui.dialog.close();
                    match result {
                        Ok(path) => on_video(path),
                        Err(youtube::YoutubeError::Cancelled) => {
                            ui.win.show_toast("Download cancelled")
                        }
                        Err(e @ youtube::YoutubeError::Stale(_)) => ui.win.show_toast(&format!(
                            "{e} — use Update yt-dlp and try again"
                        )),
                        Err(e) => ui.win.show_toast(&format!("Download failed: {e}")),
                    }
                    break;
                }
            }
        }
    });
}

fn pick_local_file<F>(win: &crate::window::Window, on_video: F)
where
    F: Fn(PathBuf) + 'static,
{
    let filter = gtk::FileFilter::new();
    filter.set_name(Some("Videos"));
    for ext in VIDEO_EXTENSIONS {
        filter.add_suffix(ext);
    }
    let filters = gio::ListStore::new::<gtk::FileFilter>();
    filters.append(&filter);
    let dialog = gtk::FileDialog::builder()
        .title("Add Video")
        .filters(&filters)
        .default_filter(&filter)
        .build();

    let win = win.clone();
    glib::spawn_future_local(async move {
        let Ok(file) = dialog.open_future(Some(&win)).await else {
            return;
        };
        if let Some(path) = file.path() {
            on_video(path);
        }
    });
}
```

Add `mod video_source;` to `apps/opengaussian/src/main.rs`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p opengaussian video_source::`
Expected: PASS, 2 tests.
Run: `cargo clippy -p opengaussian --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/video_source.rs apps/opengaussian/src/main.rs
git commit -m "feat(app): add a video source dialog with YouTube download"
```

---

### Task 7: Picker window

**Files:**
- Create: `apps/opengaussian/src/video_picker.rs`
- Modify: `apps/opengaussian/Cargo.toml`, `apps/opengaussian/src/main.rs`

**Interfaces:**
- Consumes: `og_io::video::{Section, SectionList, Edge, ExtractOptions}` (Task 1).
- Produces: `crate::video_picker::present(win: &crate::window::Window, video: std::path::PathBuf, on_extract: impl Fn(std::path::PathBuf, og_io::video::ExtractOptions) + 'static)`, plus free functions `format_timecode(seconds: f64) -> String`, `time_at_x(x: f64, width: f64, duration_s: f64) -> f64`, `x_at_time(t: f64, width: f64, duration_s: f64) -> f64`.

- [ ] **Step 1: Add the dependencies and register the sink**

In the root `Cargo.toml` `[workspace.dependencies]`, add:

```toml
gst-plugin-gtk4 = "0.15"
```

In `apps/opengaussian/Cargo.toml` `[dependencies]`, add:

```toml
gstreamer.workspace = true
gst-plugin-gtk4.workspace = true
```

In `apps/opengaussian/src/main.rs`, register the plugin once at startup, before the GTK application runs — put it next to the existing setup calls in `main`:

```rust
    gstreamer::init().expect("gstreamer init");
    gstgtk4::plugin_register_static().expect("gtk4paintablesink registration");
```

Run: `cargo build -p opengaussian`
Expected: success. If `gstgtk4` is not found, the crate's lib name differs from the package name — check with `cargo tree -p opengaussian -i gst-plugin-gtk4` and use the lib name it reports.

- [ ] **Step 2: Write the failing tests**

Create `apps/opengaussian/src/video_picker.rs` with only:

```rust
#[cfg(test)]
mod tests {
    use super::{format_timecode, time_at_x, x_at_time};

    #[test]
    fn timecode_formats_minutes_and_tenths() {
        assert_eq!(format_timecode(0.0), "0:00.0");
        assert_eq!(format_timecode(9.45), "0:09.4");
        assert_eq!(format_timecode(75.0), "1:15.0");
        assert_eq!(format_timecode(-3.0), "0:00.0");
    }

    #[test]
    fn time_and_x_are_inverses() {
        let width = 400.0;
        let duration = 20.0;
        for t in [0.0, 3.25, 19.9, 20.0] {
            let x = x_at_time(t, width, duration);
            assert!((time_at_x(x, width, duration) - t).abs() < 1e-6, "t={t}");
        }
    }

    #[test]
    fn time_at_x_clamps_to_the_clip() {
        assert_eq!(time_at_x(-50.0, 400.0, 20.0), 0.0);
        assert_eq!(time_at_x(9999.0, 400.0, 20.0), 20.0);
    }

    #[test]
    fn a_zero_duration_clip_does_not_divide_by_zero() {
        assert_eq!(time_at_x(100.0, 400.0, 0.0), 0.0);
        assert_eq!(x_at_time(5.0, 400.0, 0.0), 0.0);
    }
}
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `cargo test -p opengaussian video_picker::`
Expected: FAIL — unresolved imports.

- [ ] **Step 4: Implement the window**

Prepend to `apps/opengaussian/src/video_picker.rs`. Read `apps/opengaussian/src/timeline.rs` first — the drawing and `GestureDrag` handling here follow it deliberately, including claiming the gesture sequence so the press never reaches a window drag handle.

```rust
use gtk::{glib, graphene};
use gtk4 as gtk;
use gstreamer as gst;
use gstreamer::prelude::*;
use libadwaita as adw;

use adw::prelude::*;
use glib::clone;
use og_io::video::{Edge, ExtractOptions, Section, SectionList};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

const TRACK_HEIGHT: i32 = 64;
const EDGE_GRAB_PX: f64 = 8.0;

pub fn format_timecode(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    let minutes = (seconds / 60.0).floor();
    let rest = seconds - minutes * 60.0;
    format!("{minutes:.0}:{:04.1}", rest)
}

pub fn time_at_x(x: f64, width: f64, duration_s: f64) -> f64 {
    if width <= 0.0 || duration_s <= 0.0 {
        return 0.0;
    }
    (x / width * duration_s).clamp(0.0, duration_s)
}

pub fn x_at_time(t: f64, width: f64, duration_s: f64) -> f64 {
    if duration_s <= 0.0 {
        return 0.0;
    }
    (t / duration_s).clamp(0.0, 1.0) * width
}

struct State {
    sections: RefCell<SectionList>,
    duration_s: Cell<f64>,
    playhead_s: Cell<f64>,
    drag: Cell<Option<(usize, Edge)>>,
    pending_in: Cell<Option<f64>>,
}

pub fn present<F>(win: &crate::window::Window, video: PathBuf, on_extract: F)
where
    F: Fn(PathBuf, ExtractOptions) + 'static,
{
    let state = Rc::new(State {
        sections: RefCell::new(SectionList::new()),
        duration_s: Cell::new(0.0),
        playhead_s: Cell::new(0.0),
        drag: Cell::new(None),
        pending_in: Cell::new(None),
    });

    let sink = gst::ElementFactory::make("gtk4paintablesink")
        .build()
        .expect("gtk4paintablesink is registered in main");
    let paintable: gtk::gdk::Paintable = sink.property("paintable");
    let picture = gtk::Picture::for_paintable(&paintable);
    picture.set_content_fit(gtk::ContentFit::Contain);
    picture.set_vexpand(true);
    picture.set_size_request(-1, 320);

    let playbin = gst::ElementFactory::make("playbin")
        .build()
        .expect("playbin is part of gst-plugins-base");
    let uri = glib::filename_to_uri(&video, None).expect("video path is absolute");
    playbin.set_property("uri", &uri);
    playbin.set_property("video-sink", &sink);
    playbin.set_property(
        "audio-sink",
        &gst::ElementFactory::make("fakesink")
            .build()
            .expect("fakesink is part of gstreamer core"),
    );
    let _ = playbin.set_state(gst::State::Paused);

    let track = gtk::DrawingArea::new();
    track.set_content_height(TRACK_HEIGHT);
    track.set_hexpand(true);

    let time_label = gtk::Label::new(Some("0:00.0 / 0:00.0"));
    time_label.add_css_class("dim-label");

    let play_btn = gtk::Button::from_icon_name("media-playback-start-symbolic");
    play_btn.add_css_class("circular");
    let set_in = gtk::Button::with_label("Set In");
    let set_out = gtk::Button::with_label("Set Out");
    let add_section = gtk::Button::with_label("Add Section");

    let transport = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    transport.append(&play_btn);
    transport.append(&time_label);
    let spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    spacer.set_hexpand(true);
    transport.append(&spacer);
    transport.append(&set_in);
    transport.append(&set_out);
    transport.append(&add_section);

    let rows = gtk::ListBox::new();
    rows.add_css_class("boxed-list");
    rows.set_selection_mode(gtk::SelectionMode::None);

    let every_nth = adw::SpinRow::with_range(1.0, 120.0, 1.0);
    every_nth.set_title("Keep 1 frame every N");
    every_nth.set_value(10.0);
    let sharpest = adw::SwitchRow::new();
    sharpest.set_title("Prefer sharpest frame");
    sharpest.set_active(true);
    let settings = gtk::ListBox::new();
    settings.add_css_class("boxed-list");
    settings.set_selection_mode(gtk::SelectionMode::None);
    settings.append(&every_nth);
    settings.append(&sharpest);

    let body = gtk::Box::new(gtk::Orientation::Vertical, 12);
    body.set_margin_top(12);
    body.set_margin_bottom(12);
    body.set_margin_start(12);
    body.set_margin_end(12);
    body.append(&picture);
    body.append(&transport);
    body.append(&track);
    body.append(&rows);
    body.append(&settings);

    let scrolled = gtk::ScrolledWindow::builder()
        .child(&body)
        .hscrollbar_policy(gtk::PolicyType::Never)
        .vexpand(true)
        .build();

    let cancel_btn = gtk::Button::with_label("Cancel");
    let extract_btn = gtk::Button::with_label("Extract Frames");
    extract_btn.add_css_class("suggested-action");
    extract_btn.set_sensitive(false);

    let header = adw::HeaderBar::new();
    header.pack_start(&cancel_btn);
    header.pack_end(&extract_btn);
    header.set_title_widget(Some(&adw::WindowTitle::new(
        "Select Sections",
        &video
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
    )));

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&scrolled));

    let window = adw::Window::builder()
        .title("Select Sections")
        .default_width(860)
        .default_height(720)
        .transient_for(win)
        .modal(true)
        .content(&toolbar)
        .build();

    let refresh = {
        let state = state.clone();
        let track = track.clone();
        let rows = rows.clone();
        let extract_btn = extract_btn.clone();
        let time_label = time_label.clone();
        Rc::new(move || {
            track.queue_draw();
            extract_btn.set_sensitive(!state.sections.borrow().is_empty());
            time_label.set_text(&format!(
                "{} / {}",
                format_timecode(state.playhead_s.get()),
                format_timecode(state.duration_s.get())
            ));
            rebuild_rows(&rows, &state);
        })
    };

    rebuild_rows_connect(&rows, &state, &refresh);

    track.set_draw_func({
        let state = state.clone();
        move |_, cr, width, height| draw_track(cr, width, height, &state)
    });

    let drag = gtk::GestureDrag::new();
    drag.connect_drag_begin({
        let state = state.clone();
        let track = track.clone();
        let playbin = playbin.clone();
        let refresh = refresh.clone();
        move |gesture, x, _| {
            gesture.set_state(gtk::EventSequenceState::Claimed);
            let width = f64::from(track.width());
            let duration = state.duration_s.get();
            let t = time_at_x(x, width, duration);
            let tolerance = time_at_x(EDGE_GRAB_PX, width, duration);
            match state.sections.borrow().edge_at(t, tolerance) {
                Some(hit) => state.drag.set(Some(hit)),
                None => {
                    state.drag.set(None);
                    state.playhead_s.set(t);
                    seek(&playbin, t);
                }
            }
            refresh();
        }
    });
    drag.connect_drag_update({
        let state = state.clone();
        let track = track.clone();
        let playbin = playbin.clone();
        let refresh = refresh.clone();
        move |gesture, ox, _| {
            let Some((start_x, _)) = gesture.start_point() else {
                return;
            };
            let width = f64::from(track.width());
            let duration = state.duration_s.get();
            let t = time_at_x(start_x + ox, width, duration);
            match state.drag.get() {
                Some((index, edge)) => {
                    let moved = state.sections.borrow_mut().set_edge(index, edge, t);
                    state.drag.set(Some((moved, edge)));
                }
                None => {
                    state.playhead_s.set(t);
                    seek(&playbin, t);
                }
            }
            refresh();
        }
    });
    drag.connect_drag_end({
        let state = state.clone();
        move |_, _, _| state.drag.set(None)
    });
    track.add_controller(drag);

    play_btn.connect_clicked({
        let playbin = playbin.clone();
        move |btn| {
            let playing = playbin.current_state() == gst::State::Playing;
            let _ = playbin.set_state(if playing {
                gst::State::Paused
            } else {
                gst::State::Playing
            });
            btn.set_icon_name(if playing {
                "media-playback-start-symbolic"
            } else {
                "media-playback-pause-symbolic"
            });
        }
    });

    set_in.connect_clicked({
        let state = state.clone();
        let refresh = refresh.clone();
        move |_| {
            state.pending_in.set(Some(state.playhead_s.get()));
            refresh();
        }
    });
    set_out.connect_clicked({
        let state = state.clone();
        let refresh = refresh.clone();
        move |_| {
            if let Some(start) = state.pending_in.take() {
                state
                    .sections
                    .borrow_mut()
                    .insert(Section::new(start, state.playhead_s.get()));
            }
            refresh();
        }
    });
    add_section.connect_clicked({
        let state = state.clone();
        let refresh = refresh.clone();
        move |_| {
            let start = state.playhead_s.get();
            let end = (start + 2.0).min(state.duration_s.get());
            state.sections.borrow_mut().insert(Section::new(start, end));
            refresh();
        }
    });

    let tick = {
        let state = state.clone();
        let playbin = playbin.clone();
        let refresh = refresh.clone();
        glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
            if state.duration_s.get() <= 0.0
                && let Some(d) = playbin.query_duration::<gst::ClockTime>()
            {
                let seconds = d.nseconds() as f64 / 1e9;
                state.duration_s.set(seconds);
                state
                    .sections
                    .borrow_mut()
                    .insert(Section::new(0.0, seconds));
            }
            if state.drag.get().is_none()
                && playbin.current_state() == gst::State::Playing
                && let Some(p) = playbin.query_position::<gst::ClockTime>()
            {
                state.playhead_s.set(p.nseconds() as f64 / 1e9);
            }
            refresh();
            glib::ControlFlow::Continue
        })
    };

    cancel_btn.connect_clicked(clone!(
        #[weak]
        window,
        move |_| window.close()
    ));

    extract_btn.connect_clicked({
        let state = state.clone();
        let every_nth = every_nth.clone();
        let sharpest = sharpest.clone();
        let window = window.clone();
        let video = video.clone();
        move |_| {
            let n = every_nth.value() as u32;
            let opts = ExtractOptions {
                every_nth: n,
                sharpness_window: if sharpest.is_active() { n } else { 0 },
                sections: state.sections.borrow().clone(),
            };
            window.close();
            on_extract(video.clone(), opts);
        }
    });

    window.connect_close_request(move |_| {
        let _ = playbin.set_state(gst::State::Null);
        tick.remove();
        glib::Propagation::Proceed
    });

    window.present();
}

fn seek(playbin: &gst::Element, seconds: f64) {
    let position = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1e9) as u64);
    let _ = playbin.seek_simple(
        gst::SeekFlags::FLUSH | gst::SeekFlags::KEY_UNIT,
        position,
    );
}

fn draw_track(cr: &gtk::cairo::Context, width: i32, height: i32, state: &State) {
    let width = f64::from(width);
    let height = f64::from(height);
    let duration = state.duration_s.get();

    cr.set_source_rgba(1.0, 1.0, 1.0, 0.06);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    for section in state.sections.borrow().as_slice() {
        let x0 = x_at_time(section.start_s, width, duration);
        let x1 = x_at_time(section.end_s, width, duration);
        cr.set_source_rgba(0.35, 0.70, 1.00, 0.35);
        cr.rectangle(x0, 0.0, (x1 - x0).max(1.0), height);
        let _ = cr.fill();
        cr.set_source_rgba(0.35, 0.70, 1.00, 0.95);
        cr.set_line_width(2.0);
        for x in [x0, x1] {
            cr.move_to(x, 0.0);
            cr.line_to(x, height);
        }
        let _ = cr.stroke();
    }

    if let Some(start) = state.pending_in.get() {
        cr.set_source_rgba(1.00, 0.76, 0.20, 0.9);
        cr.set_line_width(2.0);
        let x = x_at_time(start, width, duration);
        cr.move_to(x, 0.0);
        cr.line_to(x, height);
        let _ = cr.stroke();
    }

    cr.set_source_rgba(1.0, 1.0, 1.0, 0.9);
    cr.set_line_width(2.0);
    let x = x_at_time(state.playhead_s.get(), width, duration);
    cr.move_to(x, 0.0);
    cr.line_to(x, height);
    let _ = cr.stroke();
}

fn rebuild_rows(rows: &gtk::ListBox, state: &Rc<State>) {
    let _ = (rows, state);
}

fn rebuild_rows_connect(rows: &gtk::ListBox, state: &Rc<State>, refresh: &Rc<dyn Fn()>) {
    let _ = (rows, state, refresh);
}
```

Then replace the two placeholder functions with the real list rebuild, which must run on every refresh and rebuild from `state.sections`:

```rust
fn rebuild_rows(rows: &gtk::ListBox, state: &Rc<State>, refresh: &Rc<dyn Fn()>) {
    while let Some(child) = rows.first_child() {
        rows.remove(&child);
    }
    for (index, section) in state.sections.borrow().as_slice().iter().enumerate() {
        let row = adw::ActionRow::builder()
            .title(format!(
                "{} – {}",
                format_timecode(section.start_s),
                format_timecode(section.end_s)
            ))
            .subtitle(format!("{:.1} s", section.duration_s()))
            .build();
        let delete = gtk::Button::from_icon_name("user-trash-symbolic");
        delete.add_css_class("flat");
        delete.set_valign(gtk::Align::Center);
        delete.connect_clicked({
            let state = state.clone();
            let refresh = refresh.clone();
            move |_| {
                state.sections.borrow_mut().remove(index);
                refresh();
            }
        });
        row.add_suffix(&delete);
        rows.append(&row);
    }
}
```

Update the `refresh` closure to call `rebuild_rows(&rows, &state, &refresh_inner)`. Because `refresh` needs itself, build it with `Rc::new_cyclic` or hold the row rebuild in a separate `Rc<dyn Fn()>` created after `refresh`; the simplest working shape is to make `refresh` an `Rc<RefCell<Option<Rc<dyn Fn()>>>>` filled in after construction. Delete `rebuild_rows_connect` and the `graphene` import if unused.

Add `mod video_picker;` to `apps/opengaussian/src/main.rs`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cargo test -p opengaussian video_picker::`
Expected: PASS, 4 tests.
Run: `cargo clippy -p opengaussian --all-targets -- -D warnings`
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add apps/opengaussian/src/video_picker.rs apps/opengaussian/src/main.rs apps/opengaussian/Cargo.toml Cargo.toml Cargo.lock
git commit -m "feat(app): add a video section picker with live playback"
```

---

### Task 8: Wire the flow into the import panel

**Files:**
- Modify: `apps/opengaussian/src/stages/import.rs:279-340` (`add_video_flow`, `video_options_flow`, `handle_paths`)

**Interfaces:**
- Consumes: `crate::video_source::present` (Task 6), `crate::video_picker::present` (Task 7).
- Produces: no new public API; `ImportPanel::begin_video_import(video, opts)` is now reached through the picker.

- [ ] **Step 1: Replace the old options dialog**

In `apps/opengaussian/src/stages/import.rs`, delete `video_options_flow` and rewrite `add_video_flow`:

```rust
    fn add_video_flow(&self) {
        let Some(win) = self.window() else { return };
        let panel = self.clone();
        crate::video_source::present(&win, move |path| panel.open_video_picker(path));
    }

    fn open_video_picker(&self, video: PathBuf) {
        let Some(win) = self.window() else { return };
        let panel = self.clone();
        crate::video_picker::present(&win, video, move |video, opts| {
            panel.begin_video_import(video, opts)
        });
    }
```

In `handle_paths`, replace the `self.video_options_flow(paths[0].clone())` call with `self.open_video_picker(paths[0].clone())`.

Update the `VIDEO_EXTENSIONS` constant at the top of the file to reuse the one that now lives in `video_source`:

```rust
use crate::video_source::VIDEO_EXTENSIONS;
```

and delete the local `const VIDEO_EXTENSIONS`. Remove the now-unused `use og_io::video::ExtractOptions;` if the compiler flags it.

- [ ] **Step 2: Verify it builds clean**

Run: `cargo clippy -p opengaussian --all-targets -- -D warnings`
Expected: clean, with no dead-code warning for `video_options_flow`.
Run: `cargo test --workspace`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add apps/opengaussian/src/stages/import.rs
git commit -m "feat(app): route video import through the source dialog and picker"
```

---

### Task 9: Autorun hook, manual verification, docs

**Files:**
- Modify: `apps/opengaussian/src/window.rs` (near the existing `autorun_video` at line 287)
- Modify: `apps/opengaussian/src/video_picker.rs` (debug entry point)
- Modify: `README.md`, `docs/DEVELOPMENT.md`

**Interfaces:**
- Consumes: everything above.
- Produces: `#[cfg(debug_assertions)] crate::video_picker::debug_present(win: &crate::window::Window, video: PathBuf)` — opens the picker, waits 3 s for preroll, replaces the sections with two fixed ones, and presses Extract.

- [ ] **Step 1: Add the debug entry point**

Append to `apps/opengaussian/src/video_picker.rs`:

```rust
#[cfg(debug_assertions)]
pub fn debug_present(win: &crate::window::Window, video: PathBuf) {
    let panel_win = win.clone();
    present(win, video, move |video, opts| {
        tracing::info!(
            "autorun: extracting {} sections from {}",
            opts.sections.len(),
            video.display()
        );
        panel_win.debug_extract_video(video, opts);
    });
}
```

Add to `State` handling: expose a debug hook that fills two sections and fires Extract. Inside `present`, after `window.present()`, add:

```rust
    #[cfg(debug_assertions)]
    if std::env::var_os("OPENGAUSSIAN_AUTORUN_VIDEO_PICKER").is_some() {
        let state = state.clone();
        let extract_btn = extract_btn.clone();
        let refresh = refresh.clone();
        glib::timeout_add_seconds_local_once(3, move || {
            let duration = state.duration_s.get();
            let mut sections = SectionList::new();
            sections.insert(Section::new(duration * 0.1, duration * 0.3));
            sections.insert(Section::new(duration * 0.6, duration * 0.8));
            *state.sections.borrow_mut() = sections;
            refresh();
            extract_btn.emit_clicked();
        });
    }
```

- [ ] **Step 2: Add the window hook**

In `apps/opengaussian/src/window.rs`, add a debug method on `Window` alongside the existing autorun helpers:

```rust
    #[cfg(debug_assertions)]
    pub fn debug_extract_video(&self, video: std::path::PathBuf, opts: og_io::video::ExtractOptions) {
        if let Some(panel) = self.imp().import_panel.borrow().as_ref() {
            panel.debug_begin_video_import(video, opts);
        }
    }
```

and in `apps/opengaussian/src/stages/import.rs`:

```rust
    #[cfg(debug_assertions)]
    pub fn debug_begin_video_import(&self, video: PathBuf, opts: ExtractOptions) {
        self.begin_video_import(video, opts);
    }
```

Then hook the env var where `OPENGAUSSIAN_AUTORUN_POSES` is handled in `window.rs`:

```rust
            #[cfg(debug_assertions)]
            if let Ok(spec) = std::env::var("OPENGAUSSIAN_AUTORUN_VIDEO_PICKER") {
                let (dir, video) = spec.split_once('|').unwrap_or((spec.as_str(), ""));
                let dir = dir.to_owned();
                let video = std::path::PathBuf::from(video);
                glib::timeout_add_seconds_local_once(
                    2,
                    clone!(
                        #[weak]
                        obj,
                        move || {
                            match og_core::project::Project::open(std::path::Path::new(&dir)) {
                                Ok(project) => obj.set_project(project),
                                Err(e) => {
                                    tracing::error!("autorun: could not open {dir}: {e}");
                                    return;
                                }
                            }
                            crate::video_picker::debug_present(&obj, video.clone());
                        }
                    ),
                );
            }
```

If `import_panel` is not already a slot on `Window`, use the same accessor pattern as `poses_panel` and `train_panel` in `window.rs`.

- [ ] **Step 3: Run the GUI smoke test**

Build a fixture clip and run the app against a scratch project:

```bash
cargo build -p opengaussian
mkdir -p /tmp/og-picker/proj
gst-launch-1.0 -e videotestsrc num-buffers=300 ! video/x-raw,width=320,height=240,framerate=30/1 \
  ! x264enc ! mp4mux ! filesink location=/tmp/og-picker/clip.mp4
OPENGAUSSIAN_AUTORUN_VIDEO_PICKER="/tmp/og-picker/proj|/tmp/og-picker/clip.mp4" \
  timeout 60 ./target/debug/opengaussian 2>&1 | tee /tmp/og-picker/log.txt
```

Expected in the log: `autorun: extracting 2 sections`, then the existing import completion path, and **zero** lines containing `CRITICAL` or `WARNING **`. Check the frames landed:

```bash
ls /tmp/og-picker/proj/images | wc -l
grep -c 'CRITICAL\|WARNING \*\*' /tmp/og-picker/log.txt
```

Expected: a non-zero frame count and `0` criticals. The project must be created first — if `Project::open` fails, create it through the app's welcome screen once and rerun.

- [ ] **Step 4: Manual YouTube check**

This is the only step that touches the network and it cannot be automated. Run the app normally, choose **Add Video… → YouTube link…**, paste a short video URL you have the rights to use, and confirm: the installer appears if yt-dlp is absent, the progress bar advances, the file lands in `<project>/source/`, and the picker opens on it.

- [ ] **Step 5: Update the docs**

In `README.md`, extend the import description: video can come from a local file or a YouTube URL, sections of the clip can be selected, and YouTube support needs yt-dlp, which the app can install for the current user.

In `docs/DEVELOPMENT.md`, document `OPENGAUSSIAN_AUTORUN_VIDEO_PICKER="<project-dir>|<video-path>"`, the `crates/og-io/tests/video_sections.rs` tier and its ffmpeg-free GStreamer fixture, and the fact that no test touches the network.

- [ ] **Step 6: Full verification and commit**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
git add -A
git commit -m "feat(app): smoke-test the picker and document video sources"
```

Expected: fmt clean, clippy silent, all workspace tests passing.

---

## Self-Review

**Spec coverage:**
- Source dialog with two rows — Task 6.
- Drop skips the dialog — Task 8.
- yt-dlp resolve order, install, update, probe, `-f bv*/b`, progress, cancel — Tasks 3, 5, 6.
- Destination `<project>/source/<id>.<ext>` and `delete_artifacts` — Tasks 3, 4.
- Picker window: playback, transport, timeline, editing, merge, default whole-clip section, settings, actions — Task 7.
- Section model and section-aware extraction with per-section window reset and continuous numbering — Tasks 1, 2.
- Seek-failure fallback to linear decoding — Task 2 (`pump_linear`).
- Error classification including the stale-yt-dlp hint — Tasks 3, 6.
- Unit tests, the colour-coded integration fixture, no network in tests, the autorun hook — Tasks 1, 2, 3, 5, 6, 7, 9.

**Placeholders:** none; every code step carries its full implementation. The one judgement call left to the implementer is the `refresh`/`rebuild_rows` self-reference in Task 7 Step 4, where the plan names three concrete working shapes.

**Type consistency:** `ExtractOptions { every_nth, sharpness_window, sections }` is used identically in Tasks 1, 2, 7, 8, 9. `SectionList::insert/remove/set_edge/as_slice/index_at/edge_at/len/is_empty/total_duration_s` and `Edge::{Start, End}` match between Tasks 1, 2, and 7. `youtube::{resolve, install, update, probe, download, Progress, VideoInfo, YoutubeError}` match between Tasks 3, 5, and 6.
