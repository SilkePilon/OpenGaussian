# Video Source Picker and Section Extraction

Date: 2026-07-19
Status: approved

## Goal

Importing a video today means picking a local file and extracting frames from all of
it. Two gaps: there is no way to import from a YouTube URL, and there is no way to
use only parts of a video. This design adds a source dialog (local file or YouTube)
and a picker window where the user marks any number of sections to extract.

## User Flow

1. **Add Video…** opens a source dialog with two rows: *Local video file…* and
   *YouTube link…*.
2. *Local video file…* opens the existing `gtk::FileDialog`.
   *YouTube link…* shows a URL entry and a Fetch button.
3. Dropping a video file onto the import panel skips step 1 and 2 — the source is
   already known.
4. The YouTube path downloads the video (see below), then opens the picker window.
   The local path opens it immediately.
5. The picker window plays the video, the user marks sections, then presses
   **Extract Frames**. Extraction reuses the existing import job.

## YouTube Download

`yt-dlp` is the only tool that reliably tracks YouTube's format and cipher changes,
so it is a runtime dependency, obtained the way COLMAP already is.

- **Resolution order:** the managed binary at
  `$XDG_DATA_HOME/opengaussian/bin/yt-dlp`, then `yt-dlp` on `PATH`.
- **Install:** if neither exists, a gate page modeled on `sfm_installer.rs` offers a
  one-click download of the standalone binary for the host architecture, chmod 755.
- **Update:** the same page offers `yt-dlp -U`, because a stale yt-dlp is the most
  common cause of download failure.
- **Probe:** `yt-dlp --dump-json --no-playlist <url>` yields title, duration, and id
  before committing to a download.
- **Format:** `-f bv*/b` — the highest-quality video-only stream, falling back to the
  best combined stream. Audio is irrelevant to frame extraction, and skipping it
  avoids a merge/remux pass.
- **Destination:** `<project>/source/<video-id>.<ext>`, kept after extraction so
  reopening the picker for different sections needs no re-download.
  `Project::delete_artifacts` removes `source/`.
- **Progress:** `--newline --progress-template` output is parsed for percent and ETA.
- **Cancel:** an `Arc<AtomicBool>` flag, as in the SfM installer; the child is killed
  and the partial file deleted.

## Picker Window

A top-level `adw::Window`, transient for the main window.

- **Preview:** live playback through `gtk4paintablesink` from the `gst-plugin-gtk4`
  crate, registered in-process so no runtime plugin file is required. Version 0.15
  depends on gstreamer 0.25 and gtk4 0.11, both already pinned by this workspace.
  The audio pad is never linked.
- **Transport:** play/pause, current time, duration.
- **Timeline:** a `DrawingArea` built like `timeline.rs`. Sections are filled bands,
  the playhead is a vertical line. A single `gtk::GestureDrag` claims its sequence
  and either scrubs (empty track) or drags a section edge (grabbed edge).
- **Editing:** *Set In*, *Set Out*, and *Add Section* act at the playhead; dragging a
  band's edge trims it; each row in the section `ListBox` has a delete button.
  Overlapping sections merge, so the list is always sorted and disjoint.
- **Default:** one section spanning the whole video, so "use all of it" is one click.
- **Settings:** the existing every-Nth `SpinRow` and *Prefer sharpest* `SwitchRow`,
  shown once and applied to every section.
- **Actions:** Cancel, and a suggested **Extract Frames** that is insensitive when no
  sections exist.

Section state is not persisted; it lives for the lifetime of the window.

## Code Layout

### og-io

`video.rs` gains the section model, shared by the UI and the extractor so both agree
on semantics:

```rust
pub struct Section { pub start_s: f64, pub end_s: f64 }
pub struct SectionList(Vec<Section>);
pub struct ExtractOptions {
    pub every_nth: u32,
    pub sharpness_window: u32,
    pub sections: SectionList,
}
```

An empty `SectionList` means the whole video, so existing callers and tests are
unaffected. `SectionList` keeps its contents sorted and disjoint, merging on insert.

`extract_frames` iterates the sections: seek `FLUSH | ACCURATE` to `start_s`, pump
until the buffer PTS passes `end_s`, then seek to the next. The output frame counter
runs continuously across sections, so the result is one `frame_00001.jpg…` sequence
in time order. The every-Nth window and the sharpest-frame buffer reset at each
section boundary, so no window straddles a cut. If a seek fails — some VP9/webm
files — extraction falls back to linear decoding with frames outside the sections
dropped: slower, identical output.

`youtube.rs` is new and free of GTK:

- `resolve() -> Option<PathBuf>`
- `install(dest, progress, cancel) -> Result<(), YoutubeError>`
- `probe(url) -> Result<VideoInfo, YoutubeError>` with `{ id, title, duration_s }`
- `download(url, dest_dir, progress, cancel) -> Result<PathBuf, YoutubeError>`

### apps/opengaussian

`import.rs` is already ~700 lines, so the new UI lands in three focused modules:

- `video_source.rs` — the source dialog, URL entry, yt-dlp gate, download progress.
- `ytdlp_installer.rs` — install and update pages, mirroring `sfm_installer.rs`.
- `video_picker.rs` — the picker window: playbin, paintable, timeline, sections.

The picker returns `(PathBuf, ExtractOptions)` through a callback. `import.rs` passes
that to the existing `begin_video_import`, leaving the import job, the
replace-existing-images confirmation, and the progress plumbing untouched.
`ImportState::source` records `"video"` or `"youtube"`.

## Errors

- yt-dlp exits non-zero for private, geo-blocked, age-gated, or removed videos. The
  last non-empty stderr line becomes the message, as with the ffmpeg sink.
- A stale yt-dlp typically fails with a signature-extraction error; that case gets a
  targeted hint pointing at the Update button.
- Cancel kills the child process and removes the partial download.
- Decode and seek failures keep using `ImportError::Decode`.

## Testing

Unit, all network-free:

- `SectionList` merge, insert, clamp, and hit-test.
- Timecode formatting.
- yt-dlp argument construction and install URL per architecture.
- Progress-line and `--dump-json` parsing against captured sample output.

Integration (og-io, `#[ignore]`, needs ffmpeg): generate a fixture video whose colour
changes every second, extract two disjoint sections, and assert both the frame count
and the pixel colour of each output frame — proving the seek landed in the right part
rather than merely producing the right number of files.

No automated test touches the network; a live YouTube download stays a manual check.

A debug-only `OPENGAUSSIAN_AUTORUN_VIDEO_PICKER` hook opens the picker on a generated
file and runs a two-section extraction, matching the existing autorun hooks used to
smoke-test the GTK layer.
