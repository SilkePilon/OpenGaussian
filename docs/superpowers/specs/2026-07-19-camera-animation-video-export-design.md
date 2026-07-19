# Camera Animation, Video Export and Color Grading

Date: 2026-07-19
Status: approved

## Goal

Let a user fly the 3D view to a pose, drop keyframes on a timeline, scrub and play
the resulting camera move, grade the image, and render the animation to a video
file — without leaving OpenGaussian.

Reference points: Jawset Postshot's Timeline panel (add/remove key, prev/next key,
play/stop, keys hold camera position + orientation + focal length, "rove keys to
minimise velocity changes") and its per-camera render settings (exposure in EV,
tone mapping, image resolution, output path, bitrate). PlayCanvas SuperSplat uses
the same shape: draggable diamond keys, FPS, timeline length, smoothness.

## Decisions

- Timeline lives as a collapsible **bottom bar in the existing 3D viewer window**;
  grading in a header popover next to Auto-Clean. No new window, no wizard stage.
- Keys store the **`CameraRig`** (orbit rig), interpolated with a Catmull-Rom
  spline; no free/roll camera in this iteration.
- Encoding shells out to **ffmpeg**. Formats: MP4/H.264, MP4/H.265, WebM/VP9,
  and a PNG sequence that needs no ffmpeg at all.
- Grading: exposure, white balance, lift/gamma/gain (shadows/mids/highlights),
  contrast, saturation, ACES tone-map toggle, background colour.

## Module layout

```
crates/og-viewer/src/anim.rs        Keyframe, CameraTrack, CameraState (serde)
crates/og-viewer/src/grade.rs       Grade + GradeUniform + reference apply()
crates/og-viewer/src/splat_blit.wgsl  grading in fs_main (live view AND render)
crates/og-io/src/export/video.rs    VideoFormat, FrameSink, ffmpeg probe
apps/opengaussian/src/timeline.rs   transport + key track widget
apps/opengaussian/src/grading.rs    grading popover
apps/opengaussian/src/render_job.rs render dialog, frame loop, progress, cancel
```

`viewer_window.rs` (491 lines, would roughly double) is split: its header
construction moves into `viewer_window/header.rs`, leaving `present()` and the
`CleanupBar` in the parent module.

## Camera track

```rust
pub struct Keyframe { pub time_s: f32, pub rig: CameraRig }

pub struct CameraTrack {
    keys: Vec<Keyframe>,          // kept sorted by time
    pub duration_s: f32,
    pub fps: u32,
    pub smoothness: f32,          // 0 = linear, 1 = full Catmull-Rom
}

impl CameraTrack {
    pub fn sample(&self, t: f32) -> Option<CameraRig>;
    pub fn set_key(&mut self, time_s: f32, rig: CameraRig); // replaces within half a frame
    pub fn remove_key_at(&mut self, time_s: f32) -> bool;
    pub fn move_key(&mut self, index: usize, time_s: f32) -> usize;
    pub fn frame_count(&self) -> u32;                       // round(duration * fps)
}
```

Sampling rules:

- 0 keys → `None`; 1 key → that rig at every `t`; `t` outside the key range clamps
  to the first/last key.
- `target`, `distance`, `pitch`, `fov_y` interpolate directly. `yaw` is unwrapped
  to the shortest path per segment before interpolation, so 350° → 10° travels
  20° forward, not 340° backward. `up` takes the nearer key's value (it is a scene
  convention, not an animatable value).
- `distance` interpolates in log space so a 1 m → 100 m move reads as a constant
  zoom rate rather than a slow start and a rush at the end.
- Catmull-Rom with the endpoints duplicated, blended toward linear by
  `smoothness`: `mix(linear, spline, smoothness)`. `distance` is clamped to
  `MIN_DISTANCE` after sampling so spline overshoot can never invert the camera.
- Ease in/out (smoothstep on the global normalised time) over the first and last
  0.5 s so a playback never starts or stops with a jerk.

## Grading

`Grade` is the serde/UI struct, `GradeUniform` the `bytemuck::Pod` uniform. Both
the WGSL and a Rust reference `grade::apply(&Grade, [f32; 4]) -> [f32; 4]`
implement the same ordered pipeline; a `#[ignore]`d GPU test renders a flat field
through the shader and asserts it matches the reference within 1/255, so the two
copies cannot drift silently.

```
1 exposure      rgb *= exp2(ev)                    ev = 0
2 white balance rgb *= wb_gain(temperature, tint)  both 0
3 lift          rgb += lift * (1 - rgb)            lift  = 0,0,0
4 gamma         rgb  = pow(rgb, 1 / gamma)         gamma = 1,1,1
5 gain          rgb *= gain                        gain  = 1,1,1
6 contrast      rgb  = (rgb - 0.18) * c + 0.18     c = 1
7 saturation    rgb  = mix(luma709(rgb), rgb, s)   s = 1
8 tone map      ACES filmic, then clamp            off
9 background    composite over background colour   transparent
```

Every step is a no-op at its default, so `Grade::default()` renders exactly what
the viewport renders today.

The composite path switches from `TextureMode::Packed` to `TextureMode::Float`:
grading 8-bit clamped values gives no exposure headroom. The float buffer stays
on the GPU; only the final RGBA8 target is read back, so the readback cost is
unchanged.

## Rendering frames

`SceneInput` gains a `grade: Grade` field. `RenderRequest` in `viewport.rs` gains
an optional oneshot reply channel: a request carrying one both updates the
viewport texture (free live preview of the render) and returns the frame to the
caller. `Viewport::render_frame(rig, w, h) -> Result<RgbaFrame, String>` wraps it.

Video frames render splats only — no point cloud or camera frusta overlay,
regardless of the viewport toggles.

## Encoding

```rust
pub enum VideoFormat { H264, H265, Vp9, PngSequence }
pub enum Quality { Low, Medium, High }             // maps to per-codec CRF
pub struct EncodeSettings { format, width, height, fps, quality, output }

pub fn ffmpeg_status() -> FfmpegStatus;            // cached; probes `ffmpeg -encoders`
pub fn available_formats() -> Vec<VideoFormat>;    // PngSequence always present

pub struct FrameSink;                              // start / push(&[u8]) / finish / abort
```

Frames are piped into ffmpeg's stdin as raw RGBA; no temp frame dump:

```
ffmpeg -y -f rawvideo -pixel_format rgba -video_size WxH -framerate FPS -i -
       -an -c:v libx264   -crf Q -pix_fmt yuv420p -movflags +faststart out.mp4
                libx265   -crf Q -pix_fmt yuv420p -tag:v hvc1          out.mp4
                libvpx-vp9 -crf Q -b:v 0                               out.webm
```

`ffmpeg -encoders` is probed once and cached (the pattern `colmap_capability`
already uses), so a missing ffmpeg or a build without libx265 greys out exactly
the affected formats instead of failing at frame 300. Errors carry ffmpeg's last
stderr line. `PngSequence` writes numbered PNGs with the `image` crate, keeps
alpha, and needs no external binary — there is always a working output.

The sink runs in `spawn_blocking` fed by a bounded (2-frame) tokio channel, so a
slow encoder back-pressures the render loop instead of growing an unbounded queue
of 4K frames. Cancel drops the sender, kills the child and deletes the partial
file.

## UI

Bottom bar (`gtk::Revealer`, toggled from a header button, hidden by default):

```
▶ ⏹ |◀ ▶|  [+][-]   ◇──◇────◇──          0:02.5 / 0:06
fps [30] length [6.0 s] smoothness [▓▓░]              [Render…]
```

- The key track is a `DrawingArea`: baseline, one-second ticks, diamonds per key,
  playhead. Click scrubs, dragging a diamond moves that key, clicking a diamond
  selects it and snaps the viewport camera to that key's rig.
- `+` keys the live camera at the playhead (replacing any key within half a
  frame); `-` removes the key at the playhead.
- Playback runs off a `glib::timeout` at the track's fps and drives the viewport
  camera. Any orbit/pan/zoom/fly input stops playback — the user takes the camera
  back by touching it.
- `Render…` opens an `adw::Dialog`: resolution (720p/1080p/1440p/2160p/custom),
  fps, format, quality, output path; then a progress page with "frame N of M",
  a percentage bar, elapsed/ETA and Cancel; then success (with "Show in Files")
  or failure showing ffmpeg's message. Render is insensitive with fewer than two
  keys.

## Persistence

`CameraState { track, grade }` serialises to `<project>/camera.json`, loaded when
a project opens and saved when keys or grading change. og-core gains only
`Project::camera_file()`; the schema lives in og-viewer next to the types, so
there is no duplicated struct to keep in sync. A missing or unparsable file is
not an error — the project simply opens with no animation.

## Testing

- `anim.rs`: sampling with 0/1/2/n keys, clamping outside the range, yaw taking
  the short way around, log-space distance, smoothness 0 matching a plain lerp,
  ease-in/out monotonicity, key insert/replace/remove/move ordering, round-trip
  of `CameraState` through JSON.
- `grade.rs`: each control is a no-op at its default, exposure doubles at +1 EV,
  saturation 0 gives luma, uniform packing; `#[ignore]`d GPU test cross-checks
  the shader against the Rust reference.
- `video.rs`: argument construction per format/quality, output extension, probe
  parsing of `ffmpeg -encoders` output, PNG sequence naming and alpha, and a
  `#[ignore]`d end-to-end encode of 10 synthetic frames that checks ffprobe
  reports the expected duration and dimensions.
- App-side widgets keep logic in testable free functions (`format_timecode`,
  `frame_of_time`, resolution parsing) as `stages/mod.rs` already does.
