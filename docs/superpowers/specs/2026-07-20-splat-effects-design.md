# Splat Effects on the Animation Timeline

Date: 2026-07-20
Status: approved

## Goal

Let a user drop cinematic effects on the 3D viewer's timeline at chosen points —
dissolves, distortions, light leaks, glitches — see them live in the viewport
while scrubbing or playing, and have them baked into the exported video.

Reference points: the Irrealix *Gaussian Splatting for DaVinci Resolve / After
Effects* plugin, whose effect vocabulary (animated splat-size ramps with
spherical and box maps, opacity ramps, noise distortion, animated crop reveals)
is what people actually use to cut splat footage today; PlayCanvas SuperSplat's
Opacity Ramp and Splat Scale animation; and the PlayCanvas engine's
`gsplatModifyVS` hooks (`modifySplatCenter`, `modifySplatRotationScale`,
`modifySplatColor`), which show the three levers a splat effect can pull. On top
of those sit the ordinary editor staples — fade, flash, vignette, light leak,
grain, RGB split — that make a clip read as a cut rather than a viewer capture.

This builds directly on `2026-07-19-camera-animation-video-export-design.md`:
the timeline, the camera track, grading and the render job already exist.

## Decisions

- Effects are **clips on lanes** under the camera key track, the way a video
  editor lays them out: a bar with a start and an end that you drag and resize.
  Parameters are fixed per clip; the animation comes from the clip's normalised
  progress plus its ease.
- Parameters are edited in an **inspector popover** opened by clicking a clip.
- Splat-space effects are applied as **burn tensor ops on a cloned `Splats`**
  each frame. The pinned `brush_render` kernel is not forked.
- Image-space effects ride in the existing `splat_blit.wgsl` pass beside the
  grading uniform.
- Every effect is a no-op at one end of its clip — progress 0 for the ones that
  take the scene away, progress 1 for the ones that build it up (Scale Build,
  Fade out) — and the whole effect pass is skipped when no clip is active, so an
  untouched project renders exactly what it renders today.

## Module layout

```
crates/og-viewer/src/effects/mod.rs     Effect, EffectClip, EffectTrack, Ease, Active
crates/og-viewer/src/effects/splat.rs   apply_splat_effects() — burn tensor ops
crates/og-viewer/src/effects/image.rs   ImageFx + ImageFxUniform + reference apply()
crates/og-viewer/src/splat_blit.wgsl    image effects in fs_main, after grading
apps/opengaussian/src/timeline.rs       transport, camera key track (existing)
apps/opengaussian/src/timeline/fx.rs    effect lanes: draw, hit-test, drag, snap
apps/opengaussian/src/timeline/library.rs  "Add Effect" popover, grouped by family
apps/opengaussian/src/effect_inspector.rs  per-effect parameter popover
```

`timeline.rs` is 736 lines today and would roughly double; the effect lanes and
the library popover move into a `timeline/` directory beside it, leaving the
transport, the camera key track and the playback timer in the parent module.

## Data model

```rust
pub enum Ease { Linear, In, Out, InOut }

pub struct EffectClip {
    pub id: u32,
    pub lane: u8,          // 0..LANES, lower lane applies first
    pub start_s: f32,
    pub end_s: f32,
    pub ease: Ease,
    pub effect: Effect,    // enum, each variant carries its own params
}

pub struct EffectTrack { clips: Vec<EffectClip> }   // sorted by (lane, start)

pub struct Active { pub effect: Effect, pub progress: f32 }

impl EffectTrack {
    pub fn active_at(&self, time_s: f32) -> Vec<Active>;
    pub fn add(&mut self, clip: EffectClip) -> u32;   // returns id
    pub fn remove(&mut self, id: u32) -> bool;
    pub fn get_mut(&mut self, id: u32) -> Option<&mut EffectClip>;
    pub fn move_clip(&mut self, id: u32, start_s: f32, lane: u8);
    pub fn resize_clip(&mut self, id: u32, start_s: f32, end_s: f32);
}
```

`progress = ease((time - start) / (end - start))`, clamped to 0..1; a clip of
zero or negative length is inactive rather than an error. `active_at` returns
clips in lane order so stacking is deterministic. Three lanes is the cap — more
would not fit the bottom bar, and nothing in the catalogue needs a fourth.

Clip bounds are always kept inside `0..duration_s`, and a resize never lets the
two edges cross: dragging an edge past its partner pins it at a one-frame
minimum, following the edge-drag anchoring already used in `og-io/sharpness.rs`.

## Effect catalogue

Reveal (splat-space):

- **Dissolve** — shape (sphere / box / plane), origin (scene centre / camera /
  custom point), direction (in / out), softness, noise. Drives opacity by a
  signed distance to the shape, so the scene wipes on or off along it.
- **Scale Build** — splats grow from dust to full size, with a per-splat random
  delay so the build reads as a swarm rather than a uniform zoom. Params:
  spread, delay.
- **Crop Sweep** — a cut plane travelling along an axis: everything past it is
  gone, with a feathered edge. `width` is how far the cut over-travels at each
  end, so the sweep starts and finishes off the scene. Params: axis, width,
  feather.

Distort (splat-space):

- **Noise Displace** — value-noise offset per splat. Params: amplitude,
  frequency, speed.
- **Wave** — sine displacement along an axis. Params: axis, amplitude,
  wavelength, speed.
- **Explode** — splats pushed outward from the origin, shrinking as they go.
  Params: distance, falloff.
- **Point Cloud** — scales collapse toward a minimum and opacity is raised, so
  the splat reads as a point cloud and back. Params: size, opacity boost.

Image-space:

- **Fade / Flash** — to or from a colour. Params: colour, direction.
- **Vignette** — params: amount, radius, softness.
- **Light Leak** — an angled soft gradient that drifts over the clip. Params:
  colour, angle, softness, drift.
- **Grain** — params: amount, size.
- **RGB Split** — params: offset (px), angle.
- **Block Glitch** — blocky tear with a time-seeded pattern. Params: block size,
  jitter, chance.

## Applying splat-space effects

```rust
pub fn apply_splat_effects(splats: &Splats, active: &[Active]) -> Splats;
```

Each effect is elementwise tensor work over the N splats — a mask from the splat
centres multiplying `raw_opacity`, an offset added to `means`, a delta added to
`log_scales`. Effects compose by folding in lane order. When `active` is empty
the caller passes the original `Splats` straight through, so the cost is zero on
a project with no effects and on every frame outside a clip.

Splats are never removed, only made transparent: keeping N constant keeps the
tensors' shapes stable and avoids a resort per frame.

Noise is a hash of the splat index, not a texture fetch, so it is stable frame
to frame (a splat keeps its personality through the whole dissolve) and needs no
extra GPU resource.

## Applying image-space effects

`ImageFx` is one flat struct of accumulated strengths — vignette, flash colour
and amount, leak colour/angle/softness, grain, split offset, glitch — summed
from the active clips and clamped. The shader therefore has no dynamic loop: it
applies every effect unconditionally, each of them a no-op at zero.

Order in `fs_main`, after the existing grading chain and after the background is
composited — a fade has to take the backdrop with it, not just the splats:

```
1 rgb split      sample offset per channel     offset = 0
2 block glitch   quantised UV jitter           chance = 0
3 light leak     screen-space gradient add     amount = 0
4 vignette       radial multiply               amount = 0
5 grain          hashed noise add              amount = 0
6 flash          mix toward colour             amount = 0
```

Steps 1 and 2 perturb the sample coordinate and so run before the read; the rest
are applied to the sampled colour. A Rust reference `image::apply(&ImageFx,
uv, rgba) -> [f32; 4]` mirrors the shader for steps 3-6, cross-checked by an
`#[ignore]`d GPU test, exactly as `grade.rs` does today.

## Wiring

- `SceneInput` gains `effects: &[Active]`. `render_scene` applies the splat-space
  ones before `render_splats` and packs the image-space ones into the blit's
  uniform buffer.
- `RenderRequest` in `viewport.rs` gains the active effect list; `Viewport` gains
  `set_effects(Vec<Active>)`, called by the timeline whenever the playhead moves.
  Live preview and the exported frames therefore run identical code.
- `render_job.rs` samples `EffectTrack::active_at` per frame alongside
  `CameraTrack::sample`.
- Effects apply while scrubbing and while parked, not only during playback —
  a user tuning a dissolve needs to see it standing still.

## Persistence

`CameraState` gains `effects: EffectTrack`, serialised into the existing
`<project>/camera.json`. The field is `#[serde(default)]`, so a camera.json
written before this feature loads unchanged. Clip ids are allocated from a
counter that is also persisted, so ids stay stable across a reload.

## UI

```
▶ ⏹ |◀ ▶|  [+][-]   ◇──◇────◇──          0:02.5 / 0:06
FX  [ Dissolve ]      [ Glitch ]              [+ Effect]
    [ Light leak ]
fps [30] length [6.0 s] smoothness [▓▓░]      [Render…]
```

- Each lane is a `DrawingArea` stacked in a `gtk::Box` under the key track,
  sharing `time_at_x` / `x_at_time` with it so the columns line up. Empty
  trailing lanes are hidden.
- A clip is a rounded bar tinted by family (reveal, distort, image, glitch),
  labelled with the effect name, with grab zones on both edges.
- `+ Effect` opens a popover listing the catalogue grouped by family. Choosing
  one drops a 1.5 s clip at the playhead on the first lane with room, selects it
  and opens its inspector.
- Dragging the body moves a clip, including between lanes; dragging an edge
  resizes. Both snap within 6 px to camera keys, to other clip edges, to the
  playhead and to 0 / duration.
- Clicking a clip opens the inspector popover: the effect's name, its parameter
  widgets, an ease dropdown, and Remove.
- `Delete` removes the selected clip. Removal is immediate; this iteration adds
  no undo stack for the timeline, matching how camera keys already behave.

## Testing

- `effects/mod.rs`: `active_at` at, before, after and between clips; ease curves
  monotone and hitting 0 and 1 at the ends; lane ordering; zero-length and
  reversed clips inactive; add/remove/move/resize keeping the sort and the
  bounds; `CameraState` round-trip, and a camera.json without an `effects` field
  loading as an empty track.
- `effects/splat.rs`: each effect a no-op at progress 0; dissolve at progress 1
  fully transparent inside its shape and untouched outside; explode moving a
  splat outward; point cloud shrinking scales; splat count constant through
  every effect; noise stable for a fixed index. Run against a small synthetic
  `Splats` on the CPU burn backend.
- `effects/image.rs`: each field a no-op at its default; flash at 1 giving the
  flash colour; uniform packing; `#[ignore]`d GPU test cross-checking the shader
  against the Rust reference.
- Timeline: hit-testing a clip and its edges, snapping, lane assignment for a
  new clip, and clip-bounds clamping as free functions, tested the way
  `format_timecode` and `time_at_x` already are.
