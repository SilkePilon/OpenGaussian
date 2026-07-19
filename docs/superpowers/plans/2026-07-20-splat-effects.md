# Splat Effects on the Animation Timeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a user drop cinematic effect clips on the viewer timeline, tune them in a popover, see them live while scrubbing, and have them baked into the exported video.

**Architecture:** An `EffectTrack` of clips lives beside the existing `CameraTrack` in `camera.json`. Sampling it at a time yields `Active { effect, progress, time_s }`. Splat-space effects are elementwise burn tensor ops on a cloned `Splats` before `render_splats`; image-space effects accumulate into one flat `ImageFxUniform` consumed by the existing `splat_blit.wgsl` pass, right after grading. The timeline widget grows three effect lanes under the camera key track.

**Tech Stack:** Rust 2024, GTK4 + libadwaita (gtk4 0.11 / libadwaita 0.9), burn + `brush_render` (pinned rev `3b80985709e2ec04fd6c8622a40e36473647a8e0`), wgpu, serde.

## Global Constraints

- Do **not** change the `brush-*` pins in `Cargo.toml` (`rev = "3b80985709e2ec04fd6c8622a40e36473647a8e0"`) and do not `cargo update` the burn tree — burn is patched to the `SilkePilon/burn` fork.
- Every effect is a no-op at one end of its clip (`progress = 0` for the ones that take the scene away, `progress = 1` for Scale Build and a Fade out); a project with no clips must render byte-identical to today.
- Splat count is constant through every effect — splats are made transparent, never removed.
- Rust edition 2024; format with `cargo fmt`; no new workspace dependencies.
- Effects apply while scrubbing and while parked, not only during playback.
- New UI strings use sentence case and plain language, matching existing tooltips ("Key the current camera here").
- Run `cargo clippy --workspace --all-targets` clean before each commit; `cargo test -p og-viewer` and `cargo test -p opengaussian` must pass.

## File structure

| File | Responsibility |
|---|---|
| `crates/og-viewer/src/effects/mod.rs` (create) | `Effect`, `EffectClip`, `EffectTrack`, `Ease`, `Active`, shared enums |
| `crates/og-viewer/src/effects/splat.rs` (create) | `apply_splat_effects` — burn tensor ops + scalar reference maths |
| `crates/og-viewer/src/effects/image.rs` (create) | `ImageFx`, `ImageFxUniform`, reference `apply` |
| `crates/og-viewer/src/splat_blit.wgsl` (modify) | image effects in `fs_main`, after grading |
| `crates/og-viewer/src/renderer.rs` (modify) | `SceneInput.effects`, apply splat effects, pack the fx uniform |
| `crates/og-viewer/src/anim.rs` (modify) | `CameraState.effects` |
| `crates/og-viewer/src/lib.rs` (modify) | re-exports |
| `apps/opengaussian/src/viewport.rs` (modify) | `RenderRequest.effects`, `set_effects`, `set_scene_bounds`, `render_frame` |
| `apps/opengaussian/src/timeline.rs` (modify) | owns the effect track, lanes, selection |
| `apps/opengaussian/src/timeline/fx.rs` (create) | lane geometry: hit-test, snap, bounds, drawing helpers |
| `apps/opengaussian/src/timeline/library.rs` (create) | "Add Effect" popover, catalogue metadata |
| `apps/opengaussian/src/effect_inspector.rs` (create) | per-effect parameter popover |
| `apps/opengaussian/src/render_job.rs` (modify) | sample effects per frame |
| `apps/opengaussian/src/viewer_window.rs` (modify) | wiring, persistence, scene bounds |

---

### Task 1: Effect data model

**Files:**
- Create: `crates/og-viewer/src/effects/mod.rs`
- Modify: `crates/og-viewer/src/lib.rs`
- Test: in-file `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: nothing.
- Produces: `Effect`, `EffectClip`, `EffectTrack`, `Ease`, `Active`, `Shape`, `Origin`, `Direction`, `Axis`, `Family`, `LANES`, `EffectTrack::{active_at, add, remove, get, get_mut, clips, move_clip, resize_clip, clamp_to_duration}`, `Effect::{name, family, is_splat_space}`.

- [ ] **Step 1: Write the failing test**

Create `crates/og-viewer/src/effects/mod.rs` containing only the test module below plus `use super::*;`, then add the implementation in step 3.

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn clip(id: u32, lane: u8, start: f32, end: f32) -> EffectClip {
        EffectClip {
            id,
            lane,
            start_s: start,
            end_s: end,
            ease: Ease::Linear,
            effect: Effect::Vignette {
                amount: 1.0,
                radius: 0.5,
                softness: 0.5,
            },
        }
    }

    #[test]
    fn a_clip_is_inactive_outside_its_window() {
        let mut track = EffectTrack::default();
        track.add(clip(1, 0, 2.0, 4.0));
        assert!(track.active_at(1.9).is_empty());
        assert!(track.active_at(4.1).is_empty());
        assert_eq!(track.active_at(3.0).len(), 1);
    }

    #[test]
    fn progress_runs_from_zero_to_one_across_the_clip() {
        let mut track = EffectTrack::default();
        track.add(clip(1, 0, 2.0, 4.0));
        assert!((track.active_at(2.0)[0].progress - 0.0).abs() < 1e-6);
        assert!((track.active_at(3.0)[0].progress - 0.5).abs() < 1e-6);
        assert!((track.active_at(4.0)[0].progress - 1.0).abs() < 1e-6);
    }

    #[test]
    fn an_active_effect_carries_the_absolute_time() {
        let mut track = EffectTrack::default();
        track.add(clip(1, 0, 2.0, 4.0));
        assert!((track.active_at(3.25)[0].time_s - 3.25).abs() < 1e-6);
    }

    #[test]
    fn empty_and_reversed_clips_never_fire() {
        let mut track = EffectTrack::default();
        track.add(clip(1, 0, 2.0, 2.0));
        track.add(clip(2, 1, 4.0, 3.0));
        for t in [0.0, 2.0, 3.0, 3.5, 4.0] {
            assert!(track.active_at(t).is_empty(), "fired at {t}");
        }
    }

    #[test]
    fn effects_come_back_in_lane_order() {
        let mut track = EffectTrack::default();
        track.add(clip(1, 2, 0.0, 5.0));
        track.add(clip(2, 0, 0.0, 5.0));
        track.add(clip(3, 1, 0.0, 5.0));
        let lanes: Vec<u8> = track
            .active_at(1.0)
            .iter()
            .map(|a| a.lane)
            .collect();
        assert_eq!(lanes, vec![0, 1, 2]);
    }

    #[test]
    fn ease_curves_hit_the_ends_and_never_go_backwards() {
        for ease in [Ease::Linear, Ease::In, Ease::Out, Ease::InOut] {
            assert!((ease.apply(0.0) - 0.0).abs() < 1e-6, "{ease:?}");
            assert!((ease.apply(1.0) - 1.0).abs() < 1e-6, "{ease:?}");
            let mut last = -1.0;
            for i in 0..=20 {
                let v = ease.apply(i as f32 / 20.0);
                assert!(v >= last - 1e-6, "{ease:?} dipped at {i}");
                last = v;
            }
        }
    }

    #[test]
    fn ids_are_unique_and_removal_works() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0, 0.0, 1.0));
        let b = track.add(clip(0, 0, 2.0, 3.0));
        assert_ne!(a, b);
        assert!(track.remove(a));
        assert!(!track.remove(a));
        assert_eq!(track.clips().len(), 1);
        assert_eq!(track.clips()[0].id, b);
    }

    #[test]
    fn moving_a_clip_keeps_its_length_and_the_sort() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0, 0.0, 1.0));
        track.add(clip(0, 0, 2.0, 3.0));
        track.move_clip(a, 4.0, 1, 10.0);
        let moved = track.get(a).unwrap();
        assert!((moved.start_s - 4.0).abs() < 1e-6);
        assert!((moved.end_s - 5.0).abs() < 1e-6);
        assert_eq!(moved.lane, 1);
        assert!(track.clips().windows(2).all(|w| (w[0].lane, w[0].start_s)
            <= (w[1].lane, w[1].start_s)));
    }

    #[test]
    fn a_clip_cannot_leave_the_timeline_or_invert() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0, 0.0, 2.0));
        track.move_clip(a, 9.5, 0, 10.0);
        assert!((track.get(a).unwrap().end_s - 10.0).abs() < 1e-6);
        track.move_clip(a, -3.0, 0, 10.0);
        assert!((track.get(a).unwrap().start_s - 0.0).abs() < 1e-6);
        track.resize_clip(a, 5.0, 4.0, 10.0);
        let c = track.get(a).unwrap();
        assert!(c.end_s > c.start_s, "{c:?}");
    }

    #[test]
    fn shortening_the_timeline_pulls_clips_in() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0, 4.0, 8.0));
        track.clamp_to_duration(6.0);
        let c = track.get(a).unwrap();
        assert!(c.end_s <= 6.0 && c.start_s >= 0.0 && c.end_s > c.start_s, "{c:?}");
    }

    #[test]
    fn every_effect_knows_where_it_runs() {
        assert!(Effect::default_for("Dissolve").unwrap().is_splat_space());
        assert!(!Effect::default_for("Vignette").unwrap().is_splat_space());
        assert_eq!(Effect::default_for("Nope"), None);
    }

    #[test]
    fn a_track_round_trips_through_json() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 0, 1.0, 2.0));
        track.add(EffectClip {
            effect: Effect::default_for("Dissolve").unwrap(),
            ease: Ease::InOut,
            ..clip(0, 1, 3.0, 4.0)
        });
        let json = serde_json::to_string(&track).unwrap();
        let back: EffectTrack = serde_json::from_str(&json).unwrap();
        assert_eq!(back, track);
        let next = { let mut t = back.clone(); t.add(clip(0, 0, 0.0, 1.0)) };
        assert!(next > track.clips().iter().map(|c| c.id).max().unwrap());
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p og-viewer effects::`
Expected: FAIL — `cannot find type EffectTrack in this scope`.

- [ ] **Step 3: Write the implementation**

Prepend to `crates/og-viewer/src/effects/mod.rs`:

```rust
use serde::{Deserialize, Serialize};

pub mod image;
pub mod splat;

/// How many effect lanes the timeline offers. Three is what fits the bottom bar.
pub const LANES: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ease {
    Linear,
    In,
    Out,
    InOut,
}

impl Ease {
    pub fn apply(self, p: f32) -> f32 {
        let p = p.clamp(0.0, 1.0);
        match self {
            Self::Linear => p,
            Self::In => p * p,
            Self::Out => 1.0 - (1.0 - p) * (1.0 - p),
            Self::InOut => p * p * (3.0 - 2.0 * p),
        }
    }

    pub const ALL: [Self; 4] = [Self::Linear, Self::In, Self::Out, Self::InOut];

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::In => "Ease in",
            Self::Out => "Ease out",
            Self::InOut => "Ease in and out",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shape {
    Sphere,
    Box,
    Plane,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Origin {
    Center,
    Camera,
    Custom([f32; 3]),
}

/// Whether the effect builds the scene up or takes it away.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    In,
    Out,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Reveal,
    Distort,
    Image,
    Glitch,
}

impl Family {
    pub const ALL: [Self; 4] = [Self::Reveal, Self::Distort, Self::Image, Self::Glitch];

    pub fn label(self) -> &'static str {
        match self {
            Self::Reveal => "Reveal",
            Self::Distort => "Distort",
            Self::Image => "Image",
            Self::Glitch => "Glitch",
        }
    }

    /// CSS class suffix used to tint clips on the timeline.
    pub fn css(self) -> &'static str {
        match self {
            Self::Reveal => "reveal",
            Self::Distort => "distort",
            Self::Image => "image",
            Self::Glitch => "glitch",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Effect {
    Dissolve {
        shape: Shape,
        origin: Origin,
        direction: Direction,
        softness: f32,
        noise: f32,
    },
    ScaleBuild {
        spread: f32,
        delay: f32,
    },
    CropSweep {
        axis: Axis,
        width: f32,
        feather: f32,
    },
    NoiseDisplace {
        amplitude: f32,
        frequency: f32,
        speed: f32,
    },
    Wave {
        axis: Axis,
        amplitude: f32,
        wavelength: f32,
        speed: f32,
    },
    Explode {
        distance: f32,
        falloff: f32,
    },
    PointCloud {
        size: f32,
        opacity_boost: f32,
    },
    Fade {
        color: [f32; 3],
        direction: Direction,
    },
    Vignette {
        amount: f32,
        radius: f32,
        softness: f32,
    },
    LightLeak {
        color: [f32; 3],
        angle: f32,
        softness: f32,
        drift: f32,
    },
    Grain {
        amount: f32,
        size: f32,
    },
    RgbSplit {
        offset: f32,
        angle: f32,
    },
    BlockGlitch {
        block: f32,
        jitter: f32,
        chance: f32,
    },
}

impl Effect {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Dissolve { .. } => "Dissolve",
            Self::ScaleBuild { .. } => "Scale Build",
            Self::CropSweep { .. } => "Crop Sweep",
            Self::NoiseDisplace { .. } => "Noise Displace",
            Self::Wave { .. } => "Wave",
            Self::Explode { .. } => "Explode",
            Self::PointCloud { .. } => "Point Cloud",
            Self::Fade { .. } => "Fade",
            Self::Vignette { .. } => "Vignette",
            Self::LightLeak { .. } => "Light Leak",
            Self::Grain { .. } => "Grain",
            Self::RgbSplit { .. } => "RGB Split",
            Self::BlockGlitch { .. } => "Block Glitch",
        }
    }

    pub fn family(&self) -> Family {
        match self {
            Self::Dissolve { .. } | Self::ScaleBuild { .. } | Self::CropSweep { .. } => {
                Family::Reveal
            }
            Self::NoiseDisplace { .. }
            | Self::Wave { .. }
            | Self::Explode { .. }
            | Self::PointCloud { .. } => Family::Distort,
            Self::Fade { .. }
            | Self::Vignette { .. }
            | Self::LightLeak { .. }
            | Self::Grain { .. } => Family::Image,
            Self::RgbSplit { .. } | Self::BlockGlitch { .. } => Family::Glitch,
        }
    }

    pub fn is_splat_space(&self) -> bool {
        matches!(self.family(), Family::Reveal | Family::Distort)
    }

    /// Every effect at its catalogue defaults, looked up by [`Effect::name`].
    pub const CATALOGUE: [Self; 13] = [
        Self::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.3,
            noise: 0.2,
        },
        Self::ScaleBuild {
            spread: 1.0,
            delay: 0.5,
        },
        Self::CropSweep {
            axis: Axis::Y,
            width: 0.3,
            feather: 0.1,
        },
        Self::NoiseDisplace {
            amplitude: 0.1,
            frequency: 2.0,
            speed: 1.0,
        },
        Self::Wave {
            axis: Axis::Y,
            amplitude: 0.1,
            wavelength: 1.0,
            speed: 1.0,
        },
        Self::Explode {
            distance: 0.5,
            falloff: 0.5,
        },
        Self::PointCloud {
            size: 0.2,
            opacity_boost: 0.5,
        },
        Self::Fade {
            color: [0.0, 0.0, 0.0],
            direction: Direction::In,
        },
        Self::Vignette {
            amount: 0.6,
            radius: 0.7,
            softness: 0.5,
        },
        Self::LightLeak {
            color: [1.0, 0.6, 0.2],
            angle: 0.6,
            softness: 0.5,
            drift: 1.0,
        },
        Self::Grain {
            amount: 0.15,
            size: 1.0,
        },
        Self::RgbSplit {
            offset: 4.0,
            angle: 0.0,
        },
        Self::BlockGlitch {
            block: 24.0,
            jitter: 0.1,
            chance: 0.3,
        },
    ];

    pub fn default_for(name: &str) -> Option<Self> {
        Self::CATALOGUE.into_iter().find(|e| e.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectClip {
    pub id: u32,
    pub lane: u8,
    pub start_s: f32,
    pub end_s: f32,
    pub ease: Ease,
    pub effect: Effect,
}

impl EffectClip {
    pub fn length_s(&self) -> f32 {
        self.end_s - self.start_s
    }
}

/// One effect running at a point in time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Active {
    pub effect: Effect,
    /// Eased 0..1 position within the clip.
    pub progress: f32,
    /// Absolute timeline time, for effects that animate on their own.
    pub time_s: f32,
    pub lane: u8,
}

/// Shortest clip the UI will make, so a clip can always be grabbed.
pub const MIN_CLIP_S: f32 = 0.1;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EffectTrack {
    clips: Vec<EffectClip>,
    #[serde(default)]
    next_id: u32,
}

impl EffectTrack {
    pub fn clips(&self) -> &[EffectClip] {
        &self.clips
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    pub fn active_at(&self, time_s: f32) -> Vec<Active> {
        self.clips
            .iter()
            .filter(|c| c.length_s() > 0.0 && time_s >= c.start_s && time_s <= c.end_s)
            .map(|c| Active {
                effect: c.effect,
                progress: c.ease.apply((time_s - c.start_s) / c.length_s()),
                time_s,
                lane: c.lane,
            })
            .collect()
    }

    /// Inserts `clip`, giving it a fresh id, and returns that id.
    pub fn add(&mut self, clip: EffectClip) -> u32 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        self.clips.push(EffectClip { id, ..clip });
        self.sort();
        id
    }

    pub fn remove(&mut self, id: u32) -> bool {
        let before = self.clips.len();
        self.clips.retain(|c| c.id != id);
        self.clips.len() != before
    }

    pub fn get(&self, id: u32) -> Option<&EffectClip> {
        self.clips.iter().find(|c| c.id == id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut EffectClip> {
        self.clips.iter_mut().find(|c| c.id == id)
    }

    /// Moves a clip to `start_s` on `lane`, keeping its length inside `0..duration_s`.
    pub fn move_clip(&mut self, id: u32, start_s: f32, lane: u8, duration_s: f32) {
        let Some(clip) = self.get_mut(id) else { return };
        let len = clip.length_s().max(MIN_CLIP_S).min(duration_s);
        let start = start_s.clamp(0.0, (duration_s - len).max(0.0));
        clip.start_s = start;
        clip.end_s = start + len;
        clip.lane = lane.min(LANES - 1);
        self.sort();
    }

    /// Sets both edges, keeping them ordered, at least [`MIN_CLIP_S`] apart and on the timeline.
    pub fn resize_clip(&mut self, id: u32, start_s: f32, end_s: f32, duration_s: f32) {
        let Some(clip) = self.get_mut(id) else { return };
        let start = start_s.clamp(0.0, duration_s);
        let end = end_s.clamp(0.0, duration_s);
        let (lo, hi) = if start <= end { (start, end) } else { (end, start) };
        let hi = hi.max(lo + MIN_CLIP_S).min(duration_s);
        let lo = lo.min(hi - MIN_CLIP_S).max(0.0);
        clip.start_s = lo;
        clip.end_s = hi;
        self.sort();
    }

    /// Pulls every clip back inside a timeline that has been shortened.
    pub fn clamp_to_duration(&mut self, duration_s: f32) {
        let ids: Vec<u32> = self.clips.iter().map(|c| c.id).collect();
        for id in ids {
            let (start, end) = {
                let c = self.get(id).expect("id came from this track");
                (c.start_s, c.end_s)
            };
            self.resize_clip(id, start, end, duration_s);
        }
    }

    /// The first lane with no clip overlapping `start_s..end_s`, if any.
    pub fn free_lane(&self, start_s: f32, end_s: f32) -> Option<u8> {
        (0..LANES).find(|lane| {
            !self
                .clips
                .iter()
                .any(|c| c.lane == *lane && c.start_s < end_s && start_s < c.end_s)
        })
    }

    fn sort(&mut self) {
        self.clips.sort_by(|a, b| {
            (a.lane, a.start_s)
                .partial_cmp(&(b.lane, b.start_s))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
}
```

Then in `crates/og-viewer/src/lib.rs`, add `pub mod effects;` beside the existing modules and re-export the names the app uses: `pub use effects::{Active, Effect, EffectClip, EffectTrack, Ease};`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-viewer effects::` then `cargo clippy -p og-viewer --all-targets`
Expected: PASS, no warnings. (`effects::image` and `effects::splat` do not exist yet — comment out those two `pub mod` lines until Task 3 and Task 5, or create them empty now.)

- [ ] **Step 5: Commit**

```bash
git add crates/og-viewer/src/effects/mod.rs crates/og-viewer/src/lib.rs
git commit -m "feat(effects): model effect clips on a lane track"
```

---

### Task 2: Persist effects in camera.json

**Files:**
- Modify: `crates/og-viewer/src/anim.rs` (the `CameraState` struct near line 282)
- Test: in-file `#[cfg(test)] mod tests` in `anim.rs`

**Interfaces:**
- Consumes: `EffectTrack` from Task 1.
- Produces: `CameraState { track, grade, effects }`.

- [ ] **Step 1: Write the failing test**

Add to the tests module in `crates/og-viewer/src/anim.rs`:

```rust
#[test]
fn a_camera_file_without_effects_still_loads() {
    let json = r#"{"track":{"keys":[],"duration_s":6.0,"fps":30,"smoothness":1.0},"grade":null}"#;
    let state: CameraState = serde_json::from_str(json).expect("old files must still parse");
    assert!(state.effects.is_empty());
}

#[test]
fn effects_survive_a_save_and_load() {
    let mut state = CameraState::default();
    state.effects.add(crate::effects::EffectClip {
        id: 0,
        lane: 1,
        start_s: 1.0,
        end_s: 2.5,
        ease: crate::effects::Ease::InOut,
        effect: crate::effects::Effect::default_for("Dissolve").unwrap(),
    });
    let json = serde_json::to_string(&state).unwrap();
    let back: CameraState = serde_json::from_str(&json).unwrap();
    assert_eq!(back.effects, state.effects);
}
```

If the existing `grade` field is not `Option`, drop `,"grade":null` from the first test's JSON and rely on its `#[serde(default)]`; check how `CameraState` is declared before writing the literal.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p og-viewer anim::`
Expected: FAIL — no field `effects` on `CameraState`.

- [ ] **Step 3: Write the implementation**

In `crates/og-viewer/src/anim.rs`, add to `CameraState`:

```rust
    #[serde(default)]
    pub effects: crate::effects::EffectTrack,
```

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-viewer`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/og-viewer/src/anim.rs
git commit -m "feat(effects): carry the effect track in camera.json"
```

---

### Task 3: Image-space effect uniform and reference

**Files:**
- Create: `crates/og-viewer/src/effects/image.rs`
- Test: in-file `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `Active`, `Effect`, `Direction` from Task 1.
- Produces: `ImageFx`, `ImageFx::from_active(&[Active]) -> ImageFx`, `ImageFx::uniform() -> ImageFxUniform`, `ImageFxUniform` (`bytemuck::Pod`), `image::apply(&ImageFx, uv: [f32; 2], rgb: [f32; 3]) -> [f32; 3]`.

The uniform layout, which Task 4's WGSL mirrors field for field:

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImageFxUniform {
    /// flash colour rgb, flash amount in w
    pub flash: [f32; 4],
    /// leak colour rgb, leak amount in w
    pub leak: [f32; 4],
    /// leak angle, leak softness, leak drift phase, grain amount
    pub leak_params: [f32; 4],
    /// vignette amount, vignette radius, vignette softness, grain size
    pub vignette: [f32; 4],
    /// split offset in pixels, split angle, block size in pixels, block jitter
    pub glitch: [f32; 4],
    /// block chance, time seconds, unused, unused
    pub glitch2: [f32; 4],
}
```

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Active, Direction, Effect};

    fn active(effect: Effect, progress: f32) -> Active {
        Active { effect, progress, time_s: 0.0, lane: 0 }
    }

    const MID: [f32; 3] = [0.5, 0.5, 0.5];
    const CENTER: [f32; 2] = [0.5, 0.5];

    #[test]
    fn nothing_active_changes_nothing() {
        let fx = ImageFx::from_active(&[]);
        assert!(fx.is_default());
        assert_eq!(apply(&fx, CENTER, MID), MID);
        let u = fx.uniform();
        assert_eq!(u.flash, [0.0; 4]);
        assert_eq!(u.vignette[0], 0.0);
        assert_eq!(std::mem::size_of::<ImageFxUniform>(), 96);
    }

    #[test]
    fn an_effect_at_progress_zero_is_a_no_op() {
        for effect in Effect::CATALOGUE.into_iter().filter(|e| !e.is_splat_space()) {
            let fx = ImageFx::from_active(&[active(effect, 0.0)]);
            let out = apply(&fx, [0.2, 0.8], MID);
            for i in 0..3 {
                assert!((out[i] - MID[i]).abs() < 1e-6, "{} moved: {out:?}", effect.name());
            }
        }
    }

    #[test]
    fn a_fade_in_ends_on_the_fade_colour() {
        let effect = Effect::Fade { color: [0.0, 0.0, 0.0], direction: Direction::In };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        let out = apply(&fx, CENTER, MID);
        assert!(out.iter().all(|c| *c < 1e-6), "{out:?}");
    }

    #[test]
    fn a_fade_out_starts_on_the_fade_colour_and_clears() {
        let effect = Effect::Fade { color: [1.0, 1.0, 1.0], direction: Direction::Out };
        let start = apply(&ImageFx::from_active(&[active(effect, 0.0)]), CENTER, MID);
        assert!(start.iter().all(|c| (*c - 1.0).abs() < 1e-6), "{start:?}");
        let end = apply(&ImageFx::from_active(&[active(effect, 1.0)]), CENTER, MID);
        assert!(end.iter().all(|c| (*c - 0.5).abs() < 1e-6), "{end:?}");
    }

    #[test]
    fn a_vignette_darkens_the_corner_and_spares_the_centre() {
        let effect = Effect::Vignette { amount: 1.0, radius: 0.4, softness: 0.3 };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        let middle = apply(&fx, CENTER, MID);
        let corner = apply(&fx, [0.0, 0.0], MID);
        assert!((middle[0] - 0.5).abs() < 1e-3, "{middle:?}");
        assert!(corner[0] < 0.2, "{corner:?}");
    }

    #[test]
    fn a_light_leak_only_brightens() {
        let effect = Effect::LightLeak { color: [1.0, 0.5, 0.0], angle: 0.0, softness: 0.5, drift: 0.0 };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        for uv in [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]] {
            let out = apply(&fx, uv, MID);
            assert!(out.iter().zip(MID).all(|(o, m)| *o >= m - 1e-6), "{uv:?} -> {out:?}");
        }
    }

    #[test]
    fn grain_moves_pixels_but_stays_in_range() {
        let effect = Effect::Grain { amount: 0.5, size: 1.0 };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        let a = apply(&fx, [0.11, 0.42], MID);
        let b = apply(&fx, [0.83, 0.17], MID);
        assert!(a != b, "grain should differ per pixel");
        assert!(a.iter().chain(b.iter()).all(|c| (0.0..=1.0).contains(c)));
    }

    #[test]
    fn strengths_from_two_clips_add_up_and_clamp() {
        let v = Effect::Vignette { amount: 0.8, radius: 0.5, softness: 0.5 };
        let fx = ImageFx::from_active(&[active(v, 1.0), active(v, 1.0)]);
        assert!((fx.vignette_amount - 1.0).abs() < 1e-6, "{}", fx.vignette_amount);
    }

    #[test]
    fn glitch_and_split_reach_the_uniform_in_pixels() {
        let fx = ImageFx::from_active(&[
            active(Effect::RgbSplit { offset: 6.0, angle: 0.25 }, 1.0),
            active(Effect::BlockGlitch { block: 20.0, jitter: 0.2, chance: 0.5 }, 1.0),
        ]);
        let u = fx.uniform();
        assert!((u.glitch[0] - 6.0).abs() < 1e-6);
        assert!((u.glitch[1] - 0.25).abs() < 1e-6);
        assert!((u.glitch[2] - 20.0).abs() < 1e-6);
        assert!((u.glitch2[0] - 0.5).abs() < 1e-6);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p og-viewer effects::image`
Expected: FAIL — `ImageFx` not found.

- [ ] **Step 3: Write the implementation**

`ImageFx` is a plain accumulator; each effect writes its own fields, and effects of the same kind on different lanes add and clamp:

```rust
use crate::effects::{Active, Direction, Effect};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageFx {
    pub flash_color: [f32; 3],
    pub flash_amount: f32,
    pub leak_color: [f32; 3],
    pub leak_amount: f32,
    pub leak_angle: f32,
    pub leak_softness: f32,
    pub leak_phase: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub vignette_amount: f32,
    pub vignette_radius: f32,
    pub vignette_softness: f32,
    pub split_offset: f32,
    pub split_angle: f32,
    pub block_size: f32,
    pub block_jitter: f32,
    pub block_chance: f32,
    pub time_s: f32,
}
```

`Default` sets every amount to 0, `grain_size` and `block_size` to 1, `vignette_radius` to 0.5, and everything else to 0 — the values the shader treats as "off".

`from_active` folds the list:

| Effect | Contribution at progress `p` |
|---|---|
| `Fade { color, direction }` | `flash_color = color`; `flash_amount += if direction == In { p } else { 1 - p }` |
| `Vignette { amount, radius, softness }` | `vignette_amount += amount * p`; `radius`, `softness` copied |
| `LightLeak { color, angle, softness, drift }` | `leak_color = color`; `leak_amount += p`; `angle`, `softness` copied; `leak_phase = time_s * drift` |
| `Grain { amount, size }` | `grain_amount += amount * p`; `grain_size = size.max(0.25)` |
| `RgbSplit { offset, angle }` | `split_offset += offset * p`; `angle` copied |
| `BlockGlitch { block, jitter, chance }` | `block_size = block.max(1.0)`; `block_jitter += jitter * p`; `block_chance += chance * p` |

Splat-space effects are skipped. `time_s` takes the last active clip's time. Every accumulated amount is clamped to `0..=1` at the end (`split_offset` and `block_size` are pixel counts and are only clamped to `>= 0`).

`uniform()` packs the struct into `ImageFxUniform` in the layout given above. `apply` implements steps 3-6 of the spec's order — leak, vignette, grain, flash — against a `uv` in `0..1`:

```rust
pub fn apply(fx: &ImageFx, uv: [f32; 2], rgb: [f32; 3]) -> [f32; 3] {
    let mut out = rgb;

    // light leak: a soft band running along `angle`, drifting with `leak_phase`
    if fx.leak_amount > 0.0 {
        let (s, c) = (fx.leak_angle * std::f32::consts::TAU).sin_cos();
        let d = (uv[0] - 0.5) * c + (uv[1] - 0.5) * s + fx.leak_phase.sin() * 0.25;
        let band = (1.0 - (d.abs() / (fx.leak_softness.max(1e-3))).min(1.0)).powi(2);
        for i in 0..3 {
            out[i] += fx.leak_color[i] * band * fx.leak_amount;
        }
    }

    // vignette: radial falloff from the centre
    if fx.vignette_amount > 0.0 {
        let dx = uv[0] - 0.5;
        let dy = uv[1] - 0.5;
        let r = (dx * dx + dy * dy).sqrt() * std::f32::consts::SQRT_2;
        let edge = fx.vignette_radius.max(1e-3);
        let soft = fx.vignette_softness.max(1e-3);
        let t = ((r - edge) / soft).clamp(0.0, 1.0);
        let shade = 1.0 - t * t * fx.vignette_amount;
        for c in &mut out {
            *c *= shade;
        }
    }

    // grain: a hash of the (quantised) pixel, symmetric around zero
    if fx.grain_amount > 0.0 {
        let n = hash2(uv[0] / fx.grain_size.max(1e-3), uv[1] / fx.grain_size.max(1e-3)) - 0.5;
        for c in &mut out {
            *c += n * fx.grain_amount * 0.5;
        }
    }

    // flash: mix all the way to the flash colour
    if fx.flash_amount > 0.0 {
        for i in 0..3 {
            out[i] += (fx.flash_color[i] - out[i]) * fx.flash_amount;
        }
    }

    for c in &mut out {
        *c = c.clamp(0.0, 1.0);
    }
    out
}

/// Cheap deterministic hash in 0..1, matching the WGSL copy bit for bit in spirit
/// (both use the same constants and the same fract-of-sine form).
pub fn hash2(x: f32, y: f32) -> f32 {
    let v = (x * 127.1 + y * 311.7).sin() * 43758.545;
    v - v.floor()
}
```

`is_default()` compares against `ImageFx::default()`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-viewer effects::image` and `cargo clippy -p og-viewer --all-targets`
Expected: PASS, no warnings.

- [ ] **Step 5: Commit**

```bash
git add crates/og-viewer/src/effects/image.rs
git commit -m "feat(effects): accumulate image effects into one uniform"
```

---

### Task 4: Image effects in the blit shader

**Files:**
- Modify: `crates/og-viewer/src/splat_blit.wgsl`
- Modify: `crates/og-viewer/src/renderer.rs` (`SceneInput`, `SplatBlitPipeline` uniform buffer)
- Test: `crates/og-viewer/src/effects/image.rs` — add an `#[ignore]`d GPU test

**Interfaces:**
- Consumes: `ImageFxUniform` from Task 3.
- Produces: `SceneInput.effects: &'a [Active]`; the blit pipeline uploading `GradeUniform` followed by `ImageFxUniform`.

- [ ] **Step 1: Extend the shader**

In `splat_blit.wgsl`, append the six fx vectors to `struct Uniforms` in exactly the `ImageFxUniform` order (`flash`, `leak`, `leak_params`, `vignette`, `glitch`, `glitch2`), then rework `fs_main` so the sample coordinate is perturbed before the fetch:

```wgsl
fn hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.545);
}

fn fetch(px: vec2<i32>) -> vec4<f32> {
    let x = u32(clamp(px.x, 0, i32(uniforms.img_width) - 1));
    let y = u32(clamp(px.y, 0, i32(uniforms.img_height) - 1));
    let base = (y * uniforms.img_width + x) * 4u;
    return vec4<f32>(image_data[base], image_data[base + 1u], image_data[base + 2u], image_data[base + 3u]);
}
```

`fs_main` then:

1. Computes `px = vec2<i32>(uv * size)`.
2. Block glitch — `let row = floor(f32(px.y) / max(uniforms.glitch.z, 1.0));` and, when `hash2(vec2<f32>(row, floor(uniforms.glitch2.y * 12.0))) < uniforms.glitch2.x`, shifts `px.x` by `(hash2(...) - 0.5) * uniforms.glitch.w * f32(uniforms.img_width)`.
3. RGB split — fetches red at `px + off`, blue at `px - off`, green at `px`, where `off = uniforms.glitch.x * vec2(cos(a), sin(a))` with `a = uniforms.glitch.y * 6.2831853`. Alpha comes from the green (centre) fetch. When `uniforms.glitch.x == 0.0` this is three fetches of the same texel and the result is unchanged.
4. Runs the existing grading chain unchanged.
5. Composites the background, then applies leak, vignette, grain and flash with the same formulas as `image::apply` — the effects work on the finished picture, so a fade takes the backdrop with it instead of leaving it grey.

- [ ] **Step 2: Extend the uniform upload**

In `renderer.rs`, the blit uniform buffer currently holds `img_width, img_height, pad, GradeUniform`. Append `ImageFxUniform` bytes after the grade bytes and grow the buffer size accordingly. `SceneInput` gains:

```rust
    pub effects: &'a [Active],
```

and `render_scene` builds `let fx = crate::effects::image::ImageFx::from_active(scene.effects);` then packs `fx.uniform()`. Update the two existing `SceneInput { .. }` literals in `renderer.rs` (in `render_overlay_rgba` and any test helper) with `effects: &[]`.

- [ ] **Step 3: Write the GPU cross-check test**

Add to `effects/image.rs`:

```rust
#[tokio::test]
#[ignore = "needs a GPU"]
async fn the_shader_matches_the_reference() {
    use crate::effects::{Active, Effect};
    let mut viewer = crate::Viewer::new().await.expect("gpu");
    let effects = [Active {
        effect: Effect::Vignette { amount: 1.0, radius: 0.4, softness: 0.3 },
        progress: 1.0,
        time_s: 0.0,
        lane: 0,
    }];
    let frame = viewer
        .render_scene(
            crate::SceneInput {
                splats: None,
                points: &[],
                frusta: &[],
                lines: &[],
                show_overlay: false,
                grade: crate::Grade { background: [0.5, 0.5, 0.5, 1.0], ..Default::default() },
                effects: &effects,
            },
            &test_camera(),
            64,
            64,
        )
        .await
        .expect("render");

    let fx = ImageFx::from_active(&effects);
    for (x, y) in [(32usize, 32usize), (2, 2), (60, 8)] {
        let uv = [(x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0];
        let want = apply(&fx, uv, [0.5, 0.5, 0.5]);
        let i = (y * 64 + x) * 4;
        for c in 0..3 {
            let got = f32::from(frame.rgba[i + c]) / 255.0;
            assert!((got - want[c]).abs() <= 2.0 / 255.0, "pixel {x},{y} channel {c}: {got} vs {want:?}");
        }
    }
}
```

`test_camera()` builds a default `brush_render::camera::Camera` the same way `renderer.rs`'s existing tests or `selection.rs::tests::cam()` do — reuse that helper rather than writing a new one. Grain, glitch and split are excluded from this test on purpose: their hashes are allowed to differ between CPU and GPU.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-viewer` then `cargo test -p og-viewer -- --ignored the_shader_matches_the_reference`
Expected: both PASS. The second needs a GPU; if the machine has none, note it and move on.

- [ ] **Step 5: Verify nothing changed with no effects**

Run: `cargo test -p og-viewer` and confirm the existing grade tests still pass — an empty `effects` slice must leave the frame identical.

- [ ] **Step 6: Commit**

```bash
git add crates/og-viewer/src/splat_blit.wgsl crates/og-viewer/src/renderer.rs crates/og-viewer/src/effects/image.rs
git commit -m "feat(effects): run image effects in the blit pass"
```

---

### Task 5: Splat-space effects

**Files:**
- Create: `crates/og-viewer/src/effects/splat.rs`
- Modify: `crates/og-viewer/src/renderer.rs`
- Test: in-file `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `Active`, `Effect`, `Shape`, `Origin`, `Direction`, `Axis` from Task 1.
- Produces: `SplatContext { center: [f32; 3], radius: f32, camera_pos: [f32; 3] }`, `apply_splat_effects(&Splats, &[Active], SplatContext) -> Splats`, and the scalar references `reveal_alpha`, `displacement`, `scale_delta`, `hash1`.

The scalar references are the tested surface; the tensor code mirrors them. `brush_render::Splats` packs `transforms` as `[N, 10]` — means at `0..3`, rotations at `3..7`, log scales at `7..10` — with `raw_opacities` as `[N]`, exactly as `og_train::edit::keep_rows` uses them.

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Axis, Direction, Effect, Origin, Shape};

    const CTX: SplatContext = SplatContext {
        center: [0.0, 0.0, 0.0],
        radius: 1.0,
        camera_pos: [0.0, 0.0, 4.0],
    };

    fn dissolve(direction: Direction) -> Effect {
        Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction,
            softness: 0.0,
            noise: 0.0,
        }
    }

    #[test]
    fn every_effect_is_a_no_op_at_progress_zero() {
        let point = [0.3, -0.2, 0.6];
        for effect in Effect::CATALOGUE.into_iter().filter(Effect::is_splat_space) {
            assert!(
                (reveal_alpha(&effect, point, 7, 0.0, 0.0, CTX) - 1.0).abs() < 1e-6,
                "{} hid a splat",
                effect.name()
            );
            let d = displacement(&effect, point, 7, 0.0, 0.0, CTX);
            assert!(d.iter().all(|v| v.abs() < 1e-6), "{} moved a splat: {d:?}", effect.name());
            let s = scale_delta(&effect, point, 7, 0.0, 0.0, CTX);
            assert!(s.abs() < 1e-6, "{} resized a splat: {s}", effect.name());
        }
    }

    #[test]
    fn a_sphere_dissolve_in_clears_the_scene_from_the_middle() {
        let inner = [0.1, 0.0, 0.0];
        let outer = [0.95, 0.0, 0.0];
        let e = dissolve(Direction::In);
        assert!(reveal_alpha(&e, inner, 0, 0.5, 0.0, CTX) < 0.01, "middle should be gone");
        assert!(reveal_alpha(&e, outer, 0, 0.5, 0.0, CTX) > 0.99, "edge should remain");
        assert!(reveal_alpha(&e, outer, 0, 1.0, 0.0, CTX) < 0.01, "all gone at the end");
    }

    #[test]
    fn direction_out_is_the_mirror_of_direction_in() {
        let p = [0.5, 0.0, 0.0];
        let a = reveal_alpha(&dissolve(Direction::In), p, 0, 0.3, 0.0, CTX);
        let b = reveal_alpha(&dissolve(Direction::Out), p, 0, 0.3, 0.0, CTX);
        assert!((a + b - 1.0).abs() < 1e-6, "{a} and {b} should complement");
    }

    #[test]
    fn softness_gives_a_gradient_instead_of_a_hard_edge() {
        let soft = Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.5,
            noise: 0.0,
        };
        let a = reveal_alpha(&soft, [0.5, 0.0, 0.0], 0, 0.5, 0.0, CTX);
        assert!(a > 0.01 && a < 0.99, "expected a partial alpha, got {a}");
    }

    #[test]
    fn noise_gives_each_splat_its_own_moment_and_stays_stable() {
        let noisy = Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.1,
            noise: 1.0,
        };
        let p = [0.5, 0.0, 0.0];
        let a = reveal_alpha(&noisy, p, 3, 0.5, 0.0, CTX);
        let b = reveal_alpha(&noisy, p, 9, 0.5, 0.0, CTX);
        assert!((a - b).abs() > 1e-3, "different splats should differ");
        assert!((a - reveal_alpha(&noisy, p, 3, 0.5, 0.0, CTX)).abs() < 1e-9, "must be stable");
    }

    #[test]
    fn a_crop_sweep_travels_along_its_axis() {
        let e = Effect::CropSweep { axis: Axis::Y, width: 0.2, feather: 0.0 };
        let low = [0.0, -0.9, 0.0];
        let high = [0.0, 0.9, 0.0];
        assert!(reveal_alpha(&e, low, 0, 0.05, 0.0, CTX) < reveal_alpha(&e, high, 0, 0.05, 0.0, CTX));
        assert!(reveal_alpha(&e, high, 0, 0.95, 0.0, CTX) < reveal_alpha(&e, low, 0, 0.95, 0.0, CTX));
    }

    #[test]
    fn explode_pushes_outward_from_the_centre() {
        let e = Effect::Explode { distance: 1.0, falloff: 0.0 };
        let d = displacement(&e, [1.0, 0.0, 0.0], 0, 1.0, 0.0, CTX);
        assert!(d[0] > 0.5 && d[1].abs() < 1e-6 && d[2].abs() < 1e-6, "{d:?}");
    }

    #[test]
    fn a_wave_swings_both_ways_over_a_wavelength() {
        let e = Effect::Wave { axis: Axis::Y, amplitude: 1.0, wavelength: 1.0, speed: 0.0 };
        let a = displacement(&e, [0.0, 0.0, 0.0], 0, 1.0, 0.0, CTX)[1];
        let b = displacement(&e, [0.5, 0.0, 0.0], 0, 1.0, 0.0, CTX)[1];
        assert!(a * b < 0.0, "half a wavelength apart should be opposite: {a} vs {b}");
    }

    #[test]
    fn noise_displace_moves_with_time() {
        let e = Effect::NoiseDisplace { amplitude: 1.0, frequency: 1.0, speed: 1.0 };
        let a = displacement(&e, [0.2, 0.3, 0.4], 5, 1.0, 0.0, CTX);
        let b = displacement(&e, [0.2, 0.3, 0.4], 5, 1.0, 1.0, CTX);
        assert!(a != b, "the field should drift");
    }

    #[test]
    fn point_cloud_shrinks_and_scale_build_grows() {
        let shrink = Effect::PointCloud { size: 0.2, opacity_boost: 0.5 };
        assert!(scale_delta(&shrink, [0.0; 3], 0, 1.0, 0.0, CTX) < -0.5);
        let build = Effect::ScaleBuild { spread: 1.0, delay: 0.0 };
        let early = scale_delta(&build, [0.0; 3], 0, 0.1, 0.0, CTX);
        let late = scale_delta(&build, [0.0; 3], 0, 0.9, 0.0, CTX);
        assert!(early < late && late.abs() < 1e-6, "{early} then {late}");
    }

    #[test]
    fn hashes_are_stable_and_spread_out() {
        assert!((hash1(42) - hash1(42)).abs() < 1e-9);
        let values: Vec<f32> = (0..64).map(hash1).collect();
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.2, "hash is lopsided: {mean}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p og-viewer effects::splat`
Expected: FAIL — `reveal_alpha` not found.

- [ ] **Step 3: Write the scalar reference**

Signatures (each takes the splat's world position, its index, the eased progress, the absolute time, and the scene context):

```rust
pub fn reveal_alpha(effect: &Effect, p: [f32; 3], index: u32, progress: f32, time_s: f32, ctx: SplatContext) -> f32;
pub fn displacement(effect: &Effect, p: [f32; 3], index: u32, progress: f32, time_s: f32, ctx: SplatContext) -> [f32; 3];
pub fn scale_delta(effect: &Effect, p: [f32; 3], index: u32, progress: f32, time_s: f32, ctx: SplatContext) -> f32;
pub fn hash1(index: u32) -> f32;
```

Maths, all distances normalised by `ctx.radius` so a scene of any size behaves the same:

- **Dissolve** — `d` is the shape's normalised signed distance from the origin point: `Sphere` → `|p - o| / radius`; `Box` → `max(|p - o|) / radius` per component; `Plane` → `(p - o) · axis_y / radius`, remapped to `0..1`. The wavefront sits at `front = progress * (1 + softness + noise)`. Per-splat offset `hash1(index) * noise` delays the splat. Visible fraction is `smoothstep(front - softness - offset, front - offset, d)` for `Direction::In` (the middle vanishes first) and `1 - that` for `Direction::Out`. `Origin::Center` uses `ctx.center`, `Origin::Camera` uses `ctx.camera_pos`, `Origin::Custom(pt)` uses `pt`.
- **CropSweep** — a cut travels along `axis` from `-1 - width` to `1 + width` across the clip; a splat is visible while its normalised coordinate is ahead of the cut, fading out over `feather`. At progress 0 nothing is cut; at progress 1 nothing is left.
- **ScaleBuild** — `t = ((progress - hash1(index) * delay) / (1 - delay).max(1e-3)).clamp(0, 1)`; `scale_delta = (t - 1) * 6.0 * spread` (log-space, so `t = 0` means "invisibly small" and `t = 1` is untouched). `reveal_alpha` returns 1.
- **PointCloud** — `scale_delta = -progress * 6.0 * (1 - size)`; opacity is boosted separately in the tensor path by `1 + progress * opacity_boost` (clamped below 1.0 after the sigmoid).
- **NoiseDisplace** — three hashes of `(index, channel)` shifted by `time_s * speed`, scaled by `amplitude * radius * progress`, with `frequency` scaling the position fed into the hash.
- **Wave** — `sin((p·other_axis / wavelength + time_s * speed) * TAU) * amplitude * radius * progress` along `axis`, where `other_axis` is the next axis cyclically (`X` waves along `Y`'s position, and so on).
- **Explode** — direction `(p - ctx.center)` normalised (falling back to a hash-derived direction when the splat sits on the centre), magnitude `distance * radius * progress`, reduced by `falloff` with the splat's normalised distance: `* (1 - falloff * d).max(0)`. `scale_delta = -progress * falloff * 2.0`.

`hash1` uses the same fract-of-sine form as `image::hash2`, seeded by the index.

- [ ] **Step 4: Run the scalar tests**

Run: `cargo test -p og-viewer effects::splat`
Expected: PASS.

- [ ] **Step 5: Write the tensor path**

```rust
pub fn apply_splat_effects(splats: &Splats, active: &[Active], ctx: SplatContext) -> Splats;
```

Returns `splats.clone()` untouched when no active effect is splat-space. Otherwise, once per effect, in the order given (lane order is already guaranteed by `active_at`):

1. Read means as `let means = splats.transforms.val().slice(s![.., 0..3]);` — `[N, 3]`.
2. Build an index tensor `idx: Tensor<1>` of `0..N` once and reuse it, so hashes match the scalar `hash1`.
3. Compute the per-splat alpha multiplier, displacement `[N, 3]` and log-scale delta `[N, 1]` with tensor ops mirroring the scalar formulas (`sin`, `fract` via `x - x.floor()`, `clamp`, `powf_scalar`).
4. Apply: `transforms = transforms.slice_assign(s![.., 0..3], means + displacement)` and `slice_assign(s![.., 7..10], log_scales + delta)`.
5. Apply alpha through the sigmoid, following `fold_min_scale`'s pattern so the logit stays finite:

```rust
fn scale_opacity(raw: Tensor<1>, m: Tensor<1>) -> Tensor<1> {
    let opac = burn::tensor::activation::sigmoid(raw).mul(m).clamp(1e-6, 1.0 - 1e-6);
    opac.clone().div(opac.neg().add_scalar(1.0)).log()
}
```

Wrap the field writes the way `edit.rs` does: `splats.transforms = splats.transforms.map(|t| ...)`.

- [ ] **Step 6: Write the GPU test for the tensor path**

```rust
#[tokio::test]
#[ignore = "needs a GPU"]
async fn the_tensor_path_matches_the_reference() {
    // Build 8 splats on a unit ring, run a half-way sphere dissolve, read the
    // opacities back and compare against reveal_alpha for each index.
}
```

Fill the body using `og_train::session::splat_attributes` (or `read_splats`) to read the result back, asserting each opacity is within 1/255 of `sigmoid(raw) * reveal_alpha(...)` and that `num_splats()` is unchanged.

- [ ] **Step 7: Wire it into the renderer**

In `renderer.rs::render_scene`, before `render_splats`:

```rust
let splats = scene.splats.map(|s| {
    crate::effects::splat::apply_splat_effects(s, scene.effects, scene.splat_context)
});
```

`SceneInput` gains `pub splat_context: SplatContext`, defaulting to `SplatContext { center: [0.0; 3], radius: 1.0, camera_pos: [0.0, 0.0, 1.0] }` at every existing construction site.

- [ ] **Step 8: Run tests**

Run: `cargo test -p og-viewer` and `cargo clippy -p og-viewer --all-targets`
Expected: PASS, no warnings.

- [ ] **Step 9: Commit**

```bash
git add crates/og-viewer/src/effects/splat.rs crates/og-viewer/src/renderer.rs
git commit -m "feat(effects): bend splats with per-frame tensor ops"
```

---

### Task 6: Viewport carries effects

**Files:**
- Modify: `apps/opengaussian/src/viewport.rs`
- Test: none (thin plumbing; covered by Task 12's manual check)

**Interfaces:**
- Consumes: `Active`, `SplatContext`, `SceneInput.effects` from Tasks 1-5.
- Produces: `Viewport::set_effects(Vec<Active>)`, `Viewport::set_scene_bounds(glam::Vec3, f32)`, `Viewport::render_frame(rig, effects: Vec<Active>, width, height)`.

- [ ] **Step 1: Add the state**

In `imp::Viewport`, add:

```rust
        pub effects: RefCell<Arc<Vec<Active>>>,
        pub scene_bounds: Cell<(glam::Vec3, f32)>,
```

`RenderRequest` gains `effects: Arc<Vec<Active>>` and `bounds: (glam::Vec3, f32)`; the render task turns them into `SceneInput.effects` / `SceneInput.splat_context` (camera position comes from the request's rig — `rig.camera().position` or the equivalent the rig already exposes; check `camera_rig.rs` before writing it).

- [ ] **Step 2: Add the setters**

```rust
    pub fn set_effects(&self, effects: Vec<Active>) {
        let imp = self.imp();
        if imp.effects.borrow().as_slice() != effects.as_slice() {
            *imp.effects.borrow_mut() = Arc::new(effects);
            imp.needs_render.set(true);
        }
    }

    pub fn set_scene_bounds(&self, center: glam::Vec3, radius: f32) {
        self.imp().scene_bounds.set((center, radius.max(1e-3)));
    }
```

`frame_scene` already receives a centre and an extent — call `set_scene_bounds` from inside it so bounds track the loaded scene automatically.

- [ ] **Step 3: Extend `render_frame`**

```rust
    pub async fn render_frame(
        &self,
        rig: CameraRig,
        effects: Vec<Active>,
        width: u32,
        height: u32,
    ) -> Result<RgbaFrame, String>
```

passing `effects: Arc::new(effects)` into the request. Update the call in `render_job.rs` (Task 11) and any other caller the compiler points at.

- [ ] **Step 4: Build**

Run: `cargo build -p opengaussian`
Expected: compiles once `render_job.rs` passes the new argument — if it does not yet, pass `Vec::new()` there for now and fix it properly in Task 11.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/viewport.rs
git commit -m "feat(effects): let the viewport render with effects"
```

---

### Task 7: Lane geometry helpers

**Files:**
- Create: `apps/opengaussian/src/timeline/fx.rs`
- Modify: `apps/opengaussian/src/timeline.rs` (add `mod fx;` — moving `timeline.rs` to `timeline/mod.rs` is not required; Rust 2018+ allows `timeline.rs` plus a `timeline/` directory)
- Test: in-file `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `EffectTrack`, `EffectClip`, `LANES`, `MIN_CLIP_S` from Task 1, and `time_at_x` / `x_at_time` already in `timeline.rs`.
- Produces: `LANE_HEIGHT`, `EDGE_GRAB_PX`, `SNAP_PX`, `Hit`, `hit_test`, `snap_time`, `lane_at_y`.

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use og_viewer::effects::{Ease, Effect, EffectClip, EffectTrack};

    const WIDTH: f64 = 600.0;
    const DURATION: f32 = 6.0;

    fn track() -> (EffectTrack, u32) {
        let mut t = EffectTrack::default();
        let id = t.add(EffectClip {
            id: 0,
            lane: 0,
            start_s: 1.0,
            end_s: 3.0,
            ease: Ease::Linear,
            effect: Effect::default_for("Dissolve").unwrap(),
        });
        (t, id)
    }

    #[test]
    fn clicking_the_middle_of_a_clip_grabs_the_body() {
        let (t, id) = track();
        let x = f64::from(2.0 / DURATION) * WIDTH;
        assert_eq!(hit_test(&t, 0, x, WIDTH, DURATION), Some(Hit::Body(id)));
    }

    #[test]
    fn clicking_an_edge_grabs_that_edge() {
        let (t, id) = track();
        let start_x = f64::from(1.0 / DURATION) * WIDTH;
        let end_x = f64::from(3.0 / DURATION) * WIDTH;
        assert_eq!(hit_test(&t, 0, start_x + 1.0, WIDTH, DURATION), Some(Hit::Start(id)));
        assert_eq!(hit_test(&t, 0, end_x - 1.0, WIDTH, DURATION), Some(Hit::End(id)));
    }

    #[test]
    fn clicking_empty_space_or_another_lane_grabs_nothing() {
        let (t, _) = track();
        assert_eq!(hit_test(&t, 0, WIDTH - 5.0, WIDTH, DURATION), None);
        assert_eq!(hit_test(&t, 1, WIDTH / 2.0, WIDTH, DURATION), None);
    }

    #[test]
    fn a_short_clip_still_has_a_grabbable_body() {
        let mut t = EffectTrack::default();
        let id = t.add(EffectClip {
            id: 0,
            lane: 0,
            start_s: 1.0,
            end_s: 1.1,
            ease: Ease::Linear,
            effect: Effect::default_for("Grain").unwrap(),
        });
        let x = f64::from(1.05 / DURATION) * WIDTH;
        assert!(matches!(
            hit_test(&t, 0, x, WIDTH, DURATION),
            Some(Hit::Body(got) | Hit::Start(got) | Hit::End(got)) if got == id
        ));
    }

    #[test]
    fn times_snap_to_nearby_anchors_only() {
        let anchors = [0.0, 2.0, 6.0];
        assert!((snap_time(2.02, &anchors, WIDTH, DURATION) - 2.0).abs() < 1e-6);
        assert!((snap_time(2.5, &anchors, WIDTH, DURATION) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn the_y_position_picks_a_lane_and_never_leaves_the_track() {
        assert_eq!(lane_at_y(-40.0), 0);
        assert_eq!(lane_at_y(LANE_HEIGHT as f64 * 1.5), 1);
        assert_eq!(lane_at_y(LANE_HEIGHT as f64 * 99.0), og_viewer::effects::LANES - 1);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p opengaussian timeline::fx`
Expected: FAIL — module not found.

- [ ] **Step 3: Write the implementation**

```rust
use og_viewer::effects::{EffectTrack, LANES};

pub const LANE_HEIGHT: i32 = 22;
pub const EDGE_GRAB_PX: f64 = 6.0;
pub const SNAP_PX: f64 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Body(u32),
    Start(u32),
    End(u32),
}

/// Which clip on `lane` sits under `x`, and whether the pointer is on an edge.
/// Edges only win when the clip is wide enough that both edges plus a body fit.
pub fn hit_test(track: &EffectTrack, lane: u8, x: f64, width: f64, duration_s: f32) -> Option<Hit> {
    for clip in track.clips().iter().filter(|c| c.lane == lane) {
        let start = super::x_at_time(clip.start_s, width, duration_s);
        let end = super::x_at_time(clip.end_s, width, duration_s);
        if x < start - 1.0 || x > end + 1.0 {
            continue;
        }
        let room = (end - start) > EDGE_GRAB_PX * 3.0;
        if room && x - start <= EDGE_GRAB_PX {
            return Some(Hit::Start(clip.id));
        }
        if room && end - x <= EDGE_GRAB_PX {
            return Some(Hit::End(clip.id));
        }
        return Some(Hit::Body(clip.id));
    }
    None
}

/// Pulls `time_s` onto the nearest anchor within [`SNAP_PX`] on screen.
pub fn snap_time(time_s: f32, anchors: &[f32], width: f64, duration_s: f32) -> f32 {
    let x = super::x_at_time(time_s, width, duration_s);
    anchors
        .iter()
        .copied()
        .filter(|a| (super::x_at_time(*a, width, duration_s) - x).abs() <= SNAP_PX)
        .min_by(|a, b| {
            let da = (super::x_at_time(*a, width, duration_s) - x).abs();
            let db = (super::x_at_time(*b, width, duration_s) - x).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(time_s)
}

pub fn lane_at_y(y: f64) -> u8 {
    let lane = (y / f64::from(LANE_HEIGHT)).floor();
    lane.clamp(0.0, f64::from(LANES - 1)) as u8
}
```

`x_at_time` and `time_at_x` are already `pub` in `timeline.rs`; reference them through `super::`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p opengaussian timeline::fx`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/timeline/fx.rs apps/opengaussian/src/timeline.rs
git commit -m "feat(timeline): lay out effect lanes"
```

---

### Task 8: Draw the lanes and drag clips

**Files:**
- Modify: `apps/opengaussian/src/timeline.rs`
- Modify: `apps/opengaussian/src/style.css`
- Test: manual, plus the Task 7 unit tests still passing

**Interfaces:**
- Consumes: Task 7's helpers, `EffectTrack` from Task 1.
- Produces: `Timeline::{effects, set_effects, selected_clip, connect_clip_selected, active_effects}`.

- [ ] **Step 1: Add the state**

In `imp::Timeline` add:

```rust
        pub effects: RefCell<EffectTrack>,
        pub selected: Cell<Option<u32>>,
        pub drag: Cell<Option<(fx::Hit, f32)>>, // hit plus the grab offset in seconds
        pub fx_area: RefCell<Option<gtk::DrawingArea>>,
        pub on_clip_selected: RefCell<Option<Box<dyn Fn(Option<u32>)>>>,
```

- [ ] **Step 2: Build the lane area**

In `build()`, after the existing key-track `DrawingArea` is appended, add one `DrawingArea` covering all lanes:

```rust
        let fx_area = gtk::DrawingArea::new();
        fx_area.set_content_height(fx::LANE_HEIGHT * i32::from(og_viewer::effects::LANES));
        fx_area.set_hexpand(true);
        fx_area.set_draw_func(clone!(
            #[weak(rename_to = this)]
            self,
            move |_, cr, w, h| this.draw_lanes(cr, w as f64, h as f64)
        ));
        self.install_lane_input(&fx_area);
        root.append(&fx_area);
        *imp.fx_area.borrow_mut() = Some(fx_area);
```

and an `+ Effect` button in the transport row, next to the existing remove button:

```rust
        let add_fx = gtk::Button::with_label("Add Effect…");
        add_fx.set_tooltip_text(Some("Drop an effect at the playhead"));
        add_fx.connect_clicked(clone!(
            #[weak(rename_to = this)]
            self,
            move |button| library::present(&this, button)
        ));
        transport.append(&add_fx);
```

- [ ] **Step 3: Draw**

`draw_lanes` mirrors `draw_track`'s style: a faint baseline per lane, then for each clip a rounded rectangle from `x_at_time(start)` to `x_at_time(end)` on its lane row, filled with the family colour at 35% alpha, outlined at full alpha, with the effect name drawn inside when the bar is wider than 40 px. The selected clip gets a 2 px outline in the accent colour (reuse `accent_color()`). Finally draw the playhead line across every lane so it lines up with the key track.

Family colours, added to `style.css` as CSS classes and read back with the same helper `accent_color()` uses, or defined inline as constants next to `PATH_COLOR`:

| Family | RGB |
|---|---|
| Reveal | `0.35, 0.70, 1.00` |
| Distort | `0.60, 0.45, 0.95` |
| Image | `0.35, 0.80, 0.55` |
| Glitch | `1.00, 0.45, 0.35` |

- [ ] **Step 4: Handle input**

`install_lane_input` mirrors `install_track_input`:

- `GestureClick` press: `let lane = fx::lane_at_y(y);` then `fx::hit_test`. On a hit, select the clip, store the drag with the grab offset (`time_at_x(x) - clip.start_s`), and fire `on_clip_selected`. On a miss, clear the selection and scrub the playhead as the key track does.
- `EventControllerMotion` drag (or `GestureDrag`): for `Hit::Body`, `effects.move_clip(id, snap_time(t - grab_offset, &anchors, ..), fx::lane_at_y(y), duration_s)`; for `Hit::Start` / `Hit::End`, `effects.resize_clip` with the dragged edge snapped and the other edge held — the far edge is captured at press time so the anchor cannot drift, the same rule `og-io/src/sharpness.rs` follows for its range handles.
- Release: clear the drag and call `self.changed()` so the project saves.
- A `Delete` key controller on the widget removes the selected clip.

`anchors` is the camera key times, the other clips' edges, `0.0`, `duration_s` and the playhead.

- [ ] **Step 5: Expose the API**

```rust
    pub fn effects(&self) -> EffectTrack;
    pub fn set_effects(&self, effects: EffectTrack);
    pub fn selected_clip(&self) -> Option<u32>;
    pub fn connect_clip_selected(&self, f: impl Fn(Option<u32>) + 'static);
    /// What is running at the playhead right now.
    pub fn active_effects(&self) -> Vec<og_viewer::Active> {
        self.imp().effects.borrow().active_at(self.playhead())
    }
```

`set_track` and the length spin button must also call `effects.clamp_to_duration(duration_s)` so shortening the timeline pulls clips in.

- [ ] **Step 6: Push effects on every playhead move**

Wherever the timeline already drives the camera (`seek`, `advance`, `step_key`), also emit the active effect list through a new callback:

```rust
    pub fn connect_effects_changed(&self, f: impl Fn(Vec<og_viewer::Active>) + 'static);
```

fired from a single private `fn push_effects(&self)` called at the end of `seek`, `advance`, `changed` and `set_effects` — one place, so scrubbing, playing and editing all update the viewport.

- [ ] **Step 7: Verify**

Run: `cargo test -p opengaussian` and `cargo clippy -p opengaussian --all-targets`
Expected: PASS, no warnings.

- [ ] **Step 8: Commit**

```bash
git add apps/opengaussian/src/timeline.rs apps/opengaussian/src/style.css
git commit -m "feat(timeline): draw and drag effect clips"
```

---

### Task 9: Effect library popover

**Files:**
- Create: `apps/opengaussian/src/timeline/library.rs`
- Modify: `apps/opengaussian/src/timeline.rs`
- Test: in-file test for the placement helper

**Interfaces:**
- Consumes: `Effect::CATALOGUE`, `Family`, `EffectTrack::free_lane` from Task 1; `Timeline::{playhead, effects, set_effects}` from Task 8.
- Produces: `library::present(&Timeline, &impl IsA<gtk::Widget>)`, `library::placement(&EffectTrack, playhead, duration_s) -> Option<(f32, f32, u8)>`.

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use og_viewer::effects::{Ease, Effect, EffectClip, EffectTrack, LANES};

    #[test]
    fn a_new_clip_lands_at_the_playhead_with_the_default_length() {
        let track = EffectTrack::default();
        let (start, end, lane) = placement(&track, 2.0, 10.0).unwrap();
        assert!((start - 2.0).abs() < 1e-6);
        assert!((end - (2.0 + DEFAULT_CLIP_S)).abs() < 1e-6);
        assert_eq!(lane, 0);
    }

    #[test]
    fn a_clip_at_the_very_end_is_pulled_back_onto_the_timeline() {
        let track = EffectTrack::default();
        let (start, end, _) = placement(&track, 9.9, 10.0).unwrap();
        assert!(end <= 10.0 + 1e-6);
        assert!(start < end);
    }

    #[test]
    fn a_busy_lane_pushes_the_clip_down() {
        let mut track = EffectTrack::default();
        track.add(EffectClip {
            id: 0,
            lane: 0,
            start_s: 1.5,
            end_s: 4.0,
            ease: Ease::Linear,
            effect: Effect::default_for("Grain").unwrap(),
        });
        assert_eq!(placement(&track, 2.0, 10.0).unwrap().2, 1);
    }

    #[test]
    fn with_every_lane_busy_there_is_no_room() {
        let mut track = EffectTrack::default();
        for lane in 0..LANES {
            track.add(EffectClip {
                id: 0,
                lane,
                start_s: 0.0,
                end_s: 10.0,
                ease: Ease::Linear,
                effect: Effect::default_for("Grain").unwrap(),
            });
        }
        assert_eq!(placement(&track, 2.0, 10.0), None);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p opengaussian timeline::library`
Expected: FAIL — module not found.

- [ ] **Step 3: Write the implementation**

```rust
pub const DEFAULT_CLIP_S: f32 = 1.5;

/// Where a freshly added clip goes: at the playhead, pulled back onto the
/// timeline if it would overhang, on the first lane with room.
pub fn placement(track: &EffectTrack, playhead: f32, duration_s: f32) -> Option<(f32, f32, u8)> {
    let len = DEFAULT_CLIP_S.min(duration_s).max(MIN_CLIP_S);
    let start = playhead.clamp(0.0, (duration_s - len).max(0.0));
    let end = start + len;
    track.free_lane(start, end).map(|lane| (start, end, lane))
}
```

`present` builds a `gtk::Popover` pointing at the button, containing a `gtk::Box` with one `adw::PreferencesGroup`-style section per `Family`, each holding a `gtk::ListBox` of the family's effects (name plus a one-line description). Activating a row:

1. Calls `placement`; when it returns `None`, shows a `adw::Toast`-free inline `gtk::Label` inside the popover reading "Every lane is busy here — move the playhead or shorten a clip." and returns.
2. Otherwise adds the clip with `Ease::InOut`, selects it, closes the popover and opens the inspector for it.

Descriptions, one per effect, shown as the row subtitle:

| Effect | Subtitle |
|---|---|
| Dissolve | Wipes the splats away along a sphere, box or plane |
| Scale Build | Grows the splats in from dust |
| Crop Sweep | Sweeps a visible slab along an axis |
| Noise Displace | Shakes each splat by a drifting noise field |
| Wave | Rolls a sine wave through the scene |
| Explode | Throws the splats outward from the centre |
| Point Cloud | Shrinks the splats until the scene reads as points |
| Fade | Fades the picture to or from a colour |
| Vignette | Darkens the corners |
| Light Leak | Slides a soft band of colour across the frame |
| Grain | Adds film grain |
| RGB Split | Pulls the colour channels apart |
| Block Glitch | Tears rows of the picture sideways |

- [ ] **Step 4: Run tests**

Run: `cargo test -p opengaussian timeline::library`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/timeline/library.rs apps/opengaussian/src/timeline.rs
git commit -m "feat(timeline): pick effects from a library popover"
```

---

### Task 10: Effect inspector popover

**Files:**
- Create: `apps/opengaussian/src/effect_inspector.rs`
- Modify: `apps/opengaussian/src/main.rs` (add `mod effect_inspector;`)
- Modify: `apps/opengaussian/src/timeline.rs` (open it on selection)
- Test: in-file test for the parameter descriptors

**Interfaces:**
- Consumes: `Effect`, `Ease`, `EffectClip` from Task 1.
- Produces: `effect_inspector::present(&Timeline, clip_id, &gtk::Widget)`, `effect_inspector::params(&Effect) -> Vec<Param>`, `Param`, `ParamKind`, `effect_inspector::set_param(&mut Effect, key: &str, value: ParamValue)`.

Building 13 bespoke popovers would be 13 places to keep in sync. Instead each effect describes its parameters, and one generic builder turns descriptors into widgets.

```rust
pub enum ParamKind {
    /// min, max, step
    Scalar(f32, f32, f32),
    /// option labels, in the order the effect's enum declares them
    Choice(&'static [&'static str]),
    Color,
    Point,
}

pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: ParamKind,
}

pub enum ParamValue {
    Scalar(f32),
    Choice(usize),
    Color([f32; 3]),
    Point([f32; 3]),
}
```

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use og_viewer::effects::Effect;

    #[test]
    fn every_effect_describes_its_parameters() {
        for effect in Effect::CATALOGUE {
            let params = params(&effect);
            assert!(!params.is_empty(), "{} has no parameters", effect.name());
            let mut keys: Vec<&str> = params.iter().map(|p| p.key).collect();
            keys.sort_unstable();
            let before = keys.len();
            keys.dedup();
            assert_eq!(keys.len(), before, "{} repeats a key", effect.name());
        }
    }

    #[test]
    fn setting_a_scalar_reaches_the_effect() {
        let mut effect = Effect::default_for("Vignette").unwrap();
        set_param(&mut effect, "amount", ParamValue::Scalar(0.25));
        match effect {
            Effect::Vignette { amount, .. } => assert!((amount - 0.25).abs() < 1e-6),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn setting_a_choice_reaches_the_effect() {
        let mut effect = Effect::default_for("Dissolve").unwrap();
        set_param(&mut effect, "shape", ParamValue::Choice(2));
        match effect {
            Effect::Dissolve { shape, .. } => assert_eq!(shape, og_viewer::effects::Shape::Plane),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn an_unknown_key_is_ignored_rather_than_panicking() {
        let mut effect = Effect::default_for("Grain").unwrap();
        let before = effect;
        set_param(&mut effect, "nonsense", ParamValue::Scalar(1.0));
        assert_eq!(effect, before);
    }

    #[test]
    fn every_described_key_can_be_set() {
        for effect in Effect::CATALOGUE {
            for param in params(&effect) {
                let mut e = effect;
                let value = match param.kind {
                    ParamKind::Scalar(min, ..) => ParamValue::Scalar(min),
                    ParamKind::Choice(_) => ParamValue::Choice(0),
                    ParamKind::Color => ParamValue::Color([0.25, 0.5, 0.75]),
                    ParamKind::Point => ParamValue::Point([1.0, 2.0, 3.0]),
                };
                set_param(&mut e, param.key, value);
                assert_ne!(
                    format!("{e:?}"),
                    String::new(),
                    "{} / {} did not survive a set",
                    effect.name(),
                    param.key
                );
            }
        }
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p opengaussian effect_inspector`
Expected: FAIL — module not found.

- [ ] **Step 3: Write the descriptors**

`params` matches on the effect and returns its list. Ranges:

| Effect | Params (key, label, kind) |
|---|---|
| Dissolve | `shape` "Shape" Choice[Sphere, Box, Plane]; `origin` "From" Choice[Scene centre, Camera, Custom point]; `direction` "Direction" Choice[In, Out]; `softness` "Softness" Scalar(0, 1, 0.01); `noise` "Noise" Scalar(0, 1, 0.01) |
| Scale Build | `spread` "Spread" Scalar(0, 2, 0.01); `delay` "Stagger" Scalar(0, 0.95, 0.01) |
| Crop Sweep | `axis` "Axis" Choice[X, Y, Z]; `width` "Width" Scalar(0.05, 2, 0.01); `feather` "Feather" Scalar(0, 1, 0.01) |
| Noise Displace | `amplitude` "Amount" Scalar(0, 1, 0.01); `frequency` "Detail" Scalar(0.1, 10, 0.1); `speed` "Speed" Scalar(0, 5, 0.1) |
| Wave | `axis` "Axis" Choice[X, Y, Z]; `amplitude` "Amount" Scalar(0, 1, 0.01); `wavelength` "Wavelength" Scalar(0.05, 5, 0.05); `speed` "Speed" Scalar(0, 5, 0.1) |
| Explode | `distance` "Distance" Scalar(0, 3, 0.05); `falloff` "Falloff" Scalar(0, 1, 0.01) |
| Point Cloud | `size` "Point size" Scalar(0.01, 1, 0.01); `opacity_boost` "Opacity" Scalar(0, 1, 0.01) |
| Fade | `color` "Colour" Color; `direction` "Direction" Choice[In, Out] |
| Vignette | `amount` "Amount" Scalar(0, 1, 0.01); `radius` "Radius" Scalar(0.05, 1, 0.01); `softness` "Softness" Scalar(0.01, 1, 0.01) |
| Light Leak | `color` "Colour" Color; `angle` "Angle" Scalar(0, 1, 0.01); `softness` "Softness" Scalar(0.01, 1, 0.01); `drift` "Drift" Scalar(0, 5, 0.1) |
| Grain | `amount` "Amount" Scalar(0, 1, 0.01); `size` "Size" Scalar(0.25, 4, 0.05) |
| RGB Split | `offset` "Offset" Scalar(0, 40, 0.5); `angle` "Angle" Scalar(0, 1, 0.01) |
| Block Glitch | `block` "Block size" Scalar(2, 200, 1); `jitter` "Jitter" Scalar(0, 1, 0.01); `chance` "Amount" Scalar(0, 1, 0.01) |

`Dissolve`'s `origin` additionally exposes `origin_point` "Point" `ParamKind::Point`, listed only when the current origin is `Custom`.

`set_param` matches on `(effect, key)` and writes the field, mapping `Choice(i)` through the same order the labels use. Unknown keys and mismatched value kinds leave the effect untouched.

- [ ] **Step 4: Build the popover**

`present(timeline, clip_id, anchor)` reads the clip, builds a `gtk::Popover` anchored on the lane area at the clip's position containing:

- a bold title row with the effect name and its family as a dim subtitle,
- one row per `Param` — `gtk::Scale` for `Scalar` (with `set_draw_value(true)` and `set_digits(2)`), `gtk::DropDown` for `Choice`, `gtk::ColorDialogButton` for `Color`, three `gtk::SpinButton`s for `Point`,
- an "Ease" `gtk::DropDown` over `Ease::ALL` using `Ease::label`,
- a destructive "Remove" button.

Every widget change calls `set_param` on a copy of the effect, writes it back through `timeline.update_clip(id, effect)` (a small setter added to `Timeline` that also fires `changed()` and `push_effects()`), so the viewport updates as the slider moves.

- [ ] **Step 5: Run tests**

Run: `cargo test -p opengaussian` and `cargo clippy -p opengaussian --all-targets`
Expected: PASS, no warnings.

- [ ] **Step 6: Commit**

```bash
git add apps/opengaussian/src/effect_inspector.rs apps/opengaussian/src/main.rs apps/opengaussian/src/timeline.rs
git commit -m "feat(effects): tune a clip in an inspector popover"
```

---

### Task 11: Bake effects into the render

**Files:**
- Modify: `apps/opengaussian/src/render_job.rs`
- Modify: `apps/opengaussian/src/viewer_window.rs` (pass the effect track to `present`)
- Test: in-file test in `render_job.rs`

**Interfaces:**
- Consumes: `EffectTrack::active_at` from Task 1, `Viewport::render_frame` from Task 6.
- Produces: `render_job::present(&Window, CameraTrack, EffectTrack)`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn every_frame_gets_the_effects_running_at_its_own_time() {
    use og_viewer::effects::{Ease, Effect, EffectClip, EffectTrack};
    let mut effects = EffectTrack::default();
    effects.add(EffectClip {
        id: 0,
        lane: 0,
        start_s: 0.0,
        end_s: 1.0,
        ease: Ease::Linear,
        effect: Effect::default_for("Vignette").unwrap(),
    });
    // 30 fps: frame 0 at t=0, frame 15 at t=0.5, frame 45 past the clip.
    assert_eq!(effects_for_frame(&effects, 0, 30).len(), 1);
    assert!((effects_for_frame(&effects, 15, 30)[0].progress - 0.5).abs() < 1e-6);
    assert!(effects_for_frame(&effects, 45, 30).is_empty());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p opengaussian render_job`
Expected: FAIL — `effects_for_frame` not found.

- [ ] **Step 3: Write the implementation**

```rust
fn effects_for_frame(effects: &EffectTrack, index: u32, fps: u32) -> Vec<Active> {
    effects.active_at(index as f32 / fps.max(1) as f32)
}
```

Thread an `EffectTrack` through `present`, `debug_render` and `run` beside the existing `CameraTrack`, and in the frame loop:

```rust
                let effects = effects_for_frame(&effects, index, settings.fps);
                match viewport
                    .render_frame(rig, effects, settings.width, settings.height)
                    .await
```

In `viewer_window.rs`, the `connect_render` closure passes `timeline.effects()` alongside `timeline.track()`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p opengaussian`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/render_job.rs apps/opengaussian/src/viewer_window.rs
git commit -m "feat(render): bake timeline effects into exported frames"
```

---

### Task 12: Wire, persist and check it end to end

**Files:**
- Modify: `apps/opengaussian/src/viewer_window.rs`
- Modify: `apps/opengaussian/src/window.rs` (wherever `camera_state()` / `save_camera_state()` live)
- Modify: `README.md`
- Test: manual run

**Interfaces:**
- Consumes: everything above.
- Produces: effects loaded on open, saved on change, pushed to the viewport as the playhead moves.

- [ ] **Step 1: Load and save**

In `timeline_bottom_bar`, after `timeline.set_track(win.camera_state().track);` add:

```rust
    timeline.set_effects(win.camera_state().effects);

    timeline.connect_effects_changed(clone!(
        #[weak]
        win,
        move |active| win.viewport().set_effects(active)
    ));
```

and in `save_camera_state` (in `window.rs`), write `effects: timeline.effects()` into the `CameraState` it serialises, next to `track` and `grade`.

- [ ] **Step 2: Feed the scene bounds**

Find where the window calls `viewport.frame_scene(up, center, extent)` after a project loads and confirm `set_scene_bounds` is called from inside `frame_scene` (Task 6). If some path sets splats without framing, call `set_scene_bounds` there too.

- [ ] **Step 3: Verify by hand**

Run: `cargo run -p opengaussian`

Then, with a trained project open in the 3D view:

1. Open the timeline bar, add two camera keys.
2. Add Effect → Dissolve. Confirm a blue clip appears on lane 0 at the playhead.
3. Scrub across the clip. The splats must wipe away and back — with playback stopped.
4. Click the clip, drag Softness. The viewport must update as the slider moves.
5. Drag the clip's right edge left. It must shorten, snap to the nearby camera key, and never invert.
6. Add Effect → Light Leak. It must land on lane 1 and both effects must show at once.
7. Render Video… a 2-second clip and confirm the effects are in the file.
8. Close and reopen the project; both clips must come back where they were.
9. Delete both clips, scrub the whole timeline and confirm the view is exactly what it was before this feature.

- [ ] **Step 4: Document**

Add a paragraph to `README.md` next to the existing timeline/render description: effects live on lanes under the camera keys, are added from Add Effect…, tuned by clicking a clip, and are baked into rendered video.

- [ ] **Step 5: Full check**

Run: `cargo fmt --all`, `cargo clippy --workspace --all-targets`, `cargo test --workspace`
Expected: clean, all PASS.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat(effects): wire timeline effects into the project"
```
