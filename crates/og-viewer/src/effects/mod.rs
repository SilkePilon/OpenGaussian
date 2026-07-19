//! Effect clips that run on lanes beside the camera track.
//!
//! A clip owns a time window and one [`Effect`]; sampling the track at a time
//! yields the [`Active`] effects there, each with its eased progress. Reveal and
//! distort effects are applied to the splats themselves ([`splat`]); image and
//! glitch effects ride along in the blit pass ([`image`]).

use serde::{Deserialize, Serialize};

pub mod image;
pub mod splat;

/// How many effect lanes the timeline offers. Three is what fits the bottom bar.
pub const LANES: u8 = 3;

/// Shortest clip the UI will make, so a clip can always be grabbed.
pub const MIN_CLIP_S: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ease {
    Linear,
    In,
    Out,
    InOut,
}

impl Ease {
    pub const ALL: [Self; 4] = [Self::Linear, Self::In, Self::Out, Self::InOut];

    pub fn apply(self, p: f32) -> f32 {
        let p = p.clamp(0.0, 1.0);
        match self {
            Self::Linear => p,
            Self::In => p * p,
            Self::Out => 1.0 - (1.0 - p) * (1.0 - p),
            Self::InOut => p * p * (3.0 - 2.0 * p),
        }
    }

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

    /// The axis a wave along `self` travels through.
    pub fn other(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::Z,
            Self::Z => Self::X,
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

    /// Colour used to tint a clip on the timeline.
    pub fn color(self) -> [f32; 3] {
        match self {
            Self::Reveal => [0.35, 0.70, 1.00],
            Self::Distort => [0.60, 0.45, 0.95],
            Self::Image => [0.35, 0.80, 0.55],
            Self::Glitch => [1.00, 0.45, 0.35],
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
    /// Every effect at its catalogue defaults, in the order the library lists them.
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

    /// One line for the library popover.
    pub fn description(&self) -> &'static str {
        match self {
            Self::Dissolve { .. } => "Wipes the splats away along a sphere, box or plane",
            Self::ScaleBuild { .. } => "Grows the splats in from dust",
            Self::CropSweep { .. } => "Sweeps a visible slab along an axis",
            Self::NoiseDisplace { .. } => "Shakes each splat by a drifting noise field",
            Self::Wave { .. } => "Rolls a sine wave through the scene",
            Self::Explode { .. } => "Throws the splats outward from the centre",
            Self::PointCloud { .. } => "Shrinks the splats until the scene reads as points",
            Self::Fade { .. } => "Fades the picture to or from a colour",
            Self::Vignette { .. } => "Darkens the corners",
            Self::LightLeak { .. } => "Slides a soft band of colour across the frame",
            Self::Grain { .. } => "Adds film grain",
            Self::RgbSplit { .. } => "Pulls the colour channels apart",
            Self::BlockGlitch { .. } => "Tears rows of the picture sideways",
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

    /// Whether the effect bends the splats rather than the finished picture.
    pub fn is_splat_space(&self) -> bool {
        matches!(self.family(), Family::Reveal | Family::Distort)
    }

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

    /// Moves a clip to `start_s` on `lane`, keeping its length inside the timeline.
    pub fn move_clip(&mut self, id: u32, start_s: f32, lane: u8, duration_s: f32) {
        let Some(clip) = self.get_mut(id) else { return };
        let len = clip
            .length_s()
            .max(MIN_CLIP_S)
            .min(duration_s.max(MIN_CLIP_S));
        let start = start_s.clamp(0.0, (duration_s - len).max(0.0));
        clip.start_s = start;
        clip.end_s = start + len;
        clip.lane = lane.min(LANES - 1);
        self.sort();
    }

    /// Sets both edges, keeping them ordered, at least [`MIN_CLIP_S`] apart and
    /// on the timeline.
    pub fn resize_clip(&mut self, id: u32, start_s: f32, end_s: f32, duration_s: f32) {
        let duration_s = duration_s.max(MIN_CLIP_S);
        let Some(clip) = self.get_mut(id) else { return };
        let start = start_s.clamp(0.0, duration_s);
        let end = end_s.clamp(0.0, duration_s);
        let (lo, hi) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let hi = (hi.max(lo + MIN_CLIP_S)).min(duration_s);
        let lo = (hi - MIN_CLIP_S).min(lo).max(0.0);
        clip.start_s = lo;
        clip.end_s = hi;
        self.sort();
    }

    /// Pulls every clip back inside a timeline that has been shortened.
    pub fn clamp_to_duration(&mut self, duration_s: f32) {
        let ids: Vec<u32> = self.clips.iter().map(|c| c.id).collect();
        for id in ids {
            let Some(clip) = self.get(id) else { continue };
            let (start, end) = (clip.start_s, clip.end_s);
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

    /// Every time an edit should snap to: the clips' own edges.
    pub fn edges(&self) -> Vec<f32> {
        self.clips
            .iter()
            .flat_map(|c| [c.start_s, c.end_s])
            .collect()
    }

    fn sort(&mut self) {
        self.clips.sort_by(|a, b| {
            (a.lane, a.start_s)
                .partial_cmp(&(b.lane, b.start_s))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(lane: u8, start: f32, end: f32) -> EffectClip {
        EffectClip {
            id: 0,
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
        track.add(clip(0, 2.0, 4.0));
        assert!(track.active_at(1.9).is_empty());
        assert!(track.active_at(4.1).is_empty());
        assert_eq!(track.active_at(3.0).len(), 1);
    }

    #[test]
    fn progress_runs_from_zero_to_one_across_the_clip() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 2.0, 4.0));
        assert!(track.active_at(2.0)[0].progress.abs() < 1e-6);
        assert!((track.active_at(3.0)[0].progress - 0.5).abs() < 1e-6);
        assert!((track.active_at(4.0)[0].progress - 1.0).abs() < 1e-6);
    }

    #[test]
    fn an_active_effect_carries_the_absolute_time() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 2.0, 4.0));
        assert!((track.active_at(3.25)[0].time_s - 3.25).abs() < 1e-6);
    }

    #[test]
    fn empty_and_reversed_clips_never_fire() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 2.0, 2.0));
        track.add(clip(1, 4.0, 3.0));
        for t in [0.0, 2.0, 3.0, 3.5, 4.0] {
            assert!(track.active_at(t).is_empty(), "fired at {t}");
        }
    }

    #[test]
    fn effects_come_back_in_lane_order() {
        let mut track = EffectTrack::default();
        track.add(clip(2, 0.0, 5.0));
        track.add(clip(0, 0.0, 5.0));
        track.add(clip(1, 0.0, 5.0));
        let lanes: Vec<u8> = track.active_at(1.0).iter().map(|a| a.lane).collect();
        assert_eq!(lanes, vec![0, 1, 2]);
    }

    #[test]
    fn ease_curves_hit_the_ends_and_never_go_backwards() {
        for ease in Ease::ALL {
            assert!(ease.apply(0.0).abs() < 1e-6, "{ease:?}");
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
        let a = track.add(clip(0, 0.0, 1.0));
        let b = track.add(clip(0, 2.0, 3.0));
        assert_ne!(a, b);
        assert!(track.remove(a));
        assert!(!track.remove(a));
        assert_eq!(track.clips().len(), 1);
        assert_eq!(track.clips()[0].id, b);
    }

    #[test]
    fn moving_a_clip_keeps_its_length_and_the_sort() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0.0, 1.0));
        track.add(clip(0, 2.0, 3.0));
        track.move_clip(a, 4.0, 1, 10.0);
        let moved = track.get(a).unwrap();
        assert!((moved.start_s - 4.0).abs() < 1e-6);
        assert!((moved.end_s - 5.0).abs() < 1e-6);
        assert_eq!(moved.lane, 1);
        assert!(
            track
                .clips()
                .windows(2)
                .all(|w| (w[0].lane, w[0].start_s) <= (w[1].lane, w[1].start_s))
        );
    }

    #[test]
    fn a_clip_cannot_leave_the_timeline_or_invert() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 0.0, 2.0));
        track.move_clip(a, 9.5, 0, 10.0);
        assert!((track.get(a).unwrap().end_s - 10.0).abs() < 1e-6);
        track.move_clip(a, -3.0, 0, 10.0);
        assert!(track.get(a).unwrap().start_s.abs() < 1e-6);
        track.resize_clip(a, 5.0, 4.0, 10.0);
        let c = track.get(a).unwrap();
        assert!(c.end_s > c.start_s, "{c:?}");
    }

    #[test]
    fn shortening_the_timeline_pulls_clips_in() {
        let mut track = EffectTrack::default();
        let a = track.add(clip(0, 4.0, 8.0));
        track.clamp_to_duration(6.0);
        let c = track.get(a).unwrap();
        assert!(
            c.end_s <= 6.0 && c.start_s >= 0.0 && c.end_s > c.start_s,
            "{c:?}"
        );
    }

    #[test]
    fn a_new_clip_takes_the_first_free_lane() {
        let mut track = EffectTrack::default();
        assert_eq!(track.free_lane(1.0, 2.0), Some(0));
        track.add(clip(0, 0.0, 5.0));
        assert_eq!(track.free_lane(1.0, 2.0), Some(1));
        assert_eq!(track.free_lane(6.0, 7.0), Some(0));
    }

    #[test]
    fn every_effect_knows_where_it_runs() {
        assert!(Effect::default_for("Dissolve").unwrap().is_splat_space());
        assert!(!Effect::default_for("Vignette").unwrap().is_splat_space());
        assert_eq!(Effect::default_for("Nope"), None);
        for effect in Effect::CATALOGUE {
            assert!(!effect.description().is_empty(), "{}", effect.name());
        }
    }

    #[test]
    fn a_track_round_trips_through_json() {
        let mut track = EffectTrack::default();
        track.add(clip(0, 1.0, 2.0));
        track.add(EffectClip {
            effect: Effect::default_for("Dissolve").unwrap(),
            ease: Ease::InOut,
            ..clip(1, 3.0, 4.0)
        });
        let json = serde_json::to_string(&track).unwrap();
        let back: EffectTrack = serde_json::from_str(&json).unwrap();
        assert_eq!(back, track);

        let mut reloaded = back;
        let next = reloaded.add(clip(0, 0.0, 1.0));
        assert!(next > track.clips().iter().map(|c| c.id).max().unwrap());
    }
}
