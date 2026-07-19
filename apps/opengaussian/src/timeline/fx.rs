//! Geometry for the effect lanes: what sits under the pointer, where a dragged
//! edge snaps, and which lane a y position belongs to. Kept apart from the
//! widget so it can be tested without a display.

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

impl Hit {
    pub fn id(self) -> u32 {
        match self {
            Self::Body(id) | Self::Start(id) | Self::End(id) => id,
        }
    }
}

/// Which clip on `lane` sits under `x`, and whether the pointer is on an edge.
/// Edges only win when the clip is wide enough to have a body between them.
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
    let distance = |a: f32| (super::x_at_time(a, width, duration_s) - x).abs();
    anchors
        .iter()
        .copied()
        .filter(|a| distance(*a) <= SNAP_PX)
        .min_by(|a, b| distance(*a).total_cmp(&distance(*b)))
        .unwrap_or(time_s)
}

/// Which lane a pointer at `y` is over, clamped to the lanes that exist.
pub fn lane_at_y(y: f64) -> u8 {
    let lane = (y / f64::from(LANE_HEIGHT)).floor();
    lane.clamp(0.0, f64::from(LANES - 1)) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use og_viewer::effects::{Ease, Effect, EffectClip, EffectTrack};

    const WIDTH: f64 = 600.0;
    const DURATION: f32 = 6.0;

    fn clip(lane: u8, start: f32, end: f32, name: &str) -> EffectClip {
        EffectClip {
            id: 0,
            lane,
            start_s: start,
            end_s: end,
            ease: Ease::Linear,
            effect: Effect::default_for(name).expect("catalogue"),
        }
    }

    fn track() -> (EffectTrack, u32) {
        let mut t = EffectTrack::default();
        let id = t.add(clip(0, 1.0, 3.0, "Dissolve"));
        (t, id)
    }

    #[test]
    fn clicking_the_middle_of_a_clip_grabs_the_body() {
        let (t, id) = track();
        let x = super::super::x_at_time(2.0, WIDTH, DURATION);
        assert_eq!(hit_test(&t, 0, x, WIDTH, DURATION), Some(Hit::Body(id)));
    }

    #[test]
    fn clicking_an_edge_grabs_that_edge() {
        let (t, id) = track();
        let start_x = super::super::x_at_time(1.0, WIDTH, DURATION);
        let end_x = super::super::x_at_time(3.0, WIDTH, DURATION);
        assert_eq!(
            hit_test(&t, 0, start_x + 1.0, WIDTH, DURATION),
            Some(Hit::Start(id))
        );
        assert_eq!(
            hit_test(&t, 0, end_x - 1.0, WIDTH, DURATION),
            Some(Hit::End(id))
        );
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
        let id = t.add(clip(0, 1.0, 1.1, "Grain"));
        let x = super::super::x_at_time(1.05, WIDTH, DURATION);
        assert_eq!(hit_test(&t, 0, x, WIDTH, DURATION), Some(Hit::Body(id)));
    }

    #[test]
    fn times_snap_to_nearby_anchors_only() {
        let anchors = [0.0, 2.0, 6.0];
        assert!((snap_time(2.02, &anchors, WIDTH, DURATION) - 2.0).abs() < 1e-6);
        assert!((snap_time(2.5, &anchors, WIDTH, DURATION) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn snapping_picks_the_closest_anchor() {
        let anchors = [1.98, 2.04];
        assert!((snap_time(2.02, &anchors, WIDTH, DURATION) - 2.04).abs() < 1e-6);
    }

    #[test]
    fn the_y_position_picks_a_lane_and_never_leaves_the_track() {
        assert_eq!(lane_at_y(-40.0), 0);
        assert_eq!(lane_at_y(f64::from(LANE_HEIGHT) * 1.5), 1);
        assert_eq!(lane_at_y(f64::from(LANE_HEIGHT) * 99.0), LANES - 1);
    }
}
