use crate::CameraRig;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::path::Path;

const MIN_DISTANCE: f32 = 0.01;

const EASE_SECONDS: f32 = 0.5;

pub const DEFAULT_FPS: u32 = 30;
pub const DEFAULT_DURATION_S: f32 = 6.0;
pub const DEFAULT_SMOOTHNESS: f32 = 1.0;

fn merge_window(fps: u32) -> f32 {
    0.5 / fps.max(1) as f32
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub time_s: f32,
    pub rig: CameraRig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraTrack {
    keys: Vec<Keyframe>,
    pub duration_s: f32,
    pub fps: u32,
    pub smoothness: f32,
}

impl Default for CameraTrack {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            duration_s: DEFAULT_DURATION_S,
            fps: DEFAULT_FPS,
            smoothness: DEFAULT_SMOOTHNESS,
        }
    }
}

impl CameraTrack {
    pub fn keys(&self) -> &[Keyframe] {
        &self.keys
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn frame_count(&self) -> u32 {
        (self.duration_s.max(0.0) * self.fps.max(1) as f32).round() as u32
    }

    pub fn set_key(&mut self, time_s: f32, rig: CameraRig) -> usize {
        let time_s = time_s.clamp(0.0, self.duration_s.max(0.0));
        let window = merge_window(self.fps);
        if let Some(existing) = self.index_near(time_s, window) {
            self.keys[existing] = Keyframe { time_s, rig };
            return existing;
        }
        let at = self.keys.partition_point(|k| k.time_s < time_s);
        self.keys.insert(at, Keyframe { time_s, rig });
        at
    }

    pub fn remove_key_at(&mut self, time_s: f32) -> bool {
        match self.index_near(time_s, merge_window(self.fps)) {
            Some(i) => {
                self.keys.remove(i);
                true
            }
            None => false,
        }
    }

    pub fn move_key(&mut self, index: usize, time_s: f32) -> Option<usize> {
        if index >= self.keys.len() {
            return None;
        }
        let rig = self.keys[index].rig;
        self.keys.remove(index);
        let time_s = time_s.clamp(0.0, self.duration_s.max(0.0));
        let at = self.keys.partition_point(|k| k.time_s < time_s);
        self.keys.insert(at, Keyframe { time_s, rig });
        Some(at)
    }

    pub fn index_near(&self, time_s: f32, window: f32) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, key) in self.keys.iter().enumerate() {
            let d = (key.time_s - time_s).abs();
            if d <= window && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }

    pub fn sample(&self, time_s: f32) -> Option<CameraRig> {
        self.sample_raw(ease_time(time_s, self.duration_s))
    }

    pub fn sample_raw(&self, time_s: f32) -> Option<CameraRig> {
        let first = self.keys.first()?;
        let last = self.keys.last().expect("non-empty");
        if self.keys.len() == 1 || time_s <= first.time_s {
            return Some(first.rig);
        }
        if time_s >= last.time_s {
            return Some(last.rig);
        }

        let channels = self.channels();
        let seg = self.keys.partition_point(|k| k.time_s <= time_s) - 1;
        let (t0, t1) = (self.keys[seg].time_s, self.keys[seg + 1].time_s);
        let span = t1 - t0;
        let u = if span > f32::EPSILON {
            (time_s - t0) / span
        } else {
            0.0
        };

        let pick = |i: isize| -> [f32; CHANNELS] {
            let i = i.clamp(0, channels.len() as isize - 1) as usize;
            channels[i]
        };
        let (p0, p1, p2, p3) = (
            pick(seg as isize - 1),
            pick(seg as isize),
            pick(seg as isize + 1),
            pick(seg as isize + 2),
        );

        let smoothness = self.smoothness.clamp(0.0, 1.0);
        let mut out = [0.0f32; CHANNELS];
        for c in 0..CHANNELS {
            let linear = p1[c] + (p2[c] - p1[c]) * u;
            let spline = catmull_rom(p0[c], p1[c], p2[c], p3[c], u);
            out[c] = linear + (spline - linear) * smoothness;
        }

        let up = if u < 0.5 {
            self.keys[seg].rig.up
        } else {
            self.keys[seg + 1].rig.up
        };
        Some(rig_from_channels(out, up))
    }

    fn channels(&self) -> Vec<[f32; CHANNELS]> {
        let mut out: Vec<[f32; CHANNELS]> = Vec::with_capacity(self.keys.len());
        let mut yaw_offset = 0.0f32;
        let mut previous_yaw = self.keys.first().map_or(0.0, |k| k.rig.yaw);
        for key in &self.keys {
            let yaw = key.rig.yaw;
            let mut delta = yaw - previous_yaw;
            while delta > std::f32::consts::PI {
                delta -= std::f32::consts::TAU;
            }
            while delta < -std::f32::consts::PI {
                delta += std::f32::consts::TAU;
            }
            yaw_offset += delta - (yaw - previous_yaw);
            previous_yaw = yaw;
            out.push(channels_from_rig(key.rig, yaw_offset));
        }
        out
    }
}

const CHANNELS: usize = 7;

fn channels_from_rig(rig: CameraRig, yaw_offset: f32) -> [f32; CHANNELS] {
    [
        rig.target.x,
        rig.target.y,
        rig.target.z,
        rig.distance.max(MIN_DISTANCE).ln(),
        rig.yaw + yaw_offset,
        rig.pitch,
        rig.fov_y as f32,
    ]
}

fn rig_from_channels(c: [f32; CHANNELS], up: Vec3) -> CameraRig {
    CameraRig {
        target: Vec3::new(c[0], c[1], c[2]),
        distance: c[3].exp().max(MIN_DISTANCE),
        yaw: c[4],
        pitch: c[5],
        fov_y: f64::from(c[6]),
        up,
    }
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let (u2, u3) = (u * u, u * u * u);
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

fn ease_time(t: f32, duration: f32) -> f32 {
    if duration <= 0.0 || !t.is_finite() {
        return t;
    }
    let t = t.clamp(0.0, duration);
    let e = EASE_SECONDS.min(duration * 0.25);
    if e <= 0.0 {
        return t;
    }
    let travelled = if t < e {
        t * t / (2.0 * e)
    } else if t < duration - e {
        e / 2.0 + (t - e)
    } else {
        let remaining = duration - t;
        duration - e - remaining * remaining / (2.0 * e)
    };
    travelled * duration / (duration - e)
}

pub const PATH_COLOR: [f32; 3] = [0.35, 0.70, 1.00];
pub const KEY_COLOR: [f32; 3] = [1.00, 0.76, 0.20];

const PATH_SAMPLES_PER_SECOND: f32 = 20.0;
const MAX_PATH_SAMPLES: usize = 600;

impl CameraTrack {
    pub fn overlay_lines(&self, aspect: f32) -> Vec<crate::PointVertex> {
        if self.keys.len() < 2 {
            return self
                .keys
                .iter()
                .flat_map(|k| key_marker(k.rig, aspect))
                .collect();
        }
        let samples = ((self.duration_s * PATH_SAMPLES_PER_SECOND).ceil() as usize)
            .clamp(2, MAX_PATH_SAMPLES);
        let mut positions = Vec::with_capacity(samples);
        for i in 0..samples {
            let t = self.duration_s * i as f32 / (samples - 1) as f32;
            if let Some(rig) = self.sample_raw(t) {
                positions.push(rig.to_camera(aspect).position);
            }
        }
        let mut out = Vec::with_capacity(positions.len() * 2 + self.keys.len() * 32);
        for pair in positions.windows(2) {
            out.push(crate::PointVertex {
                pos: pair[0].to_array(),
                color: PATH_COLOR,
            });
            out.push(crate::PointVertex {
                pos: pair[1].to_array(),
                color: PATH_COLOR,
            });
        }
        for key in &self.keys {
            out.extend(key_marker(key.rig, aspect));
        }
        out
    }
}

fn key_marker(rig: CameraRig, aspect: f32) -> Vec<crate::PointVertex> {
    let cam = rig.to_camera(aspect);
    let scale = (rig.distance * 0.08).clamp(0.02, 1.0);
    crate::frustum_lines(cam.position, cam.rotation, cam.fov_x, cam.fov_y, scale)
        .verts
        .into_iter()
        .map(|pos| crate::PointVertex {
            pos,
            color: KEY_COLOR,
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    #[serde(default)]
    pub track: CameraTrack,
    #[serde(default)]
    pub grade: crate::grade::Grade,
    #[serde(default)]
    pub effects: crate::effects::EffectTrack,
}

impl CameraState {
    pub fn load(path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str(&text) {
            Ok(state) => state,
            Err(e) => {
                tracing::warn!("ignoring unreadable camera state {}: {e}", path.display());
                Self::default()
            }
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn rig_at(yaw: f32, distance: f32) -> CameraRig {
        CameraRig {
            yaw,
            distance,
            ..Default::default()
        }
    }

    fn track_with(keys: &[(f32, CameraRig)]) -> CameraTrack {
        let mut track = CameraTrack::default();
        for (t, rig) in keys {
            track.set_key(*t, *rig);
        }
        track
    }

    #[test]
    fn an_empty_track_samples_to_nothing() {
        assert!(CameraTrack::default().sample(0.0).is_none());
    }

    #[test]
    fn a_single_key_holds_for_the_whole_track() {
        let track = track_with(&[(2.0, rig_at(1.0, 3.0))]);
        for t in [0.0, 2.0, 6.0] {
            let rig = track.sample(t).expect("one key");
            assert!((rig.yaw - 1.0).abs() < EPS);
            assert!((rig.distance - 3.0).abs() < EPS);
        }
    }

    #[test]
    fn sampling_outside_the_keys_clamps_to_the_ends() {
        let track = track_with(&[(1.0, rig_at(0.0, 2.0)), (3.0, rig_at(1.0, 4.0))]);
        assert!((track.sample_raw(0.0).expect("keys").distance - 2.0).abs() < EPS);
        assert!((track.sample_raw(9.0).expect("keys").distance - 4.0).abs() < EPS);
    }

    #[test]
    fn two_keys_at_zero_smoothness_are_a_plain_lerp() {
        let mut track = track_with(&[(0.0, rig_at(0.0, 2.0)), (4.0, rig_at(1.0, 2.0))]);
        track.smoothness = 0.0;
        let mid = track.sample_raw(2.0).expect("keys");
        assert!((mid.yaw - 0.5).abs() < EPS, "yaw = {}", mid.yaw);
    }

    #[test]
    fn distance_interpolates_in_log_space() {
        let mut track = track_with(&[(0.0, rig_at(0.0, 1.0)), (4.0, rig_at(0.0, 100.0))]);
        track.smoothness = 0.0;
        let mid = track.sample_raw(2.0).expect("keys").distance;
        assert!(
            (mid - 10.0).abs() < 0.01,
            "midpoint of 1..100 should be 10, got {mid}"
        );
    }

    #[test]
    fn yaw_takes_the_short_way_around() {
        let mut track = track_with(&[
            (0.0, rig_at(350f32.to_radians(), 5.0)),
            (2.0, rig_at(10f32.to_radians(), 5.0)),
        ]);
        track.smoothness = 0.0;
        let mid = track.sample_raw(1.0).expect("keys").yaw;
        let normalized = mid.rem_euclid(std::f32::consts::TAU);
        let from_zero = normalized.min(std::f32::consts::TAU - normalized);
        assert!(
            from_zero < 1f32.to_radians(),
            "midpoint {} deg is not near 0/360",
            mid.to_degrees()
        );
    }

    #[test]
    fn a_spline_stays_within_a_sane_range() {
        let track = track_with(&[
            (0.0, rig_at(0.0, 5.0)),
            (1.0, rig_at(1.0, 5.0)),
            (2.0, rig_at(0.0, 5.0)),
            (3.0, rig_at(1.0, 5.0)),
        ]);
        for i in 0..=300 {
            let rig = track.sample(i as f32 * 0.01).expect("keys");
            assert!(rig.distance >= MIN_DISTANCE, "distance {}", rig.distance);
            assert!(rig.yaw.is_finite() && rig.yaw > -1.0 && rig.yaw < 2.0);
        }
    }

    #[test]
    fn keys_stay_sorted_through_editing() {
        let mut track = CameraTrack::default();
        track.set_key(3.0, rig_at(3.0, 5.0));
        track.set_key(1.0, rig_at(1.0, 5.0));
        track.set_key(2.0, rig_at(2.0, 5.0));
        let times: Vec<f32> = track.keys().iter().map(|k| k.time_s).collect();
        assert_eq!(times, vec![1.0, 2.0, 3.0]);

        assert_eq!(track.move_key(0, 5.0), Some(2));
        let times: Vec<f32> = track.keys().iter().map(|k| k.time_s).collect();
        assert_eq!(times, vec![2.0, 3.0, 5.0]);
        assert_eq!(track.move_key(9, 0.0), None);
    }

    #[test]
    fn keying_the_same_frame_twice_replaces_instead_of_stacking() {
        let mut track = CameraTrack::default();
        track.set_key(1.0, rig_at(1.0, 5.0));
        track.set_key(1.0 + 0.4 / DEFAULT_FPS as f32, rig_at(2.0, 5.0));
        assert_eq!(track.keys().len(), 1);
        assert!((track.keys()[0].rig.yaw - 2.0).abs() < EPS);

        assert!(track.remove_key_at(1.0));
        assert!(!track.remove_key_at(1.0));
        assert!(track.is_empty());
    }

    #[test]
    fn keys_cannot_land_outside_the_track() {
        let mut track = CameraTrack {
            duration_s: 4.0,
            ..Default::default()
        };
        track.set_key(-2.0, rig_at(0.0, 5.0));
        track.set_key(90.0, rig_at(0.0, 5.0));
        let times: Vec<f32> = track.keys().iter().map(|k| k.time_s).collect();
        assert_eq!(times, vec![0.0, 4.0]);
    }

    #[test]
    fn frame_count_follows_duration_and_fps() {
        let mut track = CameraTrack {
            duration_s: 6.0,
            fps: 30,
            ..Default::default()
        };
        assert_eq!(track.frame_count(), 180);
        track.fps = 24;
        track.duration_s = 2.5;
        assert_eq!(track.frame_count(), 60);
    }

    #[test]
    fn the_ease_is_monotonic_and_keeps_both_ends() {
        let duration = 6.0;
        assert!(ease_time(0.0, duration).abs() < EPS);
        assert!((ease_time(duration, duration) - duration).abs() < EPS);
        let mut previous = -1.0;
        for i in 0..=600 {
            let t = i as f32 * 0.01;
            let eased = ease_time(t, duration);
            assert!(eased >= previous - EPS, "went backwards at t={t}");
            assert!(
                (0.0..=duration + EPS).contains(&eased),
                "out of range at {t}"
            );
            previous = eased;
        }
    }

    #[test]
    fn the_ease_starts_slower_than_it_runs() {
        let duration = 6.0;
        let start = ease_time(0.25, duration) - ease_time(0.0, duration);
        let middle = ease_time(3.25, duration) - ease_time(3.0, duration);
        assert!(
            start < middle,
            "start {start} should be slower than {middle}"
        );
    }

    #[test]
    fn a_very_short_track_still_eases() {
        let eased = ease_time(0.1, 0.2);
        assert!(eased.is_finite() && (0.0..=0.2).contains(&eased), "{eased}");
    }

    #[test]
    fn the_overlay_draws_a_path_and_a_marker_per_key() {
        let track = track_with(&[(0.0, rig_at(0.0, 5.0)), (2.0, rig_at(1.0, 4.0))]);
        let lines = track.overlay_lines(1.0);
        assert_eq!(lines.len() % 2, 0, "line lists come in pairs");
        let markers = lines.iter().filter(|v| v.color == KEY_COLOR).count();
        assert_eq!(markers, 32, "16 verts per key marker, two keys");
        let path = lines.iter().filter(|v| v.color == PATH_COLOR).count();
        assert!(
            (2..=MAX_PATH_SAMPLES * 2).contains(&path),
            "path verts: {path}"
        );
        assert!(lines.iter().all(|v| v.pos.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn one_key_draws_only_its_marker() {
        let track = track_with(&[(0.0, rig_at(0.0, 5.0))]);
        let lines = track.overlay_lines(1.0);
        assert_eq!(lines.len(), 16);
        assert!(lines.iter().all(|v| v.color == KEY_COLOR));
        assert!(CameraTrack::default().overlay_lines(1.0).is_empty());
    }

    #[test]
    fn the_path_follows_the_keyed_positions() {
        let track = track_with(&[(0.0, rig_at(0.0, 5.0)), (2.0, rig_at(1.0, 5.0))]);
        let lines = track.overlay_lines(1.0);
        let first = lines.iter().find(|v| v.color == PATH_COLOR).expect("path");
        let start = track.sample_raw(0.0).expect("keys").to_camera(1.0).position;
        assert!(
            Vec3::from(first.pos).distance(start) < 1e-3,
            "path starts at {:?}, camera at {start}",
            first.pos
        );
    }

    #[test]
    fn camera_state_round_trips_through_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("camera.json");
        let mut state = CameraState::default();
        state.track.set_key(0.0, rig_at(0.0, 5.0));
        state.track.set_key(2.0, rig_at(1.5, 9.0));
        state.grade.exposure_ev = 1.5;
        state.save(&path).expect("save");
        assert_eq!(CameraState::load(&path), state);
    }

    #[test]
    fn a_camera_file_without_effects_still_loads() {
        let json = r#"{"track":{"keys":[],"duration_s":6.0,"fps":30,"smoothness":1.0}}"#;
        let state: CameraState =
            serde_json::from_str(json).expect("files written before effects must still parse");
        assert!(state.effects.is_empty());
    }

    #[test]
    fn effects_survive_a_save_and_load() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("camera.json");
        let mut state = CameraState::default();
        state.effects.add(crate::effects::EffectClip {
            id: 0,
            lane: 1,
            start_s: 1.0,
            end_s: 2.5,
            ease: crate::effects::Ease::InOut,
            effect: crate::effects::Effect::default_for("Dissolve").expect("catalogue"),
        });
        state.save(&path).expect("save");
        assert_eq!(CameraState::load(&path).effects, state.effects);
    }

    #[test]
    fn unreadable_camera_state_opens_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("camera.json");
        assert_eq!(CameraState::load(&path), CameraState::default());
        std::fs::write(&path, "{ not json").expect("write");
        assert_eq!(CameraState::load(&path), CameraState::default());
    }
}
