//! Orbit/fly camera rig producing [`brush_render::camera::Camera`] poses.
//!
//! Convention: brush cameras follow COLMAP local axes — `+Z` forward,
//! `+Y` down, `+X` right (see `brush-dataset`'s COLMAP loader, which feeds
//! the inverted world-to-cam pose straight into `Camera`, and the pinhole
//! projection kernel which divides by `+z`). The rig treats world `+Y` as up.

use brush_render::camera::Camera;
use glam::{Mat3, Quat, Vec2, Vec3};

/// Pitch is clamped just shy of the poles so the look-at basis never
/// degenerates (89 degrees).
const PITCH_LIMIT: f32 = 89.0 * std::f32::consts::PI / 180.0;

/// Minimum orbit distance; zooming can never invert through the target.
const MIN_DISTANCE: f32 = 0.01;

/// Orbit camera state: the camera sits `distance` away from `target`, at
/// spherical angles `yaw` (around the scene's up axis) and `pitch`
/// (elevation), looking at the target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRig {
    pub target: Vec3,
    pub distance: f32,
    /// Radians around the scene up axis; `0` places the camera on the axis
    /// that `+Z` maps to under the up-frame rotation.
    pub yaw: f32,
    /// Radians of elevation; positive raises the camera above the target.
    /// Clamped to just under +/-90 degrees.
    pub pitch: f32,
    /// Vertical field of view in radians.
    pub fov_y: f64,
    /// World-space scene up axis (unit). COLMAP/brush reconstructions
    /// rarely have `+Y` up — without this the view renders upside down.
    /// Set from brush's `up_axis` estimate (training) or the mean camera
    /// up of the sparse model (overlay).
    pub up: Vec3,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 60f64.to_radians(),
            up: Vec3::Y,
        }
    }
}

impl CameraRig {
    /// Rotate around the target. `dx`/`dy` are yaw/pitch deltas in radians;
    /// pitch is clamped to +/-89 degrees.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw + dx) % std::f32::consts::TAU;
        self.pitch = (self.pitch + dy).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Translate the target in the camera's screen plane. `dx`/`dy` are in
    /// fractions of the view (positive `dx` drags the scene right, i.e. the
    /// target moves left); scaled by `distance` so panning feels constant.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let (right, up, _) = self.basis();
        self.target += (up * dy - right * dx) * self.distance;
    }

    /// Exponential zoom: each unit of positive `delta` halves the distance
    /// (clamped to [`MIN_DISTANCE`]), each negative unit doubles it.
    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (-delta).exp2()).max(MIN_DISTANCE);
    }

    /// Free-fly translation: move the target (camera follows rigidly) along
    /// the camera's forward/right/up axes at `distance` units per second.
    pub fn fly(&mut self, forward: f32, right: f32, up: f32, dt: f32) {
        let (r, u, f) = self.basis();
        self.target += (f * forward + r * right + u * up) * self.distance * dt;
    }

    /// Build a brush camera for this rig state. `aspect` is width/height.
    pub fn to_camera(&self, aspect: f32) -> Camera {
        let position = self.target + self.offset_dir() * self.distance;
        let (right, up, forward) = self.basis();
        // brush local axes: +X right, +Y down, +Z forward.
        let rotation = Quat::from_mat3(&Mat3::from_cols(right, -up, forward)).normalize();
        let fov_y = self.fov_y;
        let fov_x = 2.0 * ((fov_y / 2.0).tan() * f64::from(aspect)).atan();
        Camera::new(
            position,
            rotation,
            fov_x,
            fov_y,
            Vec2::splat(0.5),
            Default::default(), // CameraModel::Pinhole
        )
    }

    /// Point the rig at a scene whose up axis is `up` (normalized; ignored
    /// when zero-length or non-finite). The orbit angles are kept — the
    /// camera swings with the new frame.
    pub fn set_up(&mut self, up: Vec3) {
        let norm = up.normalize_or_zero();
        if norm != Vec3::ZERO && norm.is_finite() {
            self.up = norm;
        }
    }

    /// Rotation taking the canonical `+Y`-up frame to the scene's up frame.
    fn frame(&self) -> glam::Quat {
        Quat::from_rotation_arc(Vec3::Y, self.up)
    }

    /// Unit direction from target to camera. Spherical in the canonical
    /// `+Y`-up frame, then rotated into the scene's up frame.
    fn offset_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.frame() * Vec3::new(sy * cp, sp, cy * cp)
    }

    /// World-space camera axes: (right, up, forward), where forward points
    /// from the camera toward the target. Well-defined because pitch is
    /// clamped away from the poles (relative to the scene up axis).
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = -self.offset_dir();
        let right = forward.cross(self.up).normalize();
        let up = right.cross(forward);
        (right, up, forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    #[test]
    fn orbit_accumulates_yaw_and_pitch() {
        let mut rig = CameraRig::default();
        rig.orbit(0.5, 0.25);
        assert!((rig.yaw - 0.5).abs() < EPS, "yaw = {}", rig.yaw);
        assert!((rig.pitch - 0.25).abs() < EPS, "pitch = {}", rig.pitch);
    }

    #[test]
    fn orbit_clamps_pitch_to_89_degrees() {
        let mut rig = CameraRig::default();
        rig.orbit(0.0, 10.0);
        assert!(
            (rig.pitch - PITCH_LIMIT).abs() < EPS,
            "pitch = {}",
            rig.pitch
        );
        rig.orbit(0.0, -20.0);
        assert!(
            (rig.pitch + PITCH_LIMIT).abs() < EPS,
            "pitch = {}",
            rig.pitch
        );
    }

    #[test]
    fn zoom_multiplies_distance_and_clamps_minimum() {
        let mut rig = CameraRig {
            distance: 5.0,
            ..Default::default()
        };
        rig.zoom(1.0);
        assert!((rig.distance - 2.5).abs() < EPS, "d = {}", rig.distance);
        rig.zoom(-1.0);
        assert!((rig.distance - 5.0).abs() < EPS, "d = {}", rig.distance);
        rig.zoom(1000.0);
        assert!(
            (rig.distance - MIN_DISTANCE).abs() < EPS,
            "d = {}",
            rig.distance
        );
    }

    #[test]
    fn to_camera_default_pose_looks_at_target() {
        let rig = CameraRig {
            target: Vec3::ZERO,
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.0,
            ..Default::default()
        };
        let cam = rig.to_camera(1.0);
        assert!(
            cam.position.distance(Vec3::new(0.0, 0.0, 5.0)) < EPS,
            "position = {}",
            cam.position
        );
        // brush cameras look along local +Z (COLMAP convention; the pinhole
        // kernel projects by dividing by +z). The camera at (0,0,5) must
        // therefore rotate local +Z onto the direction toward the origin.
        let forward = cam.rotation * Vec3::Z;
        let expected = (rig.target - cam.position).normalize();
        assert!(
            forward.distance(expected) < EPS,
            "forward = {forward}, expected = {expected}"
        );
        // Local +Y is image-down; with world +Y up it must map to world down.
        let down = cam.rotation * Vec3::Y;
        assert!(down.distance(Vec3::NEG_Y) < EPS, "down = {down}");
        // fov_x at aspect 1 equals fov_y.
        assert!((cam.fov_x - cam.fov_y).abs() < 1e-9);
        assert!((cam.center_uv - Vec2::splat(0.5)).length() < EPS);
    }

    #[test]
    fn to_camera_looks_at_target_from_any_angle() {
        let rig = CameraRig {
            target: Vec3::new(1.0, 2.0, 3.0),
            distance: 4.0,
            yaw: 1.1,
            pitch: -0.7,
            ..Default::default()
        };
        let cam = rig.to_camera(16.0 / 9.0);
        assert!((cam.position.distance(rig.target) - 4.0).abs() < EPS);
        let forward = cam.rotation * Vec3::Z;
        let expected = (rig.target - cam.position).normalize();
        assert!(
            forward.distance(expected) < EPS,
            "forward = {forward}, expected = {expected}"
        );
        // Wider than tall: fov_x > fov_y.
        assert!(cam.fov_x > cam.fov_y);
    }

    #[test]
    fn up_axis_flips_the_view() {
        let mut rig = CameraRig::default();
        rig.set_up(Vec3::NEG_Y);
        let cam = rig.to_camera(1.0);
        // Camera still looks at the target...
        let forward = cam.rotation * Vec3::Z;
        let expected = (rig.target - cam.position).normalize();
        assert!(
            forward.distance(expected) < EPS,
            "forward = {forward}, expected = {expected}"
        );
        // ...and its image-down axis (local +Y) now points opposite the
        // scene up, i.e. along world +Y for a -Y-up scene.
        let down = cam.rotation * Vec3::Y;
        assert!(down.distance(Vec3::Y) < EPS, "down = {down}");
    }

    #[test]
    fn set_up_normalizes_and_ignores_degenerate_vectors() {
        let mut rig = CameraRig::default();
        rig.set_up(Vec3::ZERO);
        assert_eq!(rig.up, Vec3::Y);
        rig.set_up(Vec3::new(f32::NAN, 0.0, 0.0));
        assert_eq!(rig.up, Vec3::Y);
        rig.set_up(Vec3::new(0.0, -2.0, 0.0));
        assert_eq!(rig.up, Vec3::NEG_Y);
    }

    #[test]
    fn pan_moves_target_in_view_plane() {
        let mut rig = CameraRig::default(); // camera at (0,0,5) looking -Z
        rig.pan(1.0, 0.0);
        // Dragging right moves the target along negative camera-right (-X).
        assert!(
            rig.target.distance(Vec3::new(-5.0, 0.0, 0.0)) < EPS,
            "target = {}",
            rig.target
        );
        let mut rig = CameraRig::default();
        rig.pan(0.0, 1.0);
        assert!(
            rig.target.distance(Vec3::new(0.0, 5.0, 0.0)) < EPS,
            "target = {}",
            rig.target
        );
    }

    #[test]
    fn fly_moves_along_camera_axes() {
        let mut rig = CameraRig::default(); // camera at (0,0,5) looking -Z
        rig.fly(1.0, 0.0, 0.0, 0.5);
        // Forward is -Z, speed = distance (5) * dt (0.5) = 2.5 units.
        assert!(
            rig.target.distance(Vec3::new(0.0, 0.0, -2.5)) < EPS,
            "target = {}",
            rig.target
        );
    }
}
