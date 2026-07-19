use brush_render::camera::Camera;
use glam::{Mat3, Quat, Vec2, Vec3};

const PITCH_LIMIT: f32 = 89.0 * std::f32::consts::PI / 180.0;

const MIN_DISTANCE: f32 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CameraRig {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f64,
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
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw + dx) % std::f32::consts::TAU;
        self.pitch = (self.pitch + dy).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let (right, up, _) = self.basis();
        self.target += (up * dy - right * dx) * self.distance;
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (-delta).exp2()).max(MIN_DISTANCE);
    }

    pub fn fly(&mut self, forward: f32, right: f32, up: f32, dt: f32) {
        let (r, u, f) = self.basis();
        self.target += (f * forward + r * right + u * up) * self.distance * dt;
    }

    pub fn to_camera(&self, aspect: f32) -> Camera {
        let position = self.target + self.offset_dir() * self.distance;
        let (right, up, forward) = self.basis();
        let rotation = Quat::from_mat3(&Mat3::from_cols(right, -up, forward)).normalize();
        let fov_y = self.fov_y;
        let fov_x = 2.0 * ((fov_y / 2.0).tan() * f64::from(aspect)).atan();
        Camera::new(
            position,
            rotation,
            fov_x,
            fov_y,
            Vec2::splat(0.5),
            Default::default(),
        )
    }

    pub fn set_up(&mut self, up: Vec3) {
        let norm = up.normalize_or_zero();
        if norm != Vec3::ZERO && norm.is_finite() {
            self.up = norm;
        }
    }

    fn frame(&self) -> glam::Quat {
        Quat::from_rotation_arc(Vec3::Y, self.up)
    }

    fn offset_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.frame() * Vec3::new(sy * cp, sp, cy * cp)
    }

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
        let forward = cam.rotation * Vec3::Z;
        let expected = (rig.target - cam.position).normalize();
        assert!(
            forward.distance(expected) < EPS,
            "forward = {forward}, expected = {expected}"
        );
        let down = cam.rotation * Vec3::Y;
        assert!(down.distance(Vec3::NEG_Y) < EPS, "down = {down}");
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
        assert!(cam.fov_x > cam.fov_y);
    }

    #[test]
    fn up_axis_flips_the_view() {
        let mut rig = CameraRig::default();
        rig.set_up(Vec3::NEG_Y);
        let cam = rig.to_camera(1.0);
        let forward = cam.rotation * Vec3::Z;
        let expected = (rig.target - cam.position).normalize();
        assert!(
            forward.distance(expected) < EPS,
            "forward = {forward}, expected = {expected}"
        );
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
        let mut rig = CameraRig::default();
        rig.pan(1.0, 0.0);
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
        let mut rig = CameraRig::default();
        rig.fly(1.0, 0.0, 0.0, 0.5);
        assert!(
            rig.target.distance(Vec3::new(0.0, 0.0, -2.5)) < EPS,
            "target = {}",
            rig.target
        );
    }
}
