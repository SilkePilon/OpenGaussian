use brush_render::camera::Camera;
use glam::{Mat4, Vec2, Vec3};

const NEAR: f32 = 0.01;
const FAR: f32 = 10_000.0;

#[derive(Clone, Debug, PartialEq)]
pub enum ScreenShape {
    Rect { min: Vec2, max: Vec2 },
    Ellipse { center: Vec2, radii: Vec2 },
    Lasso(Vec<Vec2>),
    Brush { stroke: Vec<Vec2>, radius: f32 },
}

impl ScreenShape {
    fn bbox(&self) -> Option<(Vec2, Vec2)> {
        match self {
            Self::Rect { min, max } => Some((*min, *max)),
            Self::Ellipse { center, radii } => Some((*center - *radii, *center + *radii)),
            Self::Lasso(points) => {
                if points.len() < 3 {
                    return None;
                }
                let min = points.iter().copied().reduce(Vec2::min)?;
                let max = points.iter().copied().reduce(Vec2::max)?;
                Some((min, max))
            }
            Self::Brush { stroke, radius } => {
                if stroke.is_empty() {
                    return None;
                }
                let min = stroke.iter().copied().reduce(Vec2::min)?;
                let max = stroke.iter().copied().reduce(Vec2::max)?;
                Some((min - Vec2::splat(*radius), max + Vec2::splat(*radius)))
            }
        }
    }

    pub fn contains(&self, p: Vec2) -> bool {
        match self {
            Self::Rect { min, max } => p.cmpge(*min).all() && p.cmple(*max).all(),
            Self::Ellipse { center, radii } => {
                if radii.x <= 0.0 || radii.y <= 0.0 {
                    return false;
                }
                let d = (p - *center) / *radii;
                d.length_squared() <= 1.0
            }
            Self::Lasso(points) => point_in_polygon(p, points),
            Self::Brush { stroke, radius } => {
                let r2 = radius * radius;
                match stroke.len() {
                    0 => false,
                    1 => p.distance_squared(stroke[0]) <= r2,
                    _ => stroke
                        .windows(2)
                        .any(|seg| dist_squared_to_segment(p, seg[0], seg[1]) <= r2),
                }
            }
        }
    }
}

fn point_in_polygon(p: Vec2, poly: &[Vec2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if p.x < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn dist_squared_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 == 0.0 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

pub fn project_to_pixels(cam: &Camera, viewport_px: Vec2, world: Vec3) -> Option<Vec2> {
    let aspect = ((cam.fov_x / 2.0).tan() / (cam.fov_y / 2.0).tan()) as f32;
    let proj = Mat4::perspective_lh(cam.fov_y as f32, aspect, NEAR, FAR);
    let vp = proj * Mat4::from(cam.world_to_local());
    project_with(vp, viewport_px, world)
}

fn project_with(view_proj: Mat4, viewport_px: Vec2, world: Vec3) -> Option<Vec2> {
    let clip = view_proj * world.extend(1.0);
    if clip.w <= 0.0 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    Some(Vec2::new(
        (ndc.x * 0.5 + 0.5) * viewport_px.x,
        (ndc.y * 0.5 + 0.5) * viewport_px.y,
    ))
}

pub fn select(means: &[Vec3], cam: &Camera, viewport_px: Vec2, shape: &ScreenShape) -> Vec<u32> {
    let Some((bb_min, bb_max)) = shape.bbox() else {
        return Vec::new();
    };
    let aspect = ((cam.fov_x / 2.0).tan() / (cam.fov_y / 2.0).tan()) as f32;
    let proj = Mat4::perspective_lh(cam.fov_y as f32, aspect, NEAR, FAR);
    let vp = proj * Mat4::from(cam.world_to_local());
    means
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let px = project_with(vp, viewport_px, *m)?;
            (px.cmpge(bb_min).all() && px.cmple(bb_max).all() && shape.contains(px))
                .then_some(i as u32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CameraRig;

    fn cam() -> Camera {
        CameraRig::default().to_camera(1.0)
    }

    const VP: Vec2 = Vec2::new(800.0, 800.0);

    #[test]
    fn point_above_target_projects_to_upper_half() {
        let px = project_to_pixels(&cam(), VP, Vec3::new(0.0, 1.0, 0.0)).expect("visible");
        assert!(px.y < 400.0, "px = {px}");
        assert!((px.x - 400.0).abs() < 1.0, "px = {px}");
    }

    #[test]
    fn point_behind_camera_is_excluded() {
        assert!(project_to_pixels(&cam(), VP, Vec3::new(0.0, 0.0, 10.0)).is_none());
    }

    #[test]
    fn rect_selects_only_contained_points() {
        let means = [
            Vec3::ZERO,
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(-0.6, 0.0, 0.0),
        ];
        let center = project_to_pixels(&cam(), VP, means[0]).unwrap();
        let shape = ScreenShape::Rect {
            min: center - Vec2::splat(20.0),
            max: center + Vec2::splat(20.0),
        };
        assert_eq!(select(&means, &cam(), VP, &shape), vec![0]);
    }

    #[test]
    fn ellipse_excludes_bbox_corners() {
        let p = Vec2::new(100.0, 100.0);
        let shape = ScreenShape::Ellipse {
            center: p,
            radii: Vec2::new(50.0, 30.0),
        };
        assert!(shape.contains(p));
        assert!(shape.contains(p + Vec2::new(49.0, 0.0)));
        assert!(!shape.contains(p + Vec2::new(45.0, 25.0)));
    }

    #[test]
    fn lasso_handles_concave_polygon() {
        let poly = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(50.0, 20.0),
            Vec2::new(0.0, 100.0),
        ];
        let shape = ScreenShape::Lasso(poly);
        assert!(shape.contains(Vec2::new(10.0, 30.0)));
        assert!(!shape.contains(Vec2::new(50.0, 60.0)));
        assert!(!shape.contains(Vec2::new(200.0, 50.0)));
    }

    #[test]
    fn brush_selects_points_near_stroke() {
        let shape = ScreenShape::Brush {
            stroke: vec![Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0)],
            radius: 10.0,
        };
        assert!(shape.contains(Vec2::new(50.0, 8.0)));
        assert!(shape.contains(Vec2::new(-8.0, 0.0)));
        assert!(!shape.contains(Vec2::new(50.0, 12.0)));
    }

    #[test]
    fn degenerate_shapes_select_nothing() {
        let means = [Vec3::ZERO];
        assert!(select(&means, &cam(), VP, &ScreenShape::Lasso(vec![])).is_empty());
        assert!(
            select(
                &means,
                &cam(),
                VP,
                &ScreenShape::Brush {
                    stroke: vec![],
                    radius: 10.0
                }
            )
            .is_empty()
        );
    }
}
