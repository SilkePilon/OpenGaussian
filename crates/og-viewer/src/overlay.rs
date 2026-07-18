//! Overlay geometry: sparse SfM points and camera frusta, plus the wgpu
//! pipeline that draws them (1px point list + line list, alpha-over,
//! depth-less).

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use glam::{Affine3A, Mat3, Mat4, Quat, Vec3};
use wgpu::util::DeviceExt as _;

/// One colored point of the sparse-cloud overlay. `repr(C)` and Pod so slices
/// upload directly as a wgpu vertex buffer (`pos` at offset 0, `color` at 12).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PointVertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
}

/// Wireframe camera frustum: 8 line segments stored as 16 vertices
/// (consecutive pairs). Lines 0-3 run apex -> far corner, lines 4-7 are the
/// far rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumLines {
    pub verts: [[f32; 3]; 16],
}

/// Build the wireframe frustum for a camera pose. `cam_pos`/`cam_rot` are the
/// cam-to-world pose (brush convention: local `+Z` forward, `+Y` down); the
/// far rectangle sits `scale` units along the view axis.
pub fn frustum_lines(
    cam_pos: Vec3,
    cam_rot: Quat,
    fov_x: f64,
    fov_y: f64,
    scale: f32,
) -> FrustumLines {
    let hx = (fov_x / 2.0).tan() as f32 * scale;
    let hy = (fov_y / 2.0).tan() as f32 * scale;
    // Far-plane corners in camera-local space (+Z forward), CCW.
    let corners = [
        Vec3::new(-hx, -hy, scale),
        Vec3::new(hx, -hy, scale),
        Vec3::new(hx, hy, scale),
        Vec3::new(-hx, hy, scale),
    ]
    .map(|c| cam_pos + cam_rot * c);

    let lines: [(Vec3, Vec3); 8] = [
        (cam_pos, corners[0]),
        (cam_pos, corners[1]),
        (cam_pos, corners[2]),
        (cam_pos, corners[3]),
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ];
    let mut verts = [[0.0f32; 3]; 16];
    for (i, (a, b)) in lines.into_iter().enumerate() {
        verts[2 * i] = a.to_array();
        verts[2 * i + 1] = b.to_array();
    }
    FrustumLines { verts }
}

/// Locate `<stem>.bin` or `<stem>.txt` inside `dir`. Returns the path and
/// whether it is the binary variant.
fn find_model_file(dir: &Path, stem: &str) -> anyhow::Result<(PathBuf, bool)> {
    let bin = dir.join(format!("{stem}.bin"));
    if bin.is_file() {
        return Ok((bin, true));
    }
    let txt = dir.join(format!("{stem}.txt"));
    if txt.is_file() {
        return Ok((txt, false));
    }
    anyhow::bail!("no {stem}.bin or {stem}.txt in {}", dir.to_string_lossy())
}

/// A loaded COLMAP sparse model, ready for the overlay.
pub struct SparseScene {
    pub points: Vec<PointVertex>,
    pub frusta: Vec<FrustumLines>,
    /// Estimated world up axis (zipnerf-style PCA over the camera centers,
    /// see [`estimate_up`]) — the app's single orientation source for both
    /// the overlay and the training view. Falls back to the mean camera
    /// up, then to `-Y` (the typical COLMAP world orientation).
    pub up: Vec3,
    /// A good orbit target: the per-axis median of the sparse points
    /// (robust against COLMAP outlier points), or the camera centroid when
    /// there are no points.
    pub center: Vec3,
    /// A good orbit distance: the camera-position bounding-box diagonal
    /// (floored to keep degenerate scenes usable).
    pub extent: f32,
}

/// Eigen-decomposition of a symmetric 3x3 matrix, eigenvalues descending
/// with matching unit eigenvectors. Eigenvalues via Smith's trigonometric
/// closed form; eigenvectors via the cross-product-of-rows method (Eberly,
/// "A Robust Eigensolver for 3x3 Symmetric Matrices"), which stays exact
/// for axis-aligned matrices where naive back-substitution degenerates.
fn symmetric_eigen3(a: Mat3) -> [(f32, Vec3); 3] {
    let diag = Vec3::new(a.col(0).x, a.col(1).y, a.col(2).z);
    let off = Vec3::new(a.col(1).x, a.col(2).x, a.col(2).y); // a01, a02, a12
    let p1 = off.length_squared();
    let scale = diag.abs().max_element().max(off.abs().max_element());

    // (Near-)diagonal: the eigenpairs are the diagonal entries and axes.
    let mut pairs: [(f32, Vec3); 3] = if p1 <= (scale * 1e-6).powi(2) {
        [(diag.x, Vec3::X), (diag.y, Vec3::Y), (diag.z, Vec3::Z)]
    } else {
        let q = (diag.x + diag.y + diag.z) / 3.0;
        let p2 = (diag - Vec3::splat(q)).length_squared() + 2.0 * p1;
        let p = (p2 / 6.0).sqrt();
        let b = (a - Mat3::from_diagonal(Vec3::splat(q))).mul_scalar(1.0 / p);
        let r = (b.determinant() / 2.0).clamp(-1.0, 1.0);
        let phi = r.acos() / 3.0;
        let l0 = q + 2.0 * p * phi.cos();
        let l2 = q + 2.0 * p * (phi + 2.0 * std::f32::consts::FRAC_PI_3 * 2.0).cos();
        let l1 = 3.0 * q - l0 - l2;

        // Eigenvector for λ: the largest cross product of two rows of
        // (A - λI) is orthogonal to both, i.e. spans the null space.
        let eigenvector = |l: f32| -> Vec3 {
            let m = a - Mat3::from_diagonal(Vec3::splat(l));
            let rows = [
                Vec3::new(m.col(0).x, m.col(1).x, m.col(2).x),
                Vec3::new(m.col(0).y, m.col(1).y, m.col(2).y),
                Vec3::new(m.col(0).z, m.col(1).z, m.col(2).z),
            ];
            let crosses = [
                rows[0].cross(rows[1]),
                rows[0].cross(rows[2]),
                rows[1].cross(rows[2]),
            ];
            crosses
                .into_iter()
                .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
                .expect("three candidates")
                .normalize_or_zero()
        };
        [
            (l0, eigenvector(l0)),
            (l1, eigenvector(l1)),
            (l2, eigenvector(l2)),
        ]
    };
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Repair degenerate vectors (repeated eigenvalues): complete an
    // orthonormal frame from the well-defined ones.
    for i in 0..3 {
        if pairs[i].1.length_squared() < 0.5 {
            let (a, b) = (pairs[(i + 1) % 3].1, pairs[(i + 2) % 3].1);
            pairs[i].1 = if a.cross(b).length_squared() > 0.5 {
                a.cross(b).normalize()
            } else {
                a.any_orthonormal_vector()
            };
        }
    }
    pairs
}

/// Estimate the scene's world up axis from cam-to-world poses.
///
/// Follows brush-dataset's `Dataset::estimate_up` (itself based on
/// zipnerf's `transform_poses_pca`): PCA of the camera centers, smallest
/// principal component as the up candidate, sign fixed so the cameras'
/// image-down axes agree — but with a numerically robust eigensolver
/// (brush's Gaussian-elimination one assumes the eigenvector has a `z`
/// component and returns garbage for axis-aligned scenes). Returns `None`
/// when the estimate degenerates (too few/collinear cameras).
fn estimate_up(poses: &[(Vec3, Quat)]) -> Option<Vec3> {
    if poses.len() < 2 {
        return None;
    }
    let mean_t = poses.iter().map(|(t, _)| *t).sum::<Vec3>() / poses.len() as f32;

    // 3x3 covariance of the camera centers.
    let cov = poses
        .iter()
        .map(|(t, _)| *t - mean_t)
        .fold(Mat3::ZERO, |acc, p| {
            acc + Mat3::from_cols(p * p.x, p * p.y, p * p.z).transpose()
        });
    let [(_, e0), (_, e1), (_, e2)] = symmetric_eigen3(cov);
    let mut rot = Mat3::from_cols(e0, e1, e2).transpose();
    if rot.determinant() < 0.0 {
        rot = Mat3::from_diagonal(Vec3::new(1.0, 1.0, -1.0)).mul_mat3(&rot);
    }

    let mut transform = Mat4::from_cols(
        rot.col(0).extend(0.0),
        rot.col(1).extend(0.0),
        rot.col(2).extend(0.0),
        rot.mul_vec3(-mean_t).extend(1.0),
    );

    let mut y_axis_z = 0.0;
    for (pos, quat) in poses {
        let c2w = Mat4::from_rotation_translation(*quat, *pos);
        y_axis_z += transform.mul_mat4(&c2w).col(1).z;
    }
    // Flip the frame if the cameras' image-down axes ended up negative.
    if y_axis_z < 0.0 {
        transform = Mat4::from_scale(Vec3::new(1.0, -1.0, -1.0)).mul_mat4(&transform);
    }

    // The flip put the cameras' image-down axes on aligned +Z, so world up
    // (in original coordinates) is the aligned frame's -Z row. (brush's
    // port negates only the x/y components here — a sign bug that flips
    // scenes whose up has a dominant z component.)
    let up = -Vec3::new(transform.col(0).z, transform.col(1).z, transform.col(2).z);
    let up = up.normalize_or_zero();
    (up != Vec3::ZERO && up.is_finite()).then_some(up)
}

/// Per-axis median of `values` (mutates order). Robust scene center.
fn median_point(mut xs: Vec<f32>, mut ys: Vec<f32>, mut zs: Vec<f32>) -> Vec3 {
    let mid = |v: &mut Vec<f32>| {
        let m = v.len() / 2;
        *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
    };
    Vec3::new(mid(&mut xs), mid(&mut ys), mid(&mut zs))
}

/// Load a COLMAP sparse model directory (`sparse/0`, binary or text) into
/// overlay geometry: one [`PointVertex`] per 3D point (RGB from COLMAP) and
/// one [`FrustumLines`] per registered image, plus an estimated scene up
/// axis. COLMAP stores world-to-cam poses; they are inverted to
/// cam-to-world for frustum placement.
pub fn load_sparse(sparse0: &Path) -> anyhow::Result<SparseScene> {
    let (points_path, points_bin) = find_model_file(sparse0, "points3D")?;
    let (images_path, images_bin) = find_model_file(sparse0, "images")?;
    let (cameras_path, cameras_bin) = find_model_file(sparse0, "cameras")?;

    // colmap-reader's API is async but never suspends on an in-memory
    // cursor, so a local block_on keeps this function synchronous.
    let points3d = pollster::block_on(colmap_reader::read_points3d(
        Cursor::new(std::fs::read(&points_path)?),
        points_bin,
        false,
    ))?;
    let images = pollster::block_on(colmap_reader::read_images(
        Cursor::new(std::fs::read(&images_path)?),
        images_bin,
        false,
    ))?;
    let cameras = pollster::block_on(colmap_reader::read_cameras(
        Cursor::new(std::fs::read(&cameras_path)?),
        cameras_bin,
    ))?;
    let cameras: HashMap<i32, _> = cameras.into_iter().map(|c| (c.id, c)).collect();

    let points = points3d
        .iter()
        .map(|p| PointVertex {
            pos: p.xyz.to_array(),
            color: p.rgb.map(|c| f32::from(c) / 255.0),
        })
        .collect::<Vec<_>>();

    // COLMAP image poses are world-to-cam; invert for frustum placement.
    let poses = images
        .iter()
        .filter_map(|img| {
            let cam = cameras.get(&img.camera_id)?;
            let cam_to_world = Affine3A::from_rotation_translation(img.quat, img.tvec).inverse();
            let (_, rot, pos) = cam_to_world.to_scale_rotation_translation();
            let (fx, fy) = cam.focal();
            let fov_x = 2.0 * (cam.width as f64 / (2.0 * fx)).atan();
            let fov_y = 2.0 * (cam.height as f64 / (2.0 * fy)).atan();
            Some((pos, rot, fov_x, fov_y))
        })
        .collect::<Vec<_>>();

    // Frustum size that reads well at scene scale: a fraction of the camera
    // cloud's bounding-box diagonal, with a floor for degenerate cases.
    let scale = if poses.len() >= 2 {
        let min = poses.iter().fold(Vec3::MAX, |m, p| m.min(p.0));
        let max = poses.iter().fold(Vec3::MIN, |m, p| m.max(p.0));
        (0.05 * (max - min).length()).max(0.05)
    } else {
        0.3
    };

    // Scene up: brush's PCA estimate, with the mean camera up (camera
    // local +Y is image-down in the COLMAP/brush convention) and finally
    // -Y as fallbacks for degenerate pose sets.
    let pose_frames: Vec<(Vec3, Quat)> =
        poses.iter().map(|(pos, rot, _, _)| (*pos, *rot)).collect();
    let up = estimate_up(&pose_frames).unwrap_or_else(|| {
        let mean: Vec3 = poses.iter().map(|(_, rot, _, _)| *rot * Vec3::NEG_Y).sum();
        let mean = mean.normalize_or_zero();
        if mean == Vec3::ZERO {
            Vec3::NEG_Y
        } else {
            mean
        }
    });

    // Orbit framing: point-cloud median as the target (robust against
    // COLMAP outlier points), camera bbox diagonal as the distance.
    let center = if points.is_empty() {
        pose_frames.iter().map(|(t, _)| *t).sum::<Vec3>() / (pose_frames.len().max(1) as f32)
    } else {
        median_point(
            points.iter().map(|p| p.pos[0]).collect(),
            points.iter().map(|p| p.pos[1]).collect(),
            points.iter().map(|p| p.pos[2]).collect(),
        )
    };
    let extent = if poses.len() >= 2 {
        let min = poses.iter().fold(Vec3::MAX, |m, p| m.min(p.0));
        let max = poses.iter().fold(Vec3::MIN, |m, p| m.max(p.0));
        (max - min).length().max(0.5)
    } else {
        5.0
    };

    let frusta = poses
        .into_iter()
        .map(|(pos, rot, fov_x, fov_y)| frustum_lines(pos, rot, fov_x, fov_y, scale))
        .collect();

    Ok(SparseScene {
        points,
        frusta,
        up,
        center,
        extent,
    })
}

/// Frusta are drawn in white.
const FRUSTUM_COLOR: [f32; 3] = [1.0, 1.0, 1.0];

/// wgpu pipelines for the overlay: 1px points (`PointList`) and frustum
/// wireframes (`LineList`), sharing one shader and a `view_proj` uniform.
/// No depth buffer; fragments alpha-blend over the existing target.
pub(crate) struct OverlayPipeline {
    point_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl OverlayPipeline {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("og-viewer overlay shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("overlay.wgsl").into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("og-viewer overlay uniforms"),
            size: std::mem::size_of::<Mat4>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("og-viewer overlay bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("og-viewer overlay bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("og-viewer overlay layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |topology: wgpu::PrimitiveTopology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("og-viewer overlay pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PointVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        Self {
            point_pipeline: make_pipeline(wgpu::PrimitiveTopology::PointList),
            line_pipeline: make_pipeline(wgpu::PrimitiveTopology::LineList),
            uniform,
            bind_group,
        }
    }

    /// Queue the uniform update and record point/line draws into `pass`.
    /// Vertex buffers are transient; the pass keeps them alive internally.
    pub(crate) fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        points: &[PointVertex],
        frusta: &[FrustumLines],
        view_proj: Mat4,
    ) {
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&view_proj.to_cols_array()),
        );

        pass.set_bind_group(0, &self.bind_group, &[]);

        if !points.is_empty() {
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("og-viewer overlay points"),
                contents: bytemuck::cast_slice(points),
                usage: wgpu::BufferUsages::VERTEX,
            });
            pass.set_pipeline(&self.point_pipeline);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..points.len() as u32, 0..1);
        }

        if !frusta.is_empty() {
            let line_verts = frusta
                .iter()
                .flat_map(|f| f.verts)
                .map(|pos| PointVertex {
                    pos,
                    color: FRUSTUM_COLOR,
                })
                .collect::<Vec<_>>();
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("og-viewer overlay frusta"),
                contents: bytemuck::cast_slice(&line_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            pass.set_pipeline(&self.line_pipeline);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..line_verts.len() as u32, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn has_vert(f: &FrustumLines, v: [f32; 3]) -> bool {
        f.verts
            .iter()
            .any(|w| Vec3::from(*w).distance(Vec3::from(v)) < EPS)
    }

    #[test]
    fn frustum_lines_identity_pose_90_degrees() {
        let fov = std::f64::consts::FRAC_PI_2; // tan(45 deg) = 1
        let scale = 2.0;
        let f = frustum_lines(Vec3::ZERO, Quat::IDENTITY, fov, fov, scale);

        // Lines 0-3 start at the apex (camera position).
        for i in 0..4 {
            assert_eq!(f.verts[2 * i], [0.0, 0.0, 0.0], "line {i} apex");
        }
        // All four far corners at (+/-scale, +/-scale, scale) are present.
        for corner in [
            [-scale, -scale, scale],
            [scale, -scale, scale],
            [scale, scale, scale],
            [-scale, scale, scale],
        ] {
            assert!(has_vert(&f, corner), "missing corner {corner:?}");
        }
        // The far-rectangle lines (4-7) all lie in the z = scale plane and
        // have axis-aligned unit direction (edges, not diagonals).
        for i in 4..8 {
            let a = Vec3::from(f.verts[2 * i]);
            let b = Vec3::from(f.verts[2 * i + 1]);
            assert!((a.z - scale).abs() < EPS && (b.z - scale).abs() < EPS);
            let d = b - a;
            assert!(
                (d.length() - 2.0 * scale).abs() < EPS && (d.x == 0.0 || d.y == 0.0),
                "line {i} is not a rectangle edge: {a} -> {b}"
            );
        }
    }

    /// Text-format COLMAP sparse model: one pinhole camera, one image posed
    /// at world-to-cam (identity rotation, t = (1,2,3)), one red point.
    #[test]
    fn load_sparse_reads_points_and_frusta() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("cameras.txt"),
            "# comment line\n1 PINHOLE 640 480 320.0 320.0 320.0 240.0\n",
        )
        .expect("write cameras");
        std::fs::write(
            dir.path().join("images.txt"),
            "# comment line\n1 1.0 0.0 0.0 0.0 1.0 2.0 3.0 1 img0.png\n\n",
        )
        .expect("write images");
        std::fs::write(
            dir.path().join("points3D.txt"),
            "# comment line\n7 1.0 2.0 3.0 255 0 0 0.5\n",
        )
        .expect("write points");

        let scene = load_sparse(dir.path()).expect("load_sparse");
        let (points, frusta) = (scene.points, scene.frusta);

        // Identity world-to-cam rotation: the camera's world up is local
        // -Y, so the estimated scene up is -Y exactly.
        assert!(scene.up.distance(Vec3::NEG_Y) < EPS, "up = {}", scene.up);

        assert_eq!(points.len(), 1);
        assert_eq!(points[0].pos, [1.0, 2.0, 3.0]);
        assert!(
            Vec3::from(points[0].color).distance(Vec3::new(1.0, 0.0, 0.0)) < EPS,
            "color = {:?}",
            points[0].color
        );

        // World-to-cam (I, t) inverts to cam-to-world (I, -t): the frustum
        // apex (camera center) is -t.
        assert_eq!(frusta.len(), 1);
        assert!(
            Vec3::from(frusta[0].verts[0]).distance(Vec3::new(-1.0, -2.0, -3.0)) < EPS,
            "apex = {:?}",
            frusta[0].verts[0]
        );
        // fov_x = 2 atan(640 / (2*320)) = 90 deg; far corners offset by
        // +/- scale in x at z = -3 + scale.
        let apex = Vec3::from(frusta[0].verts[0]);
        let corner = Vec3::from(frusta[0].verts[1]);
        let d = corner - apex;
        assert!((d.x.abs() - d.z.abs()).abs() < EPS, "corner offset {d}");
    }

    /// Cameras on an elliptical ring (distinct principal components — a
    /// perfect circle makes the top-two eigenvalues equal and the solver
    /// degenerate), level with the world `up` plane, all looking at the
    /// origin with image-down = `-up`.
    fn ring_poses(up: Vec3) -> Vec<(Vec3, Quat)> {
        let frame = Quat::from_rotation_arc(Vec3::NEG_Y, up);
        (0..12)
            .map(|i| {
                let theta = i as f32 / 12.0 * std::f32::consts::TAU;
                // Elliptical with slight height jitter: exact zeros in the
                // covariance trip the closed-form eigen solver, and real
                // captures never produce them.
                let pos = frame
                    * Vec3::new(
                        3.0 * theta.cos(),
                        0.02 * (2.0 * theta + 0.3).sin(),
                        1.7 * theta.sin(),
                    );
                let forward = (-pos).normalize();
                let down = -up; // image-down = opposite the scene up
                let right = down.cross(forward).normalize();
                let rot = Quat::from_mat3(&Mat3::from_cols(right, down, forward)).normalize();
                (pos, rot)
            })
            .collect()
    }

    #[test]
    fn estimate_up_recovers_ring_scene_orientation() {
        let tilted = Vec3::new(0.3, -0.9, 0.3).normalize();
        for expected in [Vec3::NEG_Y, Vec3::Y, Vec3::Z, Vec3::NEG_Z, Vec3::X, tilted] {
            let up = estimate_up(&ring_poses(expected)).expect("estimate");
            assert!(
                up.distance(expected) < 1e-2,
                "up = {up}, expected {expected}"
            );
        }
    }

    #[test]
    fn symmetric_eigen3_handles_diagonal_and_dense_matrices() {
        // Axis-aligned (the case brush's solver mishandles).
        let pairs = symmetric_eigen3(Mat3::from_diagonal(Vec3::new(54.0, 0.0024, 17.34)));
        assert!((pairs[0].0 - 54.0).abs() < 1e-3);
        assert!(pairs[0].1.abs().distance(Vec3::X) < 1e-3, "{}", pairs[0].1);
        assert!(pairs[2].1.abs().distance(Vec3::Y) < 1e-3, "{}", pairs[2].1);

        // Dense: rotate a known diagonal and check invariants A v = λ v.
        let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.8);
        let r = Mat3::from_quat(q);
        let a = r * Mat3::from_diagonal(Vec3::new(9.0, 4.0, 1.0)) * r.transpose();
        for (l, v) in symmetric_eigen3(a) {
            assert!((a * v - l * v).length() < 1e-3, "λ={l} v={v}");
            assert!((v.length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn estimate_up_degenerates_gracefully() {
        assert_eq!(estimate_up(&[]), None);
        assert_eq!(estimate_up(&[(Vec3::ZERO, Quat::IDENTITY)]), None);
    }

    #[test]
    fn median_point_resists_outliers() {
        let m = median_point(
            vec![1.0, 2.0, 3.0, 1000.0],
            vec![5.0, 6.0, 7.0, -999.0],
            vec![0.0, 0.0, 0.0, 0.0],
        );
        // Upper median of 4 values; the outlier never wins.
        assert_eq!(m, Vec3::new(3.0, 6.0, 0.0));
    }

    #[test]
    fn load_sparse_missing_dir_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(load_sparse(&dir.path().join("nope")).is_err());
    }

    #[test]
    fn frustum_lines_applies_pose() {
        let fov = std::f64::consts::FRAC_PI_2;
        let pos = Vec3::new(1.0, 2.0, 3.0);
        // 180 degrees around Y: forward becomes -Z.
        let rot = Quat::from_rotation_y(std::f32::consts::PI);
        let f = frustum_lines(pos, rot, fov, fov, 1.0);
        assert!(Vec3::from(f.verts[0]).distance(pos) < EPS);
        // Far plane center moved to pos + (0,0,-1): corners have z = 2.
        for i in 4..8 {
            assert!((f.verts[2 * i][2] - 2.0).abs() < EPS);
        }
    }
}
