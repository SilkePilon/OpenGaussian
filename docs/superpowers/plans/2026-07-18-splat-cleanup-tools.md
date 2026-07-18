# Splat Cleanup Tools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rectangle / ellipse / lasso / brush selection of splats in the 3D View, with invert, deselect, undo, and delete; the cleaned model is what Export writes.

**Architecture:** Pure-CPU screen-space selection math in `og-viewer::selection`; GPU row-gather / SH-tint ops in `og-train::edit` (mirroring brush's own `lod.rs` pattern); a CPU selection-state machine in the app (`SelectionState` inside `splat_editor.rs`); viewport captures shapes and renders an edited-splats override; the viewer-window header grows a tool bar; export prefers the edited model.

**Tech Stack:** Rust, gtk4-rs 0.11 (v4_14), libadwaita 0.9, burn (tracel-ai git main — same pin as `burn-wgpu` already in the workspace), brush @ 3b80985, glam.

## Global Constraints

- brush pinned at rev `3b80985`; do not touch the pin.
- Any new `burn` dependency must be `{ git = "https://github.com/tracel-ai/burn", branch = "main" }` — the same tree brush/burn-wgpu use (Cargo.lock already resolves it; the graph must stay on ONE burn tree).
- Keep the existing Cargo.toml dependency-pin comments intact.
- No code comments in new code (project convention as of commit 3703471) — self-explanatory naming instead. Cargo.toml pin comments are the only exception.
- `cargo fmt --all && cargo clippy --workspace --all-targets` must stay clean after every task.
- Never touch `~/Pictures/Testing` directly; smoke runs use a symlinked temp copy (see Task 7).
- Selection is through-model (any depth). Shift adds, Ctrl subtracts, plain drag replaces.
- Highlight color: orange `[1.0, 0.6, 0.1]`.
- Deleting every splat is blocked; at least one must remain.

---

### Task 1: `og-viewer::selection` — screen-space selection math

**Files:**
- Create: `crates/og-viewer/src/selection.rs`
- Modify: `crates/og-viewer/src/lib.rs` (add `pub mod selection;` and re-export)

**Interfaces:**
- Consumes: `brush_render::camera::Camera` (fields `fov_x`, `fov_y`: f64; method `world_to_local() -> Affine3A-like into Mat4`), `og_viewer::CameraRig` (tests only).
- Produces: `pub enum ScreenShape { Rect { min: Vec2, max: Vec2 }, Ellipse { center: Vec2, radii: Vec2 }, Lasso(Vec<Vec2>), Brush { stroke: Vec<Vec2>, radius: f32 } }` and `pub fn select(means: &[Vec3], cam: &Camera, viewport_px: Vec2, shape: &ScreenShape) -> Vec<u32>`. All coordinates in pixels, origin top-left, y down.

- [ ] **Step 1: Write the failing tests**

`crates/og-viewer/src/selection.rs` (module skeleton with tests; implementation stubs `todo!()` NOT allowed — write tests first in the same file, then implement):

```rust
use brush_render::camera::Camera;
use glam::{Mat4, Vec2, Vec3};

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
```

- [ ] **Step 2: Run tests to verify they fail to compile**

Run: `cargo test -p og-viewer selection 2>&1 | head -20`
Expected: compile error — `ScreenShape`, `select`, `project_to_pixels` not found.

- [ ] **Step 3: Implement**

Add above the tests in `selection.rs`:

```rust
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
```

Note on y convention: brush's `Camera` is COLMAP-style — local +Y points down — so `(ndc.y * 0.5 + 0.5) * h` already yields top-left-origin pixel y. `point_above_target_projects_to_upper_half` locks this; if it fails with `px.y > 400`, the convention is inverted — fix by `(0.5 - ndc.y * 0.5) * h`, do NOT weaken the test.

In `crates/og-viewer/src/lib.rs` add:

```rust
pub mod selection;
```

and to the existing re-export list add `selection::ScreenShape`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-viewer selection`
Expected: all 7 tests PASS.

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add crates/og-viewer/src/selection.rs crates/og-viewer/src/lib.rs
git commit -m "feat(viewer): screen-space splat selection shapes"
```

---

### Task 2: `og-train::edit` — GPU keep-rows and tint ops

**Files:**
- Modify: `Cargo.toml` (workspace deps: add `burn = { git = "https://github.com/tracel-ai/burn", branch = "main" }` next to the existing `burn-wgpu` line, keeping its pin comment intact)
- Modify: `crates/og-train/Cargo.toml` (add `burn = { workspace = true }`; dev-dependency `burn-wgpu = { workspace = true }`)
- Create: `crates/og-train/src/edit.rs`
- Modify: `crates/og-train/src/lib.rs` (add `pub mod edit;`)
- Create: `crates/og-train/tests/edit_gpu.rs`

**Interfaces:**
- Consumes: `brush_render::Splats` (fields `transforms: Param<Tensor<2>>` `[N,10]`, `sh_coeffs: Param<Tensor<3>>` `[N,C,3]`, `raw_opacities: Param<Tensor<1>>` `[N]`, `min_scale: Option<Tensor<1>>`; methods `device()`, `num_splats()`, `bake_min_scale()`).
- Produces: `pub fn keep_rows(splats: &Splats, keep: &[i32]) -> Splats` (bakes min_scale, then gathers rows), `pub fn tint_rows(splats: &Splats, selected: &[bool], color: [f32; 3]) -> Splats` (`selected.len()` must equal current splat count; sets SH DC band of selected rows to `color`, zeroes their higher bands), `pub const HIGHLIGHT_COLOR: [f32; 3] = [1.0, 0.6, 0.1];`.

- [ ] **Step 1: Write the failing GPU test**

`crates/og-train/tests/edit_gpu.rs`:

```rust
use brush_render::Splats;
use brush_render::gaussian_splats::SplatRenderMode;

fn test_splats(n: usize, device: &burn::tensor::Device) -> Splats {
    let pos: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let rot: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let scale: Vec<f32> = vec![0.0; n * 3];
    let coeffs: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.5, 0.5]).collect();
    let opac: Vec<f32> = vec![0.5; n];
    Splats::from_raw(pos, rot, scale, coeffs, opac, SplatRenderMode::Default, device)
}

#[tokio::test]
#[ignore = "requires a GPU"]
async fn keep_rows_gathers_and_tint_recolors_dc() {
    og_train::burn_init_setup().await;
    let device: burn_wgpu::WgpuDevice = Default::default();
    let device = device.into();
    let splats = test_splats(5, &device);

    let kept = og_train::edit::keep_rows(&splats, &[0, 2, 4]);
    assert_eq!(kept.num_splats(), 3);
    let means: Vec<f32> = kept
        .means()
        .into_data_async()
        .await
        .expect("means readback")
        .into_vec()
        .expect("means f32");
    assert_eq!(
        means,
        vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0]
    );

    let tinted = og_train::edit::tint_rows(&kept, &[false, true, false], [1.0, 0.6, 0.1]);
    assert_eq!(tinted.num_splats(), 3);
    let sh: Vec<f32> = tinted
        .sh_coeffs
        .val()
        .into_data_async()
        .await
        .expect("sh readback")
        .into_vec()
        .expect("sh f32");
    const SH_C0: f32 = 0.282_094_79;
    assert!((sh[0] - 0.0).abs() < 1e-5, "row0 dc untouched, got {}", sh[0]);
    assert!(
        (sh[3] - (1.0 - 0.5) / SH_C0).abs() < 1e-4,
        "row1 dc.r = {}",
        sh[3]
    );
    assert!(
        (sh[4] - (0.6 - 0.5) / SH_C0).abs() < 1e-4,
        "row1 dc.g = {}",
        sh[4]
    );
    assert!((sh[6] - 4.0).abs() < 1e-5, "row2 dc untouched, got {}", sh[6]);
}
```

`from_raw` with `coeffs` of 3 per splat gives `C = 1` (DC only), so flat sh layout is `[n, 1, 3]` → index `row * 3 + channel`. `means()` is a `Splats` method slicing transforms columns 0..3.

- [ ] **Step 2: Verify it fails to compile**

Run: `cargo test -p og-train --test edit_gpu 2>&1 | head -10`
Expected: compile error — `og_train::edit` not found.

- [ ] **Step 3: Add deps and implement**

Root `Cargo.toml`, in `[workspace.dependencies]` directly under the existing `burn-wgpu` entry (do not touch its comment):

```toml
burn = { git = "https://github.com/tracel-ai/burn", branch = "main" }
```

`crates/og-train/Cargo.toml`: add `burn = { workspace = true }` to `[dependencies]` and `burn-wgpu = { workspace = true }` plus `tokio = { workspace = true, features = ["macros", "rt"] }` (if the macros feature is not already unified) to `[dev-dependencies]`.

`crates/og-train/src/edit.rs`:

```rust
use brush_render::Splats;
use burn::tensor::{Tensor, TensorData};

pub const HIGHLIGHT_COLOR: [f32; 3] = [1.0, 0.6, 0.1];

const SH_C0: f32 = 0.282_094_79;

pub fn keep_rows(splats: &Splats, keep: &[i32]) -> Splats {
    let device = splats.device();
    let mut splats = splats.clone().bake_min_scale();
    let keep_tensor = Tensor::from_data(TensorData::new(keep.to_vec(), [keep.len()]), &device);
    splats.transforms = splats.transforms.map(|t| t.select(0, keep_tensor.clone()));
    splats.sh_coeffs = splats.sh_coeffs.map(|c| c.select(0, keep_tensor.clone()));
    splats.raw_opacities = splats
        .raw_opacities
        .map(|o| o.select(0, keep_tensor.clone()));
    splats
}

pub fn tint_rows(splats: &Splats, selected: &[bool], color: [f32; 3]) -> Splats {
    let n = splats.num_splats() as usize;
    assert_eq!(selected.len(), n, "selection mask length mismatch");
    let device = splats.device();
    let [_, coeffs, _] = splats.sh_coeffs.dims();

    let mask_data: Vec<f32> = selected.iter().map(|s| f32::from(u8::from(*s))).collect();
    let mask: Tensor<3> = Tensor::from_data(TensorData::new(mask_data, [n, 1, 1]), &device);
    let inv_mask = mask.clone().mul_scalar(-1.0).add_scalar(1.0);

    let mut desired = vec![0.0f32; coeffs * 3];
    for (ch, c) in color.iter().enumerate() {
        desired[ch] = (c - 0.5) / SH_C0;
    }
    let desired: Tensor<3> = Tensor::from_data(TensorData::new(desired, [1, coeffs, 3]), &device);

    let mut splats = splats.clone();
    splats.sh_coeffs = splats
        .sh_coeffs
        .map(|sh| sh * inv_mask + desired * mask);
    splats
}
```

If `Param::map`'s closure only receives the tensor by value and the captured tensors complain about moves, clone `inv_mask`/`desired`/`mask` into the closure. If burn's broadcasting rejects `[1,C,3] * [N,1,1]`, expand explicitly: `mask.expand([n, coeffs, 3])` and `desired.expand([n, coeffs, 3])` — the ignored GPU test is the arbiter.

`crates/og-train/src/lib.rs`: add `pub mod edit;`.

- [ ] **Step 4: Compile-check, then run the GPU test**

Run: `cargo test -p og-train --test edit_gpu` (expected: `0 passed; 1 ignored`)
Run: `cargo test -p og-train --test edit_gpu -- --ignored --nocapture`
Expected: PASS on this machine (GPU present). If `burn_init_setup` + `WgpuDevice::default()` panics about an uninitialized device, mirror the device bootstrap used by `apps/opengaussian/src/window.rs::debug_random_splats` (Viewer-created device) by instead calling `og_viewer::Viewer::new()` — but that inverts the dep direction, so the correct fallback is `og_train::burn_init_device(...)` with an adapter obtained via a plain wgpu instance as `crates/og-viewer/src/renderer.rs::Viewer::new` does; copy that bootstrap into the test file.

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add Cargo.toml Cargo.lock crates/og-train
git commit -m "feat(train): GPU keep-rows and selection-tint splat ops"
```

---

### Task 3: og-train helpers — means readback and direct-Splats export

**Files:**
- Modify: `crates/og-train/src/session.rs`
- Modify: `crates/og-train/src/lib.rs` (re-exports)

**Interfaces:**
- Consumes: existing `read_raw_splats(splats: Splats) -> anyhow::Result<RawSplats>` (private, `session.rs:150`), `export_ply_from(view, path)` (`session.rs:116`).
- Produces: `pub async fn splat_means(splats: &Splats) -> anyhow::Result<Vec<glam::Vec3>>`, `pub async fn export_ply_splats(splats: Splats, path: &Path) -> anyhow::Result<()>`, `pub async fn read_splats(splats: Splats) -> anyhow::Result<RawSplats>` (rename of `read_raw_splats`, now pub). Re-export all three from `lib.rs`.

- [ ] **Step 1: Write the failing unit test**

In `session.rs` `#[cfg(test)] mod tests`, nothing GPU-friendly exists for these (they need tensors); instead extend `crates/og-train/tests/edit_gpu.rs` with:

```rust
#[tokio::test]
#[ignore = "requires a GPU"]
async fn splat_means_reads_positions() {
    og_train::burn_init_setup().await;
    let device: burn_wgpu::WgpuDevice = Default::default();
    let device = device.into();
    let splats = test_splats(3, &device);
    let means = og_train::splat_means(&splats).await.expect("means");
    assert_eq!(
        means,
        vec![
            glam::Vec3::new(0.0, 0.0, 0.0),
            glam::Vec3::new(1.0, 0.0, 0.0),
            glam::Vec3::new(2.0, 0.0, 0.0),
        ]
    );
}
```

Add `glam = { workspace = true }` to og-train `[dev-dependencies]` if the compiler asks (og-train `[dependencies]` no longer has glam after commit 3703471; `splat_means` returning `glam::Vec3` re-adds it to `[dependencies]`).

- [ ] **Step 2: Verify compile failure**

Run: `cargo test -p og-train --test edit_gpu 2>&1 | head -5`
Expected: `splat_means` not found.

- [ ] **Step 3: Implement in `session.rs`**

Rename `read_raw_splats` to `read_splats`, make it `pub`, update its one caller (`read_splats_from`). Add:

```rust
pub async fn splat_means(splats: &Splats) -> anyhow::Result<Vec<glam::Vec3>> {
    let transforms: Vec<f32> = splats
        .transforms
        .val()
        .into_data_async()
        .await
        .map_err(|e| anyhow::anyhow!("fetching transforms from GPU: {e:?}"))?
        .into_vec()
        .map_err(|e| anyhow::anyhow!("converting transforms to f32: {e:?}"))?;
    Ok(transforms
        .chunks_exact(10)
        .map(|t| glam::Vec3::new(t[0], t[1], t[2]))
        .collect())
}

pub async fn export_ply_splats(splats: Splats, path: &Path) -> anyhow::Result<()> {
    let bytes = brush_serde::splat_to_ply(splats, None)
        .await
        .context("serializing splats to PLY")?;
    ...
}
```

For `export_ply_splats`, lift the body of `export_ply_from` (everything after `view.latest()`), and make `export_ply_from` delegate:

```rust
pub async fn export_ply_from(view: &SplatView, path: &Path) -> anyhow::Result<()> {
    let splats = view.latest().context("no splats to export")?;
    export_ply_splats(splats, path).await
}
```

(Match the existing error-context text in `session.rs:116-130` exactly when lifting; keep the same file-writing code.)

Add `glam = { workspace = true }` back to og-train `[dependencies]`. In `lib.rs` re-export: `pub use session::{TrainEvent, TrainSession, export_ply_from, export_ply_splats, read_splats, read_splats_from, splat_means};`.

- [ ] **Step 4: Run tests**

Run: `cargo test -p og-train` (unit tests pass) and `cargo test -p og-train --test edit_gpu -- --ignored` (GPU tests pass).

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add crates/og-train
git commit -m "feat(train): means readback and direct-Splats export helpers"
```

---

### Task 4: `SelectionState` + `SplatEditor` — app-side edit session

**Files:**
- Create: `apps/opengaussian/src/splat_editor.rs`
- Modify: `apps/opengaussian/src/main.rs` (add `mod splat_editor;` alongside the existing mod list)

**Interfaces:**
- Consumes: `og_viewer::selection::{select, ScreenShape}`, `og_train::edit::{keep_rows, tint_rows, HIGHLIGHT_COLOR}`, `og_train::Splats`, `brush_render::camera::Camera` (via `og_viewer` — import as `og_viewer::Camera` if re-exported, else `brush_render::camera::Camera`; check `crates/og-viewer/src/lib.rs` re-exports and use whichever exists).
- Produces:
  - `pub enum SelectMode { Replace, Add, Subtract }`
  - `pub struct SelectionState` with `new(means: Vec<Vec3>)`, `apply_shape(&mut self, shape: &ScreenShape, cam: &Camera, viewport_px: Vec2, mode: SelectMode)`, `invert(&mut self)`, `clear_selection(&mut self)`, `delete_selection(&mut self) -> bool`, `undo(&mut self) -> bool`, `selection_len(&self) -> usize`, `splat_count(&self) -> usize`, `has_edits(&self) -> bool`, `alive_indices(&self) -> Vec<i32>`, `selected_flags_for_alive(&self) -> Vec<bool>`
  - `pub struct SplatEditor { pub base: Splats, pub state: SelectionState }` with `render_splats(&self) -> Splats` and `export_splats(&self) -> Splats`

- [ ] **Step 1: Write the failing tests**

In `splat_editor.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3};
    use og_viewer::CameraRig;

    fn grid_state() -> SelectionState {
        let means = (0..10).map(|i| Vec3::new(i as f32 * 0.1 - 0.45, 0.0, 0.0)).collect();
        SelectionState::new(means)
    }

    fn full_shape() -> ScreenShape {
        ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(800.0, 800.0),
        }
    }

    fn cam() -> Camera {
        CameraRig::default().to_camera(1.0)
    }

    const VP: Vec2 = Vec2::new(800.0, 800.0);

    #[test]
    fn replace_add_subtract_modes() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        assert_eq!(s.selection_len(), 10);
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Subtract);
        assert_eq!(s.selection_len(), 0);
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Add);
        assert_eq!(s.selection_len(), 10);
        s.apply_shape(
            &ScreenShape::Rect { min: Vec2::ZERO, max: Vec2::ZERO },
            &cam(),
            VP,
            SelectMode::Replace,
        );
        assert_eq!(s.selection_len(), 0);
    }

    #[test]
    fn invert_flips_only_alive() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        s.invert();
        assert_eq!(s.selection_len(), 0);
        s.invert();
        assert_eq!(s.selection_len(), 10);
    }

    #[test]
    fn delete_and_undo_round_trip() {
        let mut s = grid_state();
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        s.invert();
        assert!(!s.delete_selection(), "empty selection deletes nothing");
        s.invert();
        assert!(!s.delete_selection(), "deleting all splats is blocked");
        s.clear_selection();

        let half = ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(400.0, 800.0),
        };
        s.apply_shape(&half, &cam(), VP, SelectMode::Replace);
        let n = s.selection_len();
        assert!(n > 0 && n < 10);
        assert!(s.delete_selection());
        assert_eq!(s.splat_count(), 10 - n);
        assert_eq!(s.selection_len(), 0);
        assert!(s.has_edits());
        assert_eq!(s.alive_indices().len(), 10 - n);

        assert!(s.undo());
        assert_eq!(s.splat_count(), 10);
        assert!(!s.has_edits());
        assert!(!s.undo());
    }

    #[test]
    fn selected_flags_align_with_alive_rows() {
        let mut s = SelectionState::new(vec![
            Vec3::new(-0.3, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, 0.0, 0.0),
        ]);
        let left = ScreenShape::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(400.0, 800.0),
        };
        s.apply_shape(&left, &cam(), VP, SelectMode::Replace);
        assert!(s.delete_selection());
        s.apply_shape(&full_shape(), &cam(), VP, SelectMode::Replace);
        let flags = s.selected_flags_for_alive();
        assert_eq!(flags.len(), s.splat_count());
        assert!(flags.iter().all(|f| *f));
    }
}
```

Note which x maps left: with the default rig (camera at +Z looking at origin), world −X projects to pixel x < 400 only if the camera's right axis is −X. Don't assume — the test only requires *some* strict subset selected (`n > 0 && n < 10`), which holds either way for the half-screen rect.

- [ ] **Step 2: Verify compile failure**

Run: `cargo test -p opengaussian splat_editor 2>&1 | head -10`
Expected: types not found.

- [ ] **Step 3: Implement**

```rust
use glam::{Vec2, Vec3};
use og_train::Splats;
use og_viewer::selection::{ScreenShape, select};

use brush_render::camera::Camera;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SelectMode {
    Replace,
    Add,
    Subtract,
}

pub struct SelectionState {
    means: Vec<Vec3>,
    alive: Vec<bool>,
    selected: Vec<bool>,
    undo_stack: Vec<Vec<u32>>,
}

impl SelectionState {
    pub fn new(means: Vec<Vec3>) -> Self {
        let n = means.len();
        Self {
            means,
            alive: vec![true; n],
            selected: vec![false; n],
            undo_stack: Vec::new(),
        }
    }

    pub fn apply_shape(
        &mut self,
        shape: &ScreenShape,
        cam: &Camera,
        viewport_px: Vec2,
        mode: SelectMode,
    ) {
        if mode == SelectMode::Replace {
            self.selected.fill(false);
        }
        for i in select(&self.means, cam, viewport_px, shape) {
            let i = i as usize;
            if self.alive[i] {
                self.selected[i] = mode != SelectMode::Subtract;
            }
        }
    }

    pub fn invert(&mut self) {
        for (sel, alive) in self.selected.iter_mut().zip(&self.alive) {
            if *alive {
                *sel = !*sel;
            }
        }
    }

    pub fn clear_selection(&mut self) {
        self.selected.fill(false);
    }

    pub fn delete_selection(&mut self) -> bool {
        let doomed: Vec<u32> = self
            .selected
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (*s && self.alive[i]).then_some(i as u32))
            .collect();
        if doomed.is_empty() || doomed.len() >= self.splat_count() {
            return false;
        }
        for &i in &doomed {
            self.alive[i as usize] = false;
            self.selected[i as usize] = false;
        }
        self.undo_stack.push(doomed);
        true
    }

    pub fn undo(&mut self) -> bool {
        let Some(restored) = self.undo_stack.pop() else {
            return false;
        };
        for i in restored {
            self.alive[i as usize] = true;
        }
        true
    }

    pub fn selection_len(&self) -> usize {
        self.selected.iter().filter(|s| **s).count()
    }

    pub fn splat_count(&self) -> usize {
        self.alive.iter().filter(|a| **a).count()
    }

    pub fn has_edits(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn alive_indices(&self) -> Vec<i32> {
        self.alive
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.then_some(i as i32))
            .collect()
    }

    pub fn selected_flags_for_alive(&self) -> Vec<bool> {
        self.alive
            .iter()
            .zip(&self.selected)
            .filter_map(|(a, s)| a.then_some(*s))
            .collect()
    }
}

pub struct SplatEditor {
    pub base: Splats,
    pub state: SelectionState,
}

impl SplatEditor {
    pub fn render_splats(&self) -> Splats {
        let kept = og_train::edit::keep_rows(&self.base, &self.state.alive_indices());
        if self.state.selection_len() == 0 {
            return kept;
        }
        og_train::edit::tint_rows(
            &kept,
            &self.state.selected_flags_for_alive(),
            og_train::edit::HIGHLIGHT_COLOR,
        )
    }

    pub fn export_splats(&self) -> Splats {
        if self.state.has_edits() {
            og_train::edit::keep_rows(&self.base, &self.state.alive_indices())
        } else {
            self.base.clone()
        }
    }
}
```

The app crate already depends on `brush-render` (used by `window.rs` debug actions) — check `apps/opengaussian/Cargo.toml` and add it if missing.

- [ ] **Step 4: Run tests**

Run: `cargo test -p opengaussian splat_editor`
Expected: 4 tests PASS.

- [ ] **Step 5: fmt, clippy, commit**

```bash
cargo fmt --all && cargo clippy --workspace --all-targets
git add apps/opengaussian/src/splat_editor.rs apps/opengaussian/src/main.rs apps/opengaussian/Cargo.toml
git commit -m "feat(ui): splat edit session state machine"
```

---

### Task 5: Viewport — tool mode, shape capture, marquee, edited-splats override

**Files:**
- Modify: `apps/opengaussian/src/viewport.rs`

**Interfaces:**
- Consumes: `og_viewer::selection::ScreenShape`, `crate::splat_editor::SelectMode`, existing viewport internals (`rig`, `on_tick`, `drag_gesture` helper, `snapshot` impl, `RenderRequest`).
- Produces (new public API on `Viewport`):
  - `#[derive(Clone, Copy, PartialEq, Eq)] pub enum CleanupTool { Rect, Ellipse, Lasso, Brush }` (declare in `viewport.rs`, re-used by viewer_window)
  - `pub fn set_active_tool(&self, tool: Option<CleanupTool>)` / `pub fn active_tool(&self) -> Option<CleanupTool>`
  - `pub fn connect_shape_captured(&self, f: impl Fn(ScreenShape, brush_render::camera::Camera, glam::Vec2, crate::splat_editor::SelectMode) + 'static)`
  - `pub fn set_edited_splats(&self, splats: Option<og_train::Splats>)` — render precedence: edited > live view > debug
  - `pub const BRUSH_RADIUS: f64 = 30.0;`

- [ ] **Step 1: Add state and API**

In `mod imp` struct add:

```rust
pub active_tool: Cell<Option<super::CleanupTool>>,
pub tool_points: RefCell<Vec<(f64, f64)>>,
pub edited_splats: RefCell<Option<Box<Splats>>>,
pub shape_captured: RefCell<Option<Box<dyn Fn(ScreenShape, Camera, glam::Vec2, SelectMode)>>>,
```

with imports `use brush_render::camera::Camera;`, `use og_viewer::selection::ScreenShape;`, `use crate::splat_editor::SelectMode;`.

Public API on `Viewport`:

```rust
pub fn set_active_tool(&self, tool: Option<CleanupTool>) {
    self.imp().active_tool.set(tool);
    self.imp().tool_points.borrow_mut().clear();
    self.queue_draw();
}

pub fn active_tool(&self) -> Option<CleanupTool> {
    self.imp().active_tool.get()
}

pub fn connect_shape_captured(
    &self,
    f: impl Fn(ScreenShape, Camera, glam::Vec2, SelectMode) + 'static,
) {
    *self.imp().shape_captured.borrow_mut() = Some(Box::new(f));
}

pub fn set_edited_splats(&self, splats: Option<og_train::Splats>) {
    *self.imp().edited_splats.borrow_mut() = splats.map(Box::new);
    self.imp().needs_render.set(true);
}
```

- [ ] **Step 2: Route the primary drag**

In `setup_input`, the primary `drag_gesture` closure currently orbits/pans. Change it to check the tool first:

```rust
let orbit = drag_gesture(obj.as_ref(), gdk::BUTTON_PRIMARY, |obj, gesture, dx, dy| {
    let imp = obj.imp();
    if imp.active_tool.get().is_some() {
        if let Some((sx, sy)) = gesture.start_point() {
            let (ox, oy) = gesture.offset().unwrap_or((0.0, 0.0));
            imp.tool_points.borrow_mut().push((sx + ox, sy + oy));
            obj.queue_draw();
        }
        return;
    }
    ...existing shift-pan / orbit body...
});
```

`drag_gesture`'s `on_delta` closure signature already passes `gesture`; `dx`/`dy` go unused in the tool branch (prefix with `_` only if clippy complains — they are used by the orbit branch).

Add drag-end handling: `connect_drag_end` is not currently wired in `drag_gesture`. Extend `drag_gesture` with an optional end hook OR (simpler, avoids touching the shared helper) add a separate `connect_drag_end` on the returned gesture in `setup_input`:

```rust
orbit.connect_drag_end(clone!(
    #[weak]
    obj,
    move |gesture, _, _| {
        let imp = obj.imp();
        let Some(tool) = imp.active_tool.get() else { return };
        let points = std::mem::take(&mut *imp.tool_points.borrow_mut());
        obj.queue_draw();
        let Some(shape) = shape_from_points(tool, &points) else { return };
        let state = gesture.current_event_state();
        let mode = if state.contains(gdk::ModifierType::SHIFT_MASK) {
            SelectMode::Add
        } else if state.contains(gdk::ModifierType::CONTROL_MASK) {
            SelectMode::Subtract
        } else {
            SelectMode::Replace
        };
        let scale = obj.scale_factor() as f32;
        let (w, h) = (obj.width() as f32 * scale.max(1.0), obj.height() as f32 * scale.max(1.0));
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let cam = imp.rig.get().to_camera(w / h);
        let viewport_px = glam::Vec2::new(w, h);
        if let Some(cb) = imp.shape_captured.borrow().as_ref() {
            cb(shape, cam, viewport_px, mode);
        }
    }
));
```

`shape_from_points` (free fn in `viewport.rs`) converts logical points to a physical-pixel `ScreenShape` (multiply every coordinate by `scale_factor` so shapes match the physical render size used for the camera):

```rust
fn shape_from_points(tool: CleanupTool, points: &[(f64, f64)]) -> Option<ScreenShape> {
    let scale = 1.0;
    let pts: Vec<glam::Vec2> = points
        .iter()
        .map(|(x, y)| glam::Vec2::new(*x as f32, *y as f32))
        .collect();
    let (first, last) = (*pts.first()?, *pts.last()?);
    let shape = match tool {
        CleanupTool::Rect => ScreenShape::Rect {
            min: first.min(last),
            max: first.max(last),
        },
        CleanupTool::Ellipse => ScreenShape::Ellipse {
            center: (first + last) / 2.0,
            radii: ((last - first) / 2.0).abs(),
        },
        CleanupTool::Lasso => {
            if pts.len() < 3 {
                return None;
            }
            ScreenShape::Lasso(pts)
        }
        CleanupTool::Brush => ScreenShape::Brush {
            stroke: pts,
            radius: Viewport::BRUSH_RADIUS as f32,
        },
    };
    let _ = scale;
    Some(shape)
}
```

then scale in the drag-end handler instead: build the shape from logical points, and scale it there with a small helper `fn scale_shape(shape: ScreenShape, k: f32) -> ScreenShape` multiplying every Vec2 and the brush radius by `k`. (Drawing uses logical points; selection uses the scaled copy. Keep `shape_from_points` purely logical and delete the vestigial `scale` local above — final code must not contain it.)

```rust
fn scale_shape(shape: ScreenShape, k: f32) -> ScreenShape {
    match shape {
        ScreenShape::Rect { min, max } => ScreenShape::Rect { min: min * k, max: max * k },
        ScreenShape::Ellipse { center, radii } => ScreenShape::Ellipse {
            center: center * k,
            radii: radii * k,
        },
        ScreenShape::Lasso(pts) => ScreenShape::Lasso(pts.into_iter().map(|p| p * k).collect()),
        ScreenShape::Brush { stroke, radius } => ScreenShape::Brush {
            stroke: stroke.into_iter().map(|p| p * k).collect(),
            radius: radius * k,
        },
    }
}
```

- [ ] **Step 3: Marquee drawing in `snapshot`**

Extend `WidgetImpl::snapshot` after the texture append. Draw with `gtk::gsk`:

```rust
let points = self.tool_points.borrow();
if let (Some(tool), true) = (self.active_tool.get(), points.len() >= 2) {
    let first = points[0];
    let last = *points.last().expect("len checked");
    let builder = gsk::PathBuilder::new();
    match tool {
        super::CleanupTool::Rect => {
            let rect = graphene::Rect::new(
                first.0.min(last.0) as f32,
                first.1.min(last.1) as f32,
                (last.0 - first.0).abs() as f32,
                (last.1 - first.1).abs() as f32,
            );
            builder.add_rect(&rect);
        }
        super::CleanupTool::Ellipse => {
            let center = graphene::Point::new(
                ((first.0 + last.0) / 2.0) as f32,
                ((first.1 + last.1) / 2.0) as f32,
            );
            let (rx, ry) = (
                ((last.0 - first.0) / 2.0).abs() as f32,
                ((last.1 - first.1) / 2.0).abs() as f32,
            );
            add_ellipse(&builder, center, rx, ry);
        }
        super::CleanupTool::Lasso => {
            builder.move_to(first.0 as f32, first.1 as f32);
            for p in points.iter().skip(1) {
                builder.line_to(p.0 as f32, p.1 as f32);
            }
            builder.close();
        }
        super::CleanupTool::Brush => {
            builder.move_to(first.0 as f32, first.1 as f32);
            for p in points.iter().skip(1) {
                builder.line_to(p.0 as f32, p.1 as f32);
            }
            builder.add_circle(
                &graphene::Point::new(last.0 as f32, last.1 as f32),
                super::Viewport::BRUSH_RADIUS as f32,
            );
        }
    }
    let path = builder.to_path();
    let stroke = gsk::Stroke::new(1.5);
    snapshot.append_stroke(&path, &stroke, &gdk::RGBA::new(1.0, 1.0, 1.0, 0.9));
}
```

`add_ellipse` free fn via four cubic segments (kappa):

```rust
fn add_ellipse(builder: &gsk::PathBuilder, c: graphene::Point, rx: f32, ry: f32) {
    const K: f32 = 0.552_284_75;
    let (x, y) = (c.x(), c.y());
    builder.move_to(x + rx, y);
    builder.cubic_to(x + rx, y + K * ry, x + K * rx, y + ry, x, y + ry);
    builder.cubic_to(x - K * rx, y + ry, x - rx, y + K * ry, x - rx, y);
    builder.cubic_to(x - rx, y - K * ry, x - K * rx, y - ry, x, y - ry);
    builder.cubic_to(x + K * rx, y - ry, x + rx, y - K * ry, x + rx, y);
    builder.close();
}
```

Import `gtk::gsk` alongside the existing `gtk::{gdk, glib, graphene}` import. If `gsk` is not re-exported by gtk4-rs at that path, use `use gtk4::gsk;`.

- [ ] **Step 4: Edited-splats render precedence**

In `on_tick`, the splat pick becomes:

```rust
let splats = self
    .show_splats
    .get()
    .then(|| {
        self.edited_splats
            .borrow()
            .as_deref()
            .cloned()
            .or_else(|| {
                self.splat_view
                    .borrow()
                    .as_ref()
                    .and_then(|view| view.latest())
            })
            .or_else(|| self.debug_splats.borrow().as_deref().cloned())
    })
    .flatten();
```

Also: while `edited_splats` is Some, the live-view liveness check must not force continuous re-render — change `let live_view = self.splat_view.borrow().is_some();` to `let live_view = self.splat_view.borrow().is_some() && self.edited_splats.borrow().is_none();` (edited model is static; render only on `needs_render`).

- [ ] **Step 5: Build, unit tests, commit**

Run: `cargo clippy --workspace --all-targets && cargo test -p opengaussian`
Expected: clean, all tests pass.

```bash
cargo fmt --all
git add apps/opengaussian/src/viewport.rs
git commit -m "feat(ui): viewport selection tools, marquee, edited-splat override"
```

---

### Task 6: Viewer-window toolbar + Window edit-session plumbing

**Files:**
- Modify: `apps/opengaussian/src/viewer_window.rs`
- Modify: `apps/opengaussian/src/window.rs`

**Interfaces:**
- Consumes: Task 4 (`SplatEditor`, `SelectionState`, `SelectMode`), Task 5 (`CleanupTool`, `set_active_tool`, `connect_shape_captured`, `set_edited_splats`), Task 3 (`og_train::splat_means`), existing `win.viewport()`, `win.viewer_window_slot()`, `crate::runtime()`.
- Produces (on `Window`):
  - imp fields: `pub splat_editor: Rc<RefCell<Option<crate::splat_editor::SplatEditor>>>`, `pub splats_editable: Cell<bool>`, `pub cleanup_bar: RefCell<Option<crate::viewer_window::CleanupBar>>`
  - `pub fn set_splats_editable(&self, editable: bool)` — stores flag; when turning false discards the edit session (`discard_cleanup_session`) ; refreshes the bar
  - `pub fn splats_editable(&self) -> bool`
  - `pub fn splat_editor(&self) -> Rc<RefCell<Option<crate::splat_editor::SplatEditor>>>`
  - `pub fn ensure_cleanup_session(&self)` — async snapshot: `view.latest()` + `bake_min_scale()` + `splat_means`, then installs `SplatEditor` and refreshes
  - `pub fn cleanup_changed(&self)` — pushes `render_splats()` (or `None` when session gone) into the viewport, refreshes bar sensitivity
  - `pub fn discard_cleanup_session(&self)` — clears editor, clears viewport override + active tool, refreshes bar
  - `pub fn cleanup_export_splats(&self) -> Option<og_train::Splats>` — `Some(editor.export_splats())` only when a session exists AND `has_edits()`
- Produces (in `viewer_window.rs`): `pub struct CleanupBar { pub tools: Vec<(CleanupTool, gtk::ToggleButton)>, pub invert: gtk::Button, pub deselect: gtk::Button, pub undo: gtk::Button, pub delete: gtk::Button }` with `pub fn refresh(&self, win: &crate::window::Window)`.

- [ ] **Step 1: Window plumbing**

Add the imp fields (with `use std::rc::Rc;` already imported). `Default` derive handles them. Methods on `Window`:

```rust
pub fn splats_editable(&self) -> bool {
    self.imp().splats_editable.get()
}

pub fn set_splats_editable(&self, editable: bool) {
    self.imp().splats_editable.set(editable);
    if !editable {
        self.discard_cleanup_session();
    }
    self.refresh_cleanup_bar();
}

pub fn splat_editor(&self) -> Rc<RefCell<Option<crate::splat_editor::SplatEditor>>> {
    self.imp().splat_editor.clone()
}

fn refresh_cleanup_bar(&self) {
    if let Some(bar) = self.imp().cleanup_bar.borrow().as_ref() {
        bar.refresh(self);
    }
}

pub fn ensure_cleanup_session(&self) {
    if self.imp().splat_editor.borrow().is_some() {
        return;
    }
    let Some(view) = self
        .train_session()
        .borrow()
        .as_ref()
        .map(|s| s.splats())
    else {
        return;
    };
    let Some(splats) = view.latest() else {
        self.show_toast("No splats to clean up yet");
        return;
    };
    let splats = splats.bake_min_scale();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let means_splats = splats.clone();
    crate::runtime().spawn(async move {
        let _ = tx.send(og_train::splat_means(&means_splats).await);
    });
    let win = self.clone();
    glib::spawn_future_local(async move {
        let Some(result) = rx.recv().await else { return };
        match result {
            Ok(means) => {
                let means: Vec<glam::Vec3> = means;
                *win.imp().splat_editor.borrow_mut() = Some(crate::splat_editor::SplatEditor {
                    base: splats,
                    state: crate::splat_editor::SelectionState::new(means),
                });
                win.cleanup_changed();
            }
            Err(e) => {
                tracing::error!("cleanup snapshot failed: {e:#}");
                win.show_toast("Could not read the model for cleanup");
                win.viewport().set_active_tool(None);
                win.refresh_cleanup_bar();
            }
        }
    });
}

pub fn cleanup_changed(&self) {
    let render = self
        .imp()
        .splat_editor
        .borrow()
        .as_ref()
        .map(|e| e.render_splats());
    self.viewport().set_edited_splats(render);
    self.refresh_cleanup_bar();
}

pub fn discard_cleanup_session(&self) {
    self.imp().splat_editor.borrow_mut().take();
    self.viewport().set_edited_splats(None);
    self.viewport().set_active_tool(None);
    self.refresh_cleanup_bar();
}

pub fn cleanup_export_splats(&self) -> Option<og_train::Splats> {
    self.imp()
        .splat_editor
        .borrow()
        .as_ref()
        .filter(|e| e.state.has_edits())
        .map(|e| e.export_splats())
}
```

Also in `set_project` (`window.rs:199`) add `self.discard_cleanup_session();` next to the existing `train_session take()`, and `self.set_splats_editable(false);`.

Check `TrainSession` for a `splats()` method returning the `SplatView`/`Slot` — `crates/og-train/src/session.rs:91` has `pub fn splats(&self) -> Slot<Splats>`. `Slot::latest()` exists (used in `on_tick`).

- [ ] **Step 2: Shape-captured wiring**

In `imp::Window::constructed` (after the viewport gpu-name connect), wire:

```rust
self.viewport.connect_shape_captured(clone!(
    #[weak]
    obj,
    move |shape, cam, viewport_px, mode| {
        let editor = obj.imp().splat_editor.clone();
        let mut editor = editor.borrow_mut();
        let Some(editor) = editor.as_mut() else {
            obj.ensure_cleanup_session();
            return;
        };
        editor.state.apply_shape(&shape, &cam, viewport_px, mode);
        drop(editor);
        obj.cleanup_changed();
    }
));
```

(First shape while the snapshot is still loading is dropped — acceptable; the session load is triggered on tool activation anyway, this is a fallback.)

- [ ] **Step 3: CleanupBar in `viewer_window.rs`**

```rust
pub struct CleanupBar {
    tools: Vec<(crate::viewport::CleanupTool, gtk::ToggleButton)>,
    invert: gtk::Button,
    deselect: gtk::Button,
    undo: gtk::Button,
    delete: gtk::Button,
}

impl CleanupBar {
    pub fn refresh(&self, win: &crate::window::Window) {
        let editable = win.splats_editable();
        let editor = win.splat_editor();
        let editor = editor.borrow();
        let (selection, edits) = editor
            .as_ref()
            .map(|e| (e.state.selection_len(), e.state.has_edits()))
            .unwrap_or((0, false));
        for (_, btn) in &self.tools {
            btn.set_sensitive(editable);
            if !editable {
                btn.set_active(false);
            }
        }
        self.invert.set_sensitive(editable && editor.is_some());
        self.deselect.set_sensitive(editable && selection > 0);
        self.undo.set_sensitive(editable && edits);
        self.delete.set_sensitive(editable && selection > 0);
        self.delete.set_tooltip_text(Some(&if selection > 0 {
            format!("Delete {selection} splats")
        } else {
            "Delete selected splats".to_string()
        }));
    }
}
```

Build it in `present` after the existing three layer toggles:

```rust
header.pack_start(&gtk::Separator::new(gtk::Orientation::Vertical));

let tool_defs = [
    (crate::viewport::CleanupTool::Rect, "selection-mode-symbolic", "Rectangle select"),
    (crate::viewport::CleanupTool::Ellipse, "media-record-symbolic", "Ellipse select"),
    (crate::viewport::CleanupTool::Lasso, "edit-cut-symbolic", "Lasso select"),
    (crate::viewport::CleanupTool::Brush, "applications-graphics-symbolic", "Brush select"),
];
let mut tools = Vec::new();
for (tool, icon, tip) in tool_defs {
    let btn = gtk::ToggleButton::new();
    btn.set_icon_name(icon);
    btn.set_tooltip_text(Some(tip));
    header.pack_start(&btn);
    tools.push((tool, btn));
}
for (tool, btn) in &tools {
    let others: Vec<gtk::ToggleButton> = tools
        .iter()
        .filter(|(t, _)| t != tool)
        .map(|(_, b)| b.clone())
        .collect();
    let tool = *tool;
    btn.connect_toggled(clone!(
        #[weak]
        win,
        move |btn| {
            if btn.is_active() {
                for other in &others {
                    other.set_active(false);
                }
                win.viewport().set_active_tool(Some(tool));
                win.ensure_cleanup_session();
            } else if win.viewport().active_tool() == Some(tool) {
                win.viewport().set_active_tool(None);
            }
        }
    ));
}

header.pack_start(&gtk::Separator::new(gtk::Orientation::Vertical));

let invert = gtk::Button::from_icon_name("edit-select-all-symbolic");
invert.set_tooltip_text(Some("Invert selection"));
invert.connect_clicked(clone!(
    #[weak]
    win,
    move |_| {
        if let Some(editor) = win.splat_editor().borrow_mut().as_mut() {
            editor.state.invert();
        }
        win.cleanup_changed();
    }
));
let deselect = gtk::Button::from_icon_name("edit-clear-symbolic");
deselect.set_tooltip_text(Some("Deselect all"));
deselect.connect_clicked(clone!(
    #[weak]
    win,
    move |_| {
        if let Some(editor) = win.splat_editor().borrow_mut().as_mut() {
            editor.state.clear_selection();
        }
        win.cleanup_changed();
    }
));
let undo = gtk::Button::from_icon_name("edit-undo-symbolic");
undo.set_tooltip_text(Some("Undo delete"));
undo.connect_clicked(clone!(
    #[weak]
    win,
    move |_| {
        let undone = win
            .splat_editor()
            .borrow_mut()
            .as_mut()
            .is_some_and(|e| e.state.undo());
        if undone {
            win.cleanup_changed();
        }
    }
));
let delete = gtk::Button::from_icon_name("user-trash-symbolic");
delete.add_css_class("destructive-action");
delete.connect_clicked(clone!(
    #[weak]
    win,
    move |_| {
        let deleted = win
            .splat_editor()
            .borrow_mut()
            .as_mut()
            .is_some_and(|e| e.state.delete_selection());
        if deleted {
            win.cleanup_changed();
        } else if win.splat_editor().borrow().is_some() {
            win.show_toast("At least one splat must remain");
        }
    }
));
for btn in [&invert, &deselect, &undo, &delete] {
    header.pack_start(btn);
}

let bar = CleanupBar { tools, invert, deselect, undo, delete };
bar.refresh(win);
*win.imp().cleanup_bar.borrow_mut() = Some(bar);
```

CAUTION on the delete-toast branch: it fires for both "empty selection" (button should be insensitive anyway) and "would delete everything". `refresh` keeps delete insensitive when selection is 0, so the toast in practice means "all splats selected" — the message is right for that case.

`CleanupBar` fields referenced from `refresh` are private to the struct — keep struct + impl in `viewer_window.rs` and the `pub struct` with private fields is fine since `refresh` is the only consumer.

On close-request (existing handler) add `win.imp().cleanup_bar.borrow_mut().take();` and `win.viewport().set_active_tool(None);` before `viewer_window_slot` take.

Note the existing `layer_toggle` calls take `&viewport` — the new code needs `win` in scope; `present(win: &crate::window::Window)` already has it.

- [ ] **Step 4: Shortcuts (Escape, Ctrl+Z)**

In `present`, extend the existing `ShortcutController` block:

```rust
shortcuts.add_shortcut(gtk::Shortcut::new(
    gtk::ShortcutTrigger::parse_string("Escape"),
    Some(gtk::CallbackAction::new(clone!(
        #[weak]
        win,
        #[upgrade_or]
        glib::Propagation::Proceed,
        move |_, _| {
            if win.viewport().active_tool().is_none() {
                return glib::Propagation::Proceed;
            }
            win.viewport().set_active_tool(None);
            if let Some(bar) = win.imp().cleanup_bar.borrow().as_ref() {
                for (_, btn) in &bar.tools {
                    btn.set_active(false);
                }
            }
            glib::Propagation::Stop
        }
    ))),
));
shortcuts.add_shortcut(gtk::Shortcut::new(
    gtk::ShortcutTrigger::parse_string("<Control>z"),
    Some(gtk::CallbackAction::new(clone!(
        #[weak]
        win,
        #[upgrade_or]
        glib::Propagation::Proceed,
        move |_, _| {
            let undone = win
                .splat_editor()
                .borrow_mut()
                .as_mut()
                .is_some_and(|e| e.state.undo());
            if undone {
                win.cleanup_changed();
            }
            glib::Propagation::Stop
        }
    ))),
));
```

`bar.tools` accessed from window.rs?? No — accessed here in viewer_window.rs where the field is visible. `gtk::Shortcut::new` takes `Option<_>` for both args in gtk4-rs 0.11 — match the existing Ctrl+W call's style (it passes the `parse_string` results directly; those return `Option`).

Untoggling via Escape triggers `connect_toggled` which calls `set_active_tool(None)` again — idempotent, fine.

- [ ] **Step 5: Build + manual check, commit**

Run: `cargo clippy --workspace --all-targets && cargo test -p opengaussian`
Then a quick visual check that the bar renders (icons may be theme-dependent):

```bash
for p in $(pgrep -x opengaussian); do case "$(readlink /proc/$p/exe)" in *OpenGaussian/target*) kill $p;; esac; done
cargo run -p opengaussian &
sleep 8 && kill %1
```

If an icon renders as broken/missing in the header, swap per this fallback table: Rect → `"edit-select-all-symbolic"`, Ellipse → `"radio-checked-symbolic"`, Lasso → `"input-tablet-symbolic"`, Brush → `"input-touchpad-symbolic"`.

```bash
cargo fmt --all
git add apps/opengaussian/src/viewer_window.rs apps/opengaussian/src/window.rs
git commit -m "feat(ui): splat cleanup toolbar in the 3D view"
```

---

### Task 7: Editable-state signal, resume guard, export integration, verification

**Files:**
- Modify: `apps/opengaussian/src/stages/train.rs`
- Modify: `apps/opengaussian/src/stages/export.rs`

**Interfaces:**
- Consumes: Task 6 (`win.set_splats_editable`, `win.cleanup_export_splats`, `win.discard_cleanup_session`, `win.splat_editor`), Task 3 (`og_train::export_ply_splats`, `og_train::read_splats`).
- Produces: no new API — behavioral wiring only.

- [ ] **Step 1: Editable-state transitions in `train.rs`**

Find the state transitions (grep `running.set(`, `paused.set(`, `finish_done`, `on_failed`). Insert `win.set_splats_editable(...)` so that:
- training starts (running true, paused false) → `false`
- pause engaged (paused true) → `true`
- resume (paused false, still running) → `false`
- `finish_done` → `true`
- `on_failed` → `true` if a splat view still exists, else `false` (simplest faithful check: `self.window().map(...)`; if the session was torn down use `false`)
- stop/session cleared → `false`

Each site already fetches `win`/`self.window()` — follow local patterns.

- [ ] **Step 2: Resume guard**

At the resume path (pause button click while `paused` is true — the same closure that flips the gate back on), before resuming check:

```rust
let has_edits = win
    .splat_editor()
    .borrow()
    .as_ref()
    .is_some_and(|e| e.state.has_edits());
if has_edits {
    let dialog = adw::AlertDialog::new(
        Some("Discard cleanup edits?"),
        Some("Resuming training rebuilds the model and discards deleted splats."),
    );
    dialog.add_responses(&[("cancel", "Cancel"), ("discard", "Resume and Discard")]);
    dialog.set_response_appearance("discard", adw::ResponseAppearance::Destructive);
    dialog.set_default_response(Some("cancel"));
    dialog.connect_response(
        None,
        clone!(
            #[weak]
            win,
            #[weak(rename_to = panel)]
            obj,
            move |_, response| {
                if response == "discard" {
                    win.discard_cleanup_session();
                    panel.resume_training();
                }
            }
        ),
    );
    dialog.present(Some(&win));
    return;
}
```

This requires factoring the existing resume body into a `fn resume_training(&self)` method the dialog callback can call; the pause-button closure calls `resume_training()` directly when `has_edits` is false. Match the naming/pattern of nearby methods (`debug_start`, `finish_done`). Check how `welcome.rs::confirm_delete` builds its AlertDialog (`apps/opengaussian/src/welcome.rs:230-260` area) and mirror that exact API usage — it is the in-repo example of `adw::AlertDialog` with responses.

- [ ] **Step 3: Export integration in `export.rs`**

In `begin_export` (`export.rs:292`), before spawning, capture `let edited = self.window().and_then(|w| w.cleanup_export_splats());` and pass it to `run_export` as a new parameter `edited: Option<og_train::Splats>`.

In `run_export` (`export.rs:378`), route:

```rust
match format {
    Format::Ply => match (edited, view) {
        (Some(splats), _) => og_train::export_ply_splats(splats, &path).await,
        (None, Some(view)) => og_train::export_ply_from(&view, &path).await,
        (None, None) => { ...existing newest_checkpoint fallback... }
    },
    Format::Spz => {
        let raw = match (edited, view) {
            (Some(splats), _) => og_train::read_splats(splats).await?,
            (None, Some(view)) => og_train::read_splats_from(&view)
                .await
                .context("no splats available")?,
            (None, None) => anyhow::bail!("SPZ export needs a live training session"),
        };
        ...existing write_spz code...
    }
}
```

Adapt to the actual current structure of `run_export` — the shape above is the intent, the existing code's error contexts and checkpoint-fallback branch stay as they are. Read `export.rs:378-427` first and keep every existing behavior for the `edited: None` paths byte-identical.

- [ ] **Step 4: Full verification suite**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets
cargo test --workspace
cargo test -p og-train --test edit_gpu -- --ignored
```

Expected: all clean/green.

Live smoke (symlinked temp copy — never the real project):

```bash
T=$CLAUDE_JOB_DIR/tmp
rm -rf "$T/proj" && mkdir -p "$T/proj"
cp ~/Pictures/Testing/project.json ~/Pictures/Testing/colmap.db "$T/proj/" 2>/dev/null || true
ln -s ~/Pictures/Testing/images "$T/proj/images"
cp -r ~/Pictures/Testing/sparse "$T/proj/sparse"
for p in $(pgrep -x opengaussian); do case "$(readlink /proc/$p/exe)" in *OpenGaussian/target*) kill $p;; esac; done
cargo build -p opengaussian
OPENGAUSSIAN_AUTORUN="$T/proj" timeout 45 ./target/debug/opengaussian > "$T/smoke.log" 2>&1 || true
grep -c 'main loop alive' "$T/smoke.log"
grep 'train step' "$T/smoke.log" | tail -2
grep -iE 'panic|device lost|render failed' "$T/smoke.log" | head
```

Expected: ≥20 heartbeats, train steps climbing, no panic/device-lost/render-failed lines.

- [ ] **Step 5: Commit**

```bash
git add apps/opengaussian/src/stages/train.rs apps/opengaussian/src/stages/export.rs
git commit -m "feat(ui): cleanup editable-state wiring, resume guard, cleaned-model export"
```
