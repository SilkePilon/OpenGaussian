# SOG and glTF Splat Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add bundled SOG v2 and glTF `KHR_gaussian_splatting` (`.glb`) writers
to OpenGaussian's Export stage, and let every format export from a saved
checkpoint instead of only from a live training session.

**Architecture:** All splat writers move under `crates/og-io/src/export/`,
sharing the existing `SplatBuffers` CPU-side struct. `sog.rs` writes lossless
WebP textures plus `meta.json` into a stored-entry ZIP; `gltf.rs` hand-writes a
GLB container with `serde_json`. A new `og_train::read_splats_from_checkpoint`
decodes a checkpoint PLY back into `SplatBuffers` via brush, so the export
stage no longer needs a live session.

**Tech Stack:** Rust edition 2024, `image` 0.25 (pure-Rust `image-webp`
backend, lossless encoding only), `zip`, `serde_json`, brush (pinned rev
`3b80985`), GTK4/libadwaita for the Export stage UI.

**Spec:** `docs/superpowers/specs/2026-07-19-splat-export-formats-design.md`

## Global Constraints

- Rust edition 2024. Format with `cargo fmt` (repo has `rustfmt.toml`).
- **Do not run `cargo update`** on the burn/brush/wgpu tree. brush is pinned to
  rev `3b80985709e2ec04fd6c8622a40e36473647a8e0` and burn is patched to a fork;
  touching those locks breaks the build.
- New dependencies go in the **root `Cargo.toml` `[workspace.dependencies]`**
  first, then are referenced as `{ workspace = true }` in the crate.
- SOG images MUST be **lossless** WebP. Lossy encoding corrupts quantized
  values. (`image-webp` only does lossless, so use `WebPEncoder::new_lossless`.)
- SOG target version is **2**. `meta.json` `"version"` is `2`.
- `KHR_gaussian_splatting` is a **release candidate**, not ratified. Its
  encoder module carries a header comment naming the consulted revision, and
  the UI labels the format provisional.
- `SplatBuffers` semantics, inherited from brush and unchanged by this work:
  `scales` are **log-domain**, `alphas` are **logits** (apply sigmoid),
  `colors` are **DC spherical-harmonic coefficients** (not RGB), `rotations`
  are `[x, y, z, w]`.
- Every encoder writes to a temporary file in the destination directory and
  renames on success, so a failed export never leaves a partial file.
- Test command is `cargo test -p og-io`. GPU is NOT required for any og-io
  test — encoders take `SplatBuffers` directly.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `crates/og-io/src/export/mod.rs` | `SplatBuffers`, shared quantization helpers (`sigmoid`, `to_u8`, `dim_for_degree`), module re-exports |
| `crates/og-io/src/export/spz.rs` | Existing SPZ writer, moved unchanged |
| `crates/og-io/src/export/sog_math.rs` | Pure functions: Morton codes, signed log, codebook build/lookup, smallest-three quaternions, texture dims |
| `crates/og-io/src/export/sog.rs` | SOG v2 writer: textures, `meta.json`, ZIP container |
| `crates/og-io/src/export/gltf.rs` | GLB writer for `KHR_gaussian_splatting` |
| `crates/og-train/src/session.rs` | Adds `read_splats_from_checkpoint` |
| `apps/opengaussian/src/stages/export.rs` | Flat 4-format list, unified splat-source resolution |
| `crates/og-io/tests/export_sog.rs` | SOG round-trip and `meta.json` tests |
| `crates/og-io/tests/export_gltf.rs` | GLB structure tests |

---

### Task 1: Regroup splat writers under `export/`

Pure refactor. No behaviour change. Everything after this task builds on the
new module paths.

**Files:**
- Create: `crates/og-io/src/export/mod.rs`
- Move: `crates/og-io/src/spz.rs` → `crates/og-io/src/export/spz.rs`
- Modify: `crates/og-io/src/lib.rs`

**Interfaces:**
- Consumes: nothing.
- Produces: `og_io::export::SplatBuffers` (struct with fields `means:
  Vec<[f32;3]>`, `scales: Vec<[f32;3]>`, `rotations: Vec<[f32;4]>`, `alphas:
  Vec<f32>`, `colors: Vec<[f32;3]>`, `sh: Vec<f32>`, `sh_degree: u8`);
  `pub(crate) fn sigmoid(x: f32) -> f32`; `pub(crate) fn to_u8(x: f32) -> u8`;
  `pub(crate) fn dim_for_degree(degree: u8) -> usize`. The old path
  `og_io::spz::write_spz` keeps working via re-export.

- [ ] **Step 1: Move the file**

```bash
cd /home/silke/Documents/GitHub/OpenGaussian
mkdir -p crates/og-io/src/export
git mv crates/og-io/src/spz.rs crates/og-io/src/export/spz.rs
```

- [ ] **Step 2: Create `crates/og-io/src/export/mod.rs`**

```rust
//! Splat export formats.
//!
//! Every writer here consumes [`SplatBuffers`], the CPU-side splat
//! representation read back from a training session or a checkpoint.

pub mod spz;

/// Splat attributes in brush's training parameterization.
///
/// `scales` are log-domain, `alphas` are logits, and `colors` are the DC
/// spherical-harmonic coefficients rather than RGB. Writers are responsible
/// for decoding these into whatever their format expects.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SplatBuffers {
    pub means: Vec<[f32; 3]>,
    pub scales: Vec<[f32; 3]>,
    pub rotations: Vec<[f32; 4]>,
    pub alphas: Vec<f32>,
    pub colors: Vec<[f32; 3]>,
    pub sh: Vec<f32>,
    pub sh_degree: u8,
}

/// Number of higher-order SH coefficients per colour channel, excluding DC.
pub(crate) fn dim_for_degree(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        3 => 15,
        _ => 0,
    }
}

pub(crate) fn to_u8(x: f32) -> u8 {
    x.round().clamp(0.0, 255.0) as u8
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
```

- [ ] **Step 3: Strip the moved definitions out of `export/spz.rs`**

Delete these items from `crates/og-io/src/export/spz.rs` — they now live in
`mod.rs`: the `SplatBuffers` struct, `fn dim_for_degree`, `fn to_u8`, and
`fn sigmoid`. Then add this import directly below the existing
`use flate2::write::GzEncoder;` line:

```rust
use super::{SplatBuffers, dim_for_degree, sigmoid, to_u8};
```

Leave everything else in the file untouched, including `quantize_sh`,
`SpzError`, `validate`, `write_spz`, and the whole `mod tests` block.

- [ ] **Step 4: Update `crates/og-io/src/lib.rs`**

Replace the `pub mod spz;` line with:

```rust
pub mod export;
```

and add, directly after the other `pub mod` lines:

```rust
/// Back-compat alias: the SPZ writer used to live at `og_io::spz`.
pub use export::spz;
```

- [ ] **Step 5: Verify nothing broke**

```bash
cargo test -p og-io
```

Expected: PASS. The existing SPZ tests (`header_and_payload_size_degree0`,
`positions_round_trip_within_fixed_point_tolerance`, and the rest of
`export/spz.rs`'s `mod tests`) all still run and pass. If anything fails to
compile, a `use` path was missed — fix it rather than changing SPZ logic.

- [ ] **Step 6: Commit**

```bash
git add crates/og-io/src/lib.rs crates/og-io/src/export/
git commit -m "refactor(io): group splat writers under export/"
```

---

### Task 2: SOG quantization math

Pure functions with no IO. These are where SOG encoders actually go wrong
(channel order, sign handling), so they get tested in isolation first.

**Files:**
- Create: `crates/og-io/src/export/sog_math.rs`
- Modify: `crates/og-io/src/export/mod.rs`

**Interfaces:**
- Consumes: `to_u8` from Task 1.
- Produces:
  - `pub(crate) fn morton3(x: u32, y: u32, z: u32) -> u64`
  - `pub(crate) fn log_signed(v: f32) -> f32` and
    `pub(crate) fn unlog_signed(v: f32) -> f32`
  - `pub(crate) fn build_codebook(values: &[f32]) -> [f32; 256]`
  - `pub(crate) fn codebook_index(codebook: &[f32; 256], v: f32) -> u8`
  - `pub(crate) fn encode_quat(q: [f32; 4]) -> [u8; 4]` (input `[x,y,z,w]`)
  - `pub(crate) fn decode_quat(px: [u8; 4]) -> [f32; 4]` (returns `[x,y,z,w]`,
    used by tests and kept next to the encoder so the pair stays in sync)
  - `pub(crate) fn texture_dims(count: usize) -> (u32, u32)`

- [ ] **Step 1: Write the failing tests**

Create `crates/og-io/src/export/sog_math.rs` containing only this test module
for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_interleaves_bits() {
        assert_eq!(morton3(0, 0, 0), 0);
        // x contributes bit 0, y bit 1, z bit 2.
        assert_eq!(morton3(1, 0, 0), 0b001);
        assert_eq!(morton3(0, 1, 0), 0b010);
        assert_eq!(morton3(0, 0, 1), 0b100);
        assert_eq!(morton3(1, 1, 1), 0b111);
        // Ordering is what we actually depend on.
        assert!(morton3(0, 0, 0) < morton3(1, 0, 0));
        assert!(morton3(1, 1, 1) < morton3(2, 0, 0));
    }

    #[test]
    fn signed_log_round_trips() {
        for v in [-1000.0f32, -1.5, -0.001, 0.0, 0.001, 1.5, 1000.0] {
            let back = unlog_signed(log_signed(v));
            assert!(
                (back - v).abs() <= 1e-3 * v.abs().max(1.0),
                "log round trip failed for {v}: got {back}"
            );
        }
    }

    #[test]
    fn codebook_is_sorted_and_approximates_input() {
        let values: Vec<f32> = (0..10_000).map(|i| (i as f32) / 10_000.0).collect();
        let codebook = build_codebook(&values);
        assert!(
            codebook.windows(2).all(|w| w[0] <= w[1]),
            "codebook must be non-decreasing for binary-search lookup"
        );
        for v in &values {
            let idx = codebook_index(&codebook, *v);
            let err = (codebook[idx as usize] - v).abs();
            assert!(err < 0.01, "codebook error {err} too large for {v}");
        }
    }

    #[test]
    fn codebook_handles_degenerate_input() {
        let codebook = build_codebook(&[]);
        assert_eq!(codebook_index(&codebook, 0.0), 0);
        let flat = build_codebook(&[2.5; 100]);
        assert!((flat[codebook_index(&flat, 2.5) as usize] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn quaternion_round_trips_through_smallest_three() {
        let cases = [
            [0.0f32, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5, 0.5],
            [0.183, -0.365, 0.548, 0.730],
        ];
        for q in cases {
            let decoded = decode_quat(encode_quat(q));
            // Sign is not preserved: q and -q are the same rotation.
            let dot: f32 = q.iter().zip(&decoded).map(|(a, b)| a * b).sum();
            let flip = if dot < 0.0 { -1.0 } else { 1.0 };
            for i in 0..4 {
                assert!(
                    (decoded[i] * flip - q[i]).abs() < 0.01,
                    "component {i} of {q:?} round-tripped to {decoded:?}"
                );
            }
        }
    }

    #[test]
    fn quaternion_alpha_marks_dropped_component() {
        // w largest -> dropped index 0 in wxyz order -> alpha 252.
        assert_eq!(encode_quat([0.0, 0.0, 0.0, 1.0])[3], 252);
        // x largest -> wxyz index 1 -> alpha 253.
        assert_eq!(encode_quat([1.0, 0.0, 0.0, 0.0])[3], 253);
        // y largest -> 254. z largest -> 255.
        assert_eq!(encode_quat([0.0, 1.0, 0.0, 0.0])[3], 254);
        assert_eq!(encode_quat([0.0, 0.0, 1.0, 0.0])[3], 255);
    }

    #[test]
    fn texture_dims_cover_all_splats() {
        for count in [1usize, 2, 100, 1000, 65_536, 1_000_001] {
            let (w, h) = texture_dims(count);
            assert!(w >= 1 && h >= 1);
            assert!(
                (w as usize) * (h as usize) >= count,
                "{w}x{h} does not cover {count} splats"
            );
        }
    }
}
```

Register the module by adding this line to `crates/og-io/src/export/mod.rs`,
directly above `pub mod spz;`:

```rust
mod sog_math;
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
cargo test -p og-io sog_math
```

Expected: FAIL to compile with `cannot find function 'morton3' in this scope`
and similar for each helper.

- [ ] **Step 3: Write the implementation**

Insert above the `#[cfg(test)]` block in
`crates/og-io/src/export/sog_math.rs`:

```rust
//! Quantization math for the SOG writer.
//!
//! Kept separate from `sog.rs` so the fiddly bit-twiddling is unit-testable
//! without building textures or ZIP archives.

use super::to_u8;

/// Spread the low 21 bits of `n` so each bit lands 3 apart.
fn part1by2(n: u32) -> u64 {
    let mut x = (n & 0x001f_ffff) as u64;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// 63-bit Morton code from three 21-bit axis values.
pub(crate) fn morton3(x: u32, y: u32, z: u32) -> u64 {
    part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)
}

pub(crate) fn log_signed(v: f32) -> f32 {
    v.signum() * (1.0 + v.abs()).ln()
}

pub(crate) fn unlog_signed(v: f32) -> f32 {
    v.signum() * (v.abs().exp() - 1.0)
}

/// Build a 256-entry codebook approximating the distribution of `values`.
///
/// 1-D Lloyd iteration over a sorted sample, initialised at evenly spaced
/// quantiles. Sorting means each cluster is a contiguous run, so an
/// iteration is a linear scan rather than a nearest-centroid search. The
/// result is non-decreasing, which `codebook_index` relies on.
pub(crate) fn build_codebook(values: &[f32]) -> [f32; 256] {
    const K: usize = 256;
    const MAX_SAMPLES: usize = 1 << 16;
    const ITERATIONS: usize = 16;

    let mut samples: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if samples.is_empty() {
        return [0.0; K];
    }
    samples.sort_by(|a, b| a.partial_cmp(b).expect("filtered to finite"));
    if samples.len() > MAX_SAMPLES {
        let step = samples.len().div_ceil(MAX_SAMPLES);
        samples = samples.iter().copied().step_by(step).collect();
    }

    let last = samples.len() - 1;
    let mut centroids = [0.0f32; K];
    for (i, c) in centroids.iter_mut().enumerate() {
        *c = samples[i * last / (K - 1)];
    }

    for _ in 0..ITERATIONS {
        let mut start = 0usize;
        let mut moved = false;
        for k in 0..K {
            let upper = if k + 1 < K {
                (centroids[k] + centroids[k + 1]) * 0.5
            } else {
                f32::INFINITY
            };
            let end = start + samples[start..].partition_point(|&v| v <= upper);
            if end > start {
                let mean = samples[start..end].iter().sum::<f32>() / (end - start) as f32;
                if (mean - centroids[k]).abs() > f32::EPSILON {
                    moved = true;
                }
                centroids[k] = mean;
            }
            start = end;
        }
        if !moved {
            break;
        }
    }
    centroids
}

/// Nearest codebook entry to `v`. Requires a non-decreasing `codebook`.
pub(crate) fn codebook_index(codebook: &[f32; 256], v: f32) -> u8 {
    let pos = codebook.partition_point(|&c| c < v);
    if pos == 0 {
        return 0;
    }
    if pos >= codebook.len() {
        return 255;
    }
    let lo = codebook[pos - 1];
    let hi = codebook[pos];
    if (v - lo).abs() <= (hi - v).abs() {
        (pos - 1) as u8
    } else {
        pos as u8
    }
}

/// Smallest-three quaternion encoding.
///
/// Input is `[x, y, z, w]` (brush order). The dropped component's index is
/// recorded in alpha as `252 + i` where `i` indexes `[w, x, y, z]`, per the
/// SOG spec's "which of w, x, y, z was omitted".
pub(crate) fn encode_quat(q: [f32; 4]) -> [u8; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
    // Reorder to wxyz, which is the order the spec talks about.
    let wxyz = [q[3] * inv, q[0] * inv, q[1] * inv, q[2] * inv];

    let mut largest = 0usize;
    for i in 1..4 {
        if wxyz[i].abs() > wxyz[largest].abs() {
            largest = i;
        }
    }
    // Canonicalise so the dropped component is positive and recoverable.
    let sign = if wxyz[largest] < 0.0 { -1.0 } else { 1.0 };

    let mut out = [0u8; 4];
    let mut j = 0;
    for i in 0..4 {
        if i == largest {
            continue;
        }
        let v = wxyz[i] * sign;
        out[j] = to_u8((v * std::f32::consts::SQRT_2 + 1.0) * 0.5 * 255.0);
        j += 1;
    }
    out[3] = 252 + largest as u8;
    out
}

/// Inverse of [`encode_quat`]. Returns `[x, y, z, w]`.
pub(crate) fn decode_quat(px: [u8; 4]) -> [f32; 4] {
    let largest = (px[3].saturating_sub(252)) as usize;
    let mut wxyz = [0.0f32; 4];
    let mut sum_sq = 0.0f32;
    let mut j = 0;
    for i in 0..4 {
        if i == largest {
            continue;
        }
        let v = (px[j] as f32 / 255.0 * 2.0 - 1.0) / std::f32::consts::SQRT_2;
        wxyz[i] = v;
        sum_sq += v * v;
        j += 1;
    }
    wxyz[largest] = (1.0 - sum_sq).max(0.0).sqrt();
    [wxyz[1], wxyz[2], wxyz[3], wxyz[0]]
}

/// Texture dimensions covering `count` splats, as close to square as
/// possible.
pub(crate) fn texture_dims(count: usize) -> (u32, u32) {
    let width = ((count as f64).sqrt().ceil() as u32).max(1);
    let height = (count as u32).div_ceil(width).max(1);
    (width, height)
}
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cargo test -p og-io sog_math
```

Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
cargo fmt
git add crates/og-io/src/export/
git commit -m "feat(io): SOG quantization math"
```

---

### Task 3: SOG writer, SH0 only

Produces a valid, loadable `.sog` for degree-0 scenes and the complete
container plumbing. Higher-order SH lands in Task 4.

**Files:**
- Create: `crates/og-io/src/export/sog.rs`
- Create: `crates/og-io/tests/export_sog.rs`
- Modify: `Cargo.toml` (workspace deps), `crates/og-io/Cargo.toml`,
  `crates/og-io/src/export/mod.rs`

**Interfaces:**
- Consumes: `SplatBuffers`, `sigmoid`, `to_u8`, `dim_for_degree` (Task 1); all
  of `sog_math` (Task 2).
- Produces:
  - `pub fn write_sog(w: impl Write + Seek, splats: &SplatBuffers) -> Result<(), SogError>`
  - `pub enum SogError` with variants `InconsistentLengths { .. }`,
    `UnsupportedShDegree(u8)`, `TooManySplats(usize)`, `Encode(String)`,
    `Io(#[from] std::io::Error)`

- [ ] **Step 1: Add dependencies**

In the root `Cargo.toml`, add to `[workspace.dependencies]`, keeping the
existing alphabetical-ish grouping near `flate2`:

```toml
zip = { version = "2", default-features = false }
```

In `crates/og-io/Cargo.toml`, add to `[dependencies]`:

```toml
serde_json = { workspace = true }
zip = { workspace = true }
```

`image` is already a dependency of og-io with the `webp` feature enabled at
the workspace level, so no change is needed for WebP.

- [ ] **Step 2: Write the failing test**

Create `crates/og-io/tests/export_sog.rs`:

```rust
//! SOG v2 writer tests.
//!
//! The round-trip tests decode the archive by hand rather than using a SOG
//! reader, because a bug shared between a writer and its own reader would
//! cancel out and pass.

use std::io::{Cursor, Read};

use og_io::export::SplatBuffers;
use og_io::export::sog::write_sog;

fn sample_splats(sh_degree: u8) -> SplatBuffers {
    let n = 64;
    let dim = match sh_degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    };
    let mut s = SplatBuffers {
        sh_degree,
        ..Default::default()
    };
    for i in 0..n {
        let f = i as f32;
        s.means.push([f * 0.1 - 3.0, f * -0.05 + 1.0, f * 0.02]);
        s.scales.push([-4.0 + f * 0.01, -3.5, -5.0 + f * 0.02]);
        let norm = (1.0 + f * f).sqrt();
        s.rotations.push([f / norm, 0.0, 0.0, 1.0 / norm]);
        s.alphas.push(f * 0.1 - 3.0);
        s.colors.push([f * 0.01, 0.5 - f * 0.01, -0.2 + f * 0.005]);
        for k in 0..dim * 3 {
            s.sh.push(((i + k) as f32 * 0.01).sin());
        }
    }
    s
}

fn write_to_vec(splats: &SplatBuffers) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    write_sog(&mut out, splats).expect("write_sog failed");
    out.into_inner()
}

fn read_entry(archive: &[u8], name: &str) -> Vec<u8> {
    let mut zip = zip::ZipArchive::new(Cursor::new(archive.to_vec())).expect("not a zip");
    let mut file = zip
        .by_name(name)
        .unwrap_or_else(|_| panic!("missing entry {name}"));
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).expect("read entry");
    buf
}

fn meta(archive: &[u8]) -> serde_json::Value {
    serde_json::from_slice(&read_entry(archive, "meta.json")).expect("meta.json is not JSON")
}

fn decode_webp(bytes: &[u8]) -> image::RgbaImage {
    image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)
        .expect("webp decode failed")
        .to_rgba8()
}

#[test]
fn meta_json_has_spec_shape() {
    let archive = write_to_vec(&sample_splats(0));
    let m = meta(&archive);
    assert_eq!(m["version"], 2);
    assert_eq!(m["count"], 64);
    assert_eq!(m["antialias"], false);
    assert_eq!(m["means"]["files"][0], "means_l.webp");
    assert_eq!(m["means"]["files"][1], "means_u.webp");
    assert_eq!(m["means"]["mins"].as_array().expect("mins").len(), 3);
    assert_eq!(m["means"]["maxs"].as_array().expect("maxs").len(), 3);
    assert_eq!(m["scales"]["codebook"].as_array().expect("cb").len(), 256);
    assert_eq!(m["sh0"]["codebook"].as_array().expect("cb").len(), 256);
    assert_eq!(m["quats"]["files"][0], "quats.webp");
    assert!(
        m.get("shN").is_none(),
        "degree-0 scenes must not emit an shN block"
    );
}

#[test]
fn archive_contains_expected_entries() {
    let archive = write_to_vec(&sample_splats(0));
    for name in [
        "meta.json",
        "means_l.webp",
        "means_u.webp",
        "scales.webp",
        "quats.webp",
        "sh0.webp",
    ] {
        let bytes = read_entry(&archive, name);
        assert!(!bytes.is_empty(), "{name} is empty");
    }
}

#[test]
fn positions_round_trip_within_tolerance() {
    let splats = sample_splats(0);
    let archive = write_to_vec(&splats);
    let m = meta(&archive);
    let lower = decode_webp(&read_entry(&archive, "means_l.webp"));
    let upper = decode_webp(&read_entry(&archive, "means_u.webp"));

    let mins: Vec<f32> = m["means"]["mins"]
        .as_array()
        .expect("mins")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect();
    let maxs: Vec<f32> = m["means"]["maxs"]
        .as_array()
        .expect("maxs")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect();

    let unlog = |n: f32| n.signum() * (n.abs().exp() - 1.0);
    let mut decoded = Vec::new();
    for i in 0..splats.means.len() {
        let (w, _) = (lower.width() as usize, lower.height());
        let (x, y) = ((i % w) as u32, (i / w) as u32);
        let lo = lower.get_pixel(x, y);
        let hi = upper.get_pixel(x, y);
        let mut p = [0.0f32; 3];
        for c in 0..3 {
            let q = ((hi[c] as u32) << 8 | lo[c] as u32) as f32 / 65535.0;
            p[c] = unlog(mins[c] + (maxs[c] - mins[c]) * q);
        }
        decoded.push(p);
    }

    // Splats are Morton-reordered, so match each source point to its nearest
    // decoded point rather than assuming index order.
    for want in &splats.means {
        let best = decoded
            .iter()
            .map(|got| {
                (0..3)
                    .map(|c| (got[c] - want[c]).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .fold(f32::INFINITY, f32::min);
        assert!(best < 0.01, "no decoded position within 0.01 of {want:?}");
    }
}

#[test]
fn opacity_round_trips_through_sh0_alpha() {
    let splats = sample_splats(0);
    let archive = write_to_vec(&splats);
    let sh0 = decode_webp(&read_entry(&archive, "sh0.webp"));

    let mut want: Vec<f32> = splats
        .alphas
        .iter()
        .map(|a| 1.0 / (1.0 + (-a).exp()))
        .collect();
    let mut got: Vec<f32> = (0..splats.means.len())
        .map(|i| {
            let w = sh0.width() as usize;
            sh0.get_pixel((i % w) as u32, (i / w) as u32)[3] as f32 / 255.0
        })
        .collect();

    want.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    got.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 0.01, "opacity {g} vs expected {w}");
    }
}

#[test]
fn rejects_inconsistent_buffers() {
    let mut splats = sample_splats(0);
    splats.alphas.pop();
    let mut out = Cursor::new(Vec::new());
    assert!(write_sog(&mut out, &splats).is_err());
}

#[test]
fn rejects_empty_input_without_panicking() {
    let mut out = Cursor::new(Vec::new());
    let err = write_sog(&mut out, &SplatBuffers::default())
        .expect_err("an empty scene has nothing to export");
    assert!(err.to_string().contains("no splats"));
}

#[test]
fn encodes_single_splat_without_panicking() {
    let mut splats = sample_splats(0);
    splats.means.truncate(1);
    splats.scales.truncate(1);
    splats.rotations.truncate(1);
    splats.alphas.truncate(1);
    splats.colors.truncate(1);
    let archive = write_to_vec(&splats);
    assert_eq!(meta(&archive)["count"], 1);
}
```

The test reads the archive back using `zip`, `image` and `serde_json`. All
three are already normal dependencies of og-io after the Step 1 changes, and
normal dependencies are visible to integration tests, so
`[dev-dependencies]` needs no change.

- [ ] **Step 3: Run the test to verify it fails**

```bash
cargo test -p og-io --test export_sog
```

Expected: FAIL to compile with `unresolved import og_io::export::sog`.

- [ ] **Step 4: Write the implementation**

Create `crates/og-io/src/export/sog.rs`:

```rust
//! SOG version 2 writer.
//!
//! Spec: <https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/>
//! consulted 2026-07-19.
//!
//! A bundled `.sog` is a ZIP of `meta.json` plus lossless WebP textures.
//! Entries are stored rather than deflated: WebP is already compressed.

use std::io::{Seek, Write};

use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};
use zip::write::SimpleFileOptions;

use super::sog_math::{
    build_codebook, codebook_index, encode_quat, log_signed, morton3, texture_dims,
};
use super::{SplatBuffers, dim_for_degree, sigmoid, to_u8};

const VERSION: u32 = 2;

#[derive(Debug, thiserror::Error)]
pub enum SogError {
    #[error(
        "inconsistent splat buffer lengths: means={means}, scales={scales}, \
         rotations={rotations}, alphas={alphas}, colors={colors}, sh={sh} \
         (expected sh len {expected_sh} for degree {sh_degree})"
    )]
    InconsistentLengths {
        means: usize,
        scales: usize,
        rotations: usize,
        alphas: usize,
        colors: usize,
        sh: usize,
        expected_sh: usize,
        sh_degree: u8,
    },
    #[error("unsupported SH degree {0} (SOG supports 0..=3)")]
    UnsupportedShDegree(u8),
    #[error("too many splats for SOG ({0} > u32::MAX)")]
    TooManySplats(usize),
    #[error("encoding {0}")]
    Encode(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

impl From<zip::result::ZipError> for SogError {
    fn from(e: zip::result::ZipError) -> Self {
        match e {
            zip::result::ZipError::Io(io) => Self::Io(io),
            other => Self::Encode(other.to_string()),
        }
    }
}

fn validate(splats: &SplatBuffers) -> Result<u32, SogError> {
    if splats.sh_degree > 3 {
        return Err(SogError::UnsupportedShDegree(splats.sh_degree));
    }
    let n = splats.means.len();
    let expected_sh = n * dim_for_degree(splats.sh_degree) * 3;
    if splats.scales.len() != n
        || splats.rotations.len() != n
        || splats.alphas.len() != n
        || splats.colors.len() != n
        || splats.sh.len() != expected_sh
    {
        return Err(SogError::InconsistentLengths {
            means: n,
            scales: splats.scales.len(),
            rotations: splats.rotations.len(),
            alphas: splats.alphas.len(),
            colors: splats.colors.len(),
            sh: splats.sh.len(),
            expected_sh,
            sh_degree: splats.sh_degree,
        });
    }
    u32::try_from(n).map_err(|_| SogError::TooManySplats(n))
}

/// Splat indices in Morton order over the scene bounding box.
fn morton_order(means: &[[f32; 3]]) -> Vec<usize> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for m in means {
        for c in 0..3 {
            lo[c] = lo[c].min(m[c]);
            hi[c] = hi[c].max(m[c]);
        }
    }
    const GRID: f32 = ((1u32 << 21) - 1) as f32;
    let mut order: Vec<usize> = (0..means.len()).collect();
    let key = |m: &[f32; 3]| {
        let mut q = [0u32; 3];
        for c in 0..3 {
            let span = hi[c] - lo[c];
            let t = if span > 0.0 { (m[c] - lo[c]) / span } else { 0.0 };
            q[c] = (t.clamp(0.0, 1.0) * GRID) as u32;
        }
        morton3(q[0], q[1], q[2])
    };
    order.sort_by_key(|&i| key(&means[i]));
    order
}

fn encode_webp(
    pixels: &[u8],
    width: u32,
    height: u32,
    color: ExtendedColorType,
) -> Result<Vec<u8>, SogError> {
    let mut buf = Vec::new();
    WebPEncoder::new_lossless(&mut buf)
        .write_image(pixels, width, height, color)
        .map_err(|e| SogError::Encode(e.to_string()))?;
    Ok(buf)
}

/// Write a bundled SOG archive.
pub fn write_sog(w: impl Write + Seek, splats: &SplatBuffers) -> Result<(), SogError> {
    let count = validate(splats)? as usize;
    if count == 0 {
        // Every texture would be zero-sized and `meta.json` meaningless.
        // Fail loudly rather than writing an archive nothing can load.
        return Err(SogError::Encode("no splats to export".to_owned()));
    }
    let order = morton_order(&splats.means);
    let (width, height) = texture_dims(count);
    let pixels = (width as usize) * (height as usize);
    // Index into `order`, clamping the padding tail to the last splat.
    let at = |i: usize| order[i.min(count - 1)];

    // --- positions -------------------------------------------------------
    let logged: Vec<[f32; 3]> = splats
        .means
        .iter()
        .map(|m| [log_signed(m[0]), log_signed(m[1]), log_signed(m[2])])
        .collect();
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for m in &logged {
        for c in 0..3 {
            mins[c] = mins[c].min(m[c]);
            maxs[c] = maxs[c].max(m[c]);
        }
    }

    let mut means_l = vec![0u8; pixels * 4];
    let mut means_u = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let m = &logged[at(i)];
        for c in 0..3 {
            let span = maxs[c] - mins[c];
            let t = if span > 0.0 { (m[c] - mins[c]) / span } else { 0.0 };
            let q = (t.clamp(0.0, 1.0) * 65535.0).round() as u32;
            means_l[i * 4 + c] = (q & 0xff) as u8;
            means_u[i * 4 + c] = ((q >> 8) & 0xff) as u8;
        }
        means_l[i * 4 + 3] = 255;
        means_u[i * 4 + 3] = 255;
    }

    // --- scales ----------------------------------------------------------
    let flat_scales: Vec<f32> = splats.scales.iter().flatten().copied().collect();
    let scale_codebook = build_codebook(&flat_scales);
    let mut scales = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let s = &splats.scales[at(i)];
        for c in 0..3 {
            scales[i * 4 + c] = codebook_index(&scale_codebook, s[c]);
        }
        scales[i * 4 + 3] = 255;
    }

    // --- rotations -------------------------------------------------------
    let mut quats = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let px = encode_quat(splats.rotations[at(i)]);
        quats[i * 4..i * 4 + 4].copy_from_slice(&px);
    }

    // --- DC colour and opacity -------------------------------------------
    let flat_colors: Vec<f32> = splats.colors.iter().flatten().copied().collect();
    let sh0_codebook = build_codebook(&flat_colors);
    let mut sh0 = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let idx = at(i);
        let c = &splats.colors[idx];
        for k in 0..3 {
            sh0[i * 4 + k] = codebook_index(&sh0_codebook, c[k]);
        }
        sh0[i * 4 + 3] = to_u8(sigmoid(splats.alphas[idx]) * 255.0);
    }

    // --- archive ---------------------------------------------------------
    let meta = serde_json::json!({
        "version": VERSION,
        "asset": { "generator": concat!("opengaussian ", env!("CARGO_PKG_VERSION")) },
        "count": count,
        // window.rs trains with SplatRenderMode::Default, not Mip.
        "antialias": false,
        "means": {
            "mins": mins,
            "maxs": maxs,
            "files": ["means_l.webp", "means_u.webp"],
        },
        "scales": { "codebook": scale_codebook, "files": ["scales.webp"] },
        "quats": { "files": ["quats.webp"] },
        "sh0": { "codebook": sh0_codebook, "files": ["sh0.webp"] },
    });

    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut zip = zip::ZipWriter::new(w);

    zip.start_file("meta.json", options)?;
    zip.write_all(&serde_json::to_vec_pretty(&meta).map_err(|e| SogError::Encode(e.to_string()))?)?;

    for (name, data) in [
        ("means_l.webp", &means_l),
        ("means_u.webp", &means_u),
        ("scales.webp", &scales),
        ("quats.webp", &quats),
        ("sh0.webp", &sh0),
    ] {
        zip.start_file(name, options)?;
        zip.write_all(&encode_webp(data, width, height, ExtendedColorType::Rgba8)?)?;
    }

    zip.finish()?;
    Ok(())
}
```

Register the module in `crates/og-io/src/export/mod.rs` by adding above
`pub mod spz;`:

```rust
pub mod sog;
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
cargo test -p og-io --test export_sog
```

Expected: PASS, 7 tests. If `positions_round_trip_within_tolerance` fails,
the bug is in the 16-bit split or the min/max lerp, not in Morton ordering —
that test is order-independent by construction.

- [ ] **Step 6: Verify against the reference implementation**

The one detail the prose spec does not pin down is the texture width rule.
Check it, and check that a real viewer loads the file:

```bash
cargo test -p og-io --test export_sog
npx @playcanvas/splat-transform --help
```

If `splat-transform` is available, convert any PLY checkpoint to SOG with it
and compare `meta.json` — specifically that its texture dimensions match
`texture_dims` for the same splat count. If they differ, correct
`texture_dims` in `sog_math.rs` and update the "Ordering and texture layout"
section of the spec to match. If the tool is not available, note that in the
commit message and leave the rule as specified.

- [ ] **Step 7: Commit**

```bash
cargo fmt
git add Cargo.toml crates/og-io/
git commit -m "feat(io): bundled SOG v2 export for degree-0 scenes"
```

---

### Task 4: SOG higher-order SH palette

**Files:**
- Modify: `crates/og-io/src/export/sog.rs`
- Modify: `crates/og-io/tests/export_sog.rs`

**Interfaces:**
- Consumes: everything from Task 3.
- Produces: no new public API. `write_sog` gains `shN_centroids.webp`,
  `shN_labels.webp` and a `meta.json` `"shN"` block when `sh_degree > 0`.

- [ ] **Step 1: Write the failing test**

Append to `crates/og-io/tests/export_sog.rs`:

```rust
#[test]
fn emits_sh_palette_for_higher_degrees() {
    for (degree, bands, coeffs) in [(1u8, 1, 3usize), (2, 2, 8), (3, 3, 15)] {
        let archive = write_to_vec(&sample_splats(degree));
        let m = meta(&archive);
        let shn = &m["shN"];
        assert_eq!(shn["bands"], bands, "degree {degree}");
        assert_eq!(shn["files"][0], "shN_centroids.webp");
        assert_eq!(shn["files"][1], "shN_labels.webp");
        assert_eq!(shn["codebook"].as_array().expect("cb").len(), 256);

        let clusters = shn["count"].as_u64().expect("count") as u32;
        assert!(clusters >= 1 && clusters <= 65_536);

        let centroids = decode_webp(&read_entry(&archive, "shN_centroids.webp"));
        assert_eq!(
            centroids.width() as usize,
            64 * coeffs,
            "centroid row width for degree {degree}"
        );

        let labels = decode_webp(&read_entry(&archive, "shN_labels.webp"));
        for px in labels.pixels() {
            let label = px[0] as u32 | ((px[1] as u32) << 8);
            assert!(label < clusters, "label {label} out of range {clusters}");
        }
    }
}

/// The IVF index makes assignment approximate. At a cluster count small
/// enough for brute force to be cheap, the two should agree on nearly every
/// point — this is the guard against a tuning change quietly degrading the
/// palette.
#[test]
fn ivf_assignment_matches_brute_force() {
    let splats = sample_splats(3);
    let archive = write_to_vec(&splats);
    let m = meta(&archive);
    let coeffs = 15usize;

    let codebook: Vec<f32> = m["shN"]["codebook"]
        .as_array()
        .expect("cb")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect();
    let centroids_img = decode_webp(&read_entry(&archive, "shN_centroids.webp"));
    let labels_img = decode_webp(&read_entry(&archive, "shN_labels.webp"));
    let cluster_count = m["shN"]["count"].as_u64().expect("count") as usize;

    let centroid_vec = |cluster: usize| -> Vec<f32> {
        let (cx, cy) = ((cluster % 64) as u32, (cluster / 64) as u32);
        let mut v = vec![0.0f32; coeffs * 3];
        for k in 0..coeffs {
            let p = centroids_img.get_pixel(cx * coeffs as u32 + k as u32, cy);
            for c in 0..3 {
                v[k * 3 + c] = codebook[p[c] as usize];
            }
        }
        v
    };
    let all: Vec<Vec<f32>> = (0..cluster_count).map(centroid_vec).collect();

    let lw = labels_img.width() as usize;
    let mut agreements = 0usize;
    let total = splats.means.len();
    for i in 0..total {
        let px = labels_img.get_pixel((i % lw) as u32, (i / lw) as u32);
        let chosen = (px[0] as u32 | ((px[1] as u32) << 8)) as usize;

        // Splats are Morton-reordered, so compare distances rather than
        // assuming source index i maps to texel i: the chosen centroid must
        // be the nearest, or near-nearest, to *some* source vector.
        let src = &splats.sh[i * coeffs * 3..(i + 1) * coeffs * 3];
        let dist = |v: &Vec<f32>| -> f32 {
            src.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum()
        };
        let chosen_dist = dist(&all[chosen]);
        let best_dist = all.iter().map(dist).fold(f32::INFINITY, f32::min);
        if chosen_dist <= best_dist + 1e-3 {
            agreements += 1;
        }
    }
    // Quantization through the codebook blurs exact ties, so allow a margin.
    assert!(
        agreements * 10 >= total * 7,
        "IVF agreed with brute force on only {agreements}/{total} points"
    );
}

#[test]
fn sh_palette_approximates_input() {
    let splats = sample_splats(3);
    let archive = write_to_vec(&splats);
    let m = meta(&archive);
    let coeffs = 15usize;

    let codebook: Vec<f32> = m["shN"]["codebook"]
        .as_array()
        .expect("cb")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect();
    let centroids = decode_webp(&read_entry(&archive, "shN_centroids.webp"));
    let labels = decode_webp(&read_entry(&archive, "shN_labels.webp"));

    // Every splat's reconstruction should be near *some* input vector; with
    // 64 splats and up to 64 clusters it should in fact be near its own.
    let lw = labels.width() as usize;
    let mut worst = 0.0f32;
    for i in 0..splats.means.len() {
        let px = labels.get_pixel((i % lw) as u32, (i / lw) as u32);
        let label = px[0] as u32 | ((px[1] as u32) << 8);
        let (cx, cy) = ((label % 64) as u32, (label / 64) as u32);

        let mut recon = vec![0.0f32; coeffs * 3];
        for k in 0..coeffs {
            let p = centroids.get_pixel(cx * coeffs as u32 + k as u32, cy);
            for c in 0..3 {
                recon[k * 3 + c] = codebook[p[c] as usize];
            }
        }
        let best = splats
            .sh
            .chunks_exact(coeffs * 3)
            .map(|src| {
                src.iter()
                    .zip(&recon)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .fold(f32::INFINITY, f32::min);
        worst = worst.max(best);
    }
    assert!(worst < 0.1, "worst SH reconstruction error {worst}");
}
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
cargo test -p og-io --test export_sog sh
```

Expected: FAIL — `emits_sh_palette_for_higher_degrees` panics with
`missing entry shN_centroids.webp`.

- [ ] **Step 3: Write the implementation**

**Why this is not a plain k-means loop.** The obvious implementation —
compare every point against every centroid — is `n × k × stride` per
iteration. At a million splats, 65536 clusters and stride 45 that is
2.9×10¹² multiply-adds per iteration, and a single-threaded attempt ran
past ten minutes at 16384 clusters without finishing. The reference
implementation (`@playcanvas/splat-transform`) solves this with WGSL compute
kernels; we solve it on the CPU with an inverted-file index plus rayon.

The idea: cluster the *centroids* into `coarse` groups, then a point only
searches the few nearest groups instead of all `k` centroids. Assignment
drops from `k` distance computations per point to roughly
`coarse + probes × (k / coarse)`. At `k = 65536`, `coarse = 256`,
`probes = 4` that is about 1300 instead of 65536 — a ~50x reduction, before
rayon spreads it across cores.

This makes assignment approximate: a point can miss its true nearest
centroid when that centroid sits in an unprobed group. That is acceptable
here — Lloyd's algorithm is already a heuristic, the initial centroids are
a strided sample rather than k-means++, and the output is a lossy palette
whose error the tests bound directly.

Add `rayon` to the root `Cargo.toml` `[workspace.dependencies]`:

```toml
rayon = "1"
```

and to `crates/og-io/Cargo.toml` `[dependencies]`:

```toml
rayon = { workspace = true }
```

Add to `crates/og-io/src/export/sog.rs`, above `pub fn write_sog`:

```rust
/// Centroids per row in `shN_centroids.webp`, fixed by the spec.
const SH_CENTROIDS_PER_ROW: usize = 64;
const SH_MAX_CLUSTERS: usize = 65_536;
const SH_KMEANS_ITERATIONS: usize = 10;
/// Coarse groups in the inverted-file index over centroids.
const SH_COARSE_GROUPS: usize = 256;
/// Coarse groups each point searches. Higher is more accurate and slower.
const SH_COARSE_PROBES: usize = 4;

fn sq_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Inverted-file index over centroids: coarse representatives plus the
/// centroid ids grouped under each, in CSR form.
struct CoarseIndex {
    /// `groups × stride` coarse centroid vectors.
    reps: Vec<f32>,
    /// Start offset of each group in `members`, length `groups + 1`.
    offsets: Vec<u32>,
    /// Centroid ids, ordered by group.
    members: Vec<u32>,
}

impl CoarseIndex {
    /// Group `k` centroids under `groups` representatives sampled from them.
    fn build(centroids: &[f32], stride: usize, groups: usize) -> Self {
        let k = centroids.len() / stride;
        let groups = groups.min(k).max(1);

        let mut reps = vec![0.0f32; groups * stride];
        let step = k.div_ceil(groups);
        for g in 0..groups {
            let src = (g * step).min(k - 1);
            reps[g * stride..(g + 1) * stride]
                .copy_from_slice(&centroids[src * stride..(src + 1) * stride]);
        }

        // Nearest representative per centroid. k × groups is small next to
        // the assignment pass, so brute force is fine here.
        let owners: Vec<u32> = (0..k)
            .into_par_iter()
            .map(|c| {
                let v = &centroids[c * stride..(c + 1) * stride];
                let mut best = 0u32;
                let mut best_dist = f32::INFINITY;
                for g in 0..groups {
                    let d = sq_distance(v, &reps[g * stride..(g + 1) * stride]);
                    if d < best_dist {
                        best_dist = d;
                        best = g as u32;
                    }
                }
                best
            })
            .collect();

        let mut counts = vec![0u32; groups];
        for &g in &owners {
            counts[g as usize] += 1;
        }
        let mut offsets = vec![0u32; groups + 1];
        for g in 0..groups {
            offsets[g + 1] = offsets[g] + counts[g];
        }
        let mut cursors = offsets.clone();
        let mut members = vec![0u32; k];
        for (c, &g) in owners.iter().enumerate() {
            let slot = &mut cursors[g as usize];
            members[*slot as usize] = c as u32;
            *slot += 1;
        }

        Self {
            reps,
            offsets,
            members,
        }
    }

    fn groups(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Nearest centroid to `v`, searching only the nearest `probes` groups.
    fn nearest(&self, v: &[f32], centroids: &[f32], stride: usize, probes: usize) -> u32 {
        let groups = self.groups();
        let probes = probes.min(groups);

        // Keep the `probes` closest groups. `probes` is tiny, so a linear
        // insertion beats a heap.
        let mut best_groups = [(f32::INFINITY, 0u32); SH_COARSE_PROBES];
        for g in 0..groups {
            let d = sq_distance(v, &self.reps[g * stride..(g + 1) * stride]);
            if d < best_groups[probes - 1].0 {
                let mut slot = probes - 1;
                while slot > 0 && best_groups[slot - 1].0 > d {
                    best_groups[slot] = best_groups[slot - 1];
                    slot -= 1;
                }
                best_groups[slot] = (d, g as u32);
            }
        }

        let mut best = 0u32;
        let mut best_dist = f32::INFINITY;
        for &(dist, g) in &best_groups[..probes] {
            if !dist.is_finite() {
                continue;
            }
            let start = self.offsets[g as usize] as usize;
            let end = self.offsets[g as usize + 1] as usize;
            for &c in &self.members[start..end] {
                let idx = c as usize;
                let d = sq_distance(v, &centroids[idx * stride..(idx + 1) * stride]);
                if d < best_dist {
                    best_dist = d;
                    best = c;
                }
            }
        }
        best
    }
}

/// k-means over per-splat SH coefficient vectors.
///
/// Returns `(labels, centroids)` where `labels[i]` indexes `centroids`, and
/// each centroid is `stride` floats long.
///
/// Initialisation is a strided pick over the input rather than k-means++:
/// with tens of thousands of clusters the seeding cost dominates the
/// refinement, and the vectors are already Morton-adjacent by the time we
/// get here. Iterations are capped rather than run to convergence — this
/// runs inside an interactive export.
///
/// Assignment goes through a [`CoarseIndex`], so it is approximate: see the
/// note above the constants.
fn sh_kmeans(vectors: &[f32], stride: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let n = vectors.len() / stride;
    let k = k.min(n).max(1);

    let mut centroids = vec![0.0f32; k * stride];
    let step = n.div_ceil(k);
    for c in 0..k {
        let src = (c * step).min(n - 1);
        centroids[c * stride..(c + 1) * stride]
            .copy_from_slice(&vectors[src * stride..(src + 1) * stride]);
    }

    let mut labels = vec![0u32; n];

    for _ in 0..SH_KMEANS_ITERATIONS {
        let index = CoarseIndex::build(&centroids, stride, SH_COARSE_GROUPS);

        let next: Vec<u32> = vectors
            .par_chunks_exact(stride)
            .map(|v| index.nearest(v, &centroids, stride, SH_COARSE_PROBES))
            .collect();
        let moved = next != labels;
        labels = next;
        if !moved {
            break;
        }

        // Counting-sort the point ids by label, then average each cluster in
        // parallel. Accumulating per-thread sums instead would need
        // k × stride floats per thread — hundreds of megabytes at these
        // cluster counts.
        let mut counts = vec![0u32; k + 1];
        for &c in &labels {
            counts[c as usize + 1] += 1;
        }
        for c in 0..k {
            counts[c + 1] += counts[c];
        }
        let starts = counts.clone();
        let mut cursors = counts;
        let mut sorted = vec![0u32; n];
        for (i, &c) in labels.iter().enumerate() {
            let slot = &mut cursors[c as usize];
            sorted[*slot as usize] = i as u32;
            *slot += 1;
        }

        centroids
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(c, centroid)| {
                let start = starts[c] as usize;
                let end = starts[c + 1] as usize;
                if start == end {
                    // Empty cluster keeps its previous position.
                    return;
                }
                let mut sums = vec![0.0f32; stride];
                for &i in &sorted[start..end] {
                    let v = &vectors[i as usize * stride..(i as usize + 1) * stride];
                    for (s, x) in sums.iter_mut().zip(v) {
                        *s += x;
                    }
                }
                let inv = 1.0 / (end - start) as f32;
                for (out, s) in centroid.iter_mut().zip(&sums) {
                    *out = s * inv;
                }
            });
    }

    (labels, centroids)
}
```

Add the rayon prelude import at the top of `sog.rs`, beside the existing
`use` lines:

```rust
use rayon::prelude::*;
```

Then, inside `write_sog`, insert this block immediately before the
`// --- archive ---` comment:

```rust
    // --- higher-order SH -------------------------------------------------
    let sh_dim = dim_for_degree(splats.sh_degree);
    let mut sh_files: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut sh_meta = None;
    if sh_dim > 0 {
        let stride = sh_dim * 3;
        // Reorder the SH vectors to match the Morton ordering used above.
        let mut ordered = vec![0.0f32; count * stride];
        for (dst, &src) in order.iter().enumerate() {
            ordered[dst * stride..(dst + 1) * stride]
                .copy_from_slice(&splats.sh[src * stride..(src + 1) * stride]);
        }

        let clusters = SH_MAX_CLUSTERS.min(count);
        let (labels, centroids) = sh_kmeans(&ordered, stride, clusters);
        let cluster_count = centroids.len() / stride;

        let sh_codebook = build_codebook(&centroids);

        // Centroids: SH_CENTROIDS_PER_ROW entries per row, sh_dim pixels each.
        let c_width = (SH_CENTROIDS_PER_ROW * sh_dim) as u32;
        let c_height = (cluster_count.div_ceil(SH_CENTROIDS_PER_ROW)) as u32;
        let mut centroid_px = vec![0u8; (c_width as usize) * (c_height as usize) * 3];
        for cluster in 0..cluster_count {
            let row = cluster / SH_CENTROIDS_PER_ROW;
            let col = cluster % SH_CENTROIDS_PER_ROW;
            for k in 0..sh_dim {
                let x = col * sh_dim + k;
                let base = (row * c_width as usize + x) * 3;
                for c in 0..3 {
                    centroid_px[base + c] =
                        codebook_index(&sh_codebook, centroids[cluster * stride + k * 3 + c]);
                }
            }
        }

        // Labels: 16-bit split across R and G.
        let mut label_px = vec![0u8; pixels * 3];
        for i in 0..pixels {
            let label = labels[i.min(count - 1)];
            label_px[i * 3] = (label & 0xff) as u8;
            label_px[i * 3 + 1] = ((label >> 8) & 0xff) as u8;
        }

        sh_files.push((
            "shN_centroids.webp",
            encode_webp(&centroid_px, c_width, c_height, ExtendedColorType::Rgb8)?,
        ));
        sh_files.push((
            "shN_labels.webp",
            encode_webp(&label_px, width, height, ExtendedColorType::Rgb8)?,
        ));
        sh_meta = Some(serde_json::json!({
            "count": cluster_count,
            "bands": splats.sh_degree,
            "codebook": sh_codebook,
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        }));
    }
```

Then extend the `meta` value so the block is included when present. Replace
the `let meta = serde_json::json!({ ... });` statement's closing lines so it
reads:

```rust
    let mut meta = serde_json::json!({
        "version": VERSION,
        "asset": { "generator": concat!("opengaussian ", env!("CARGO_PKG_VERSION")) },
        "count": count,
        "antialias": false,
        "means": {
            "mins": mins,
            "maxs": maxs,
            "files": ["means_l.webp", "means_u.webp"],
        },
        "scales": { "codebook": scale_codebook, "files": ["scales.webp"] },
        "quats": { "files": ["quats.webp"] },
        "sh0": { "codebook": sh0_codebook, "files": ["sh0.webp"] },
    });
    if let Some(shn) = sh_meta {
        meta["shN"] = shn;
    }
```

Finally, write the SH textures into the archive by adding this loop directly
after the existing texture-writing `for` loop and before `zip.finish()?`:

```rust
    for (name, data) in &sh_files {
        zip.start_file(*name, options)?;
        zip.write_all(data)?;
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cargo test -p og-io --test export_sog
```

Expected: PASS, 10 tests.

- [ ] **Step 5: Measure encoding time on a realistic scene**

The k-means pass is the one real performance risk in this plan. Measure it
with a temporary test that is deleted before committing.

Add this to `crates/og-io/tests/export_sog.rs`:

```rust
#[test]
#[ignore = "timing measurement, not a correctness check"]
fn time_large_scene() {
    let n = 1_000_000;
    let mut splats = SplatBuffers {
        sh_degree: 3,
        ..Default::default()
    };
    for i in 0..n {
        let f = i as f32 * 0.001;
        splats.means.push([f.sin() * 5.0, f.cos() * 5.0, (f * 0.5).sin()]);
        splats.scales.push([-4.0, -3.8, -4.2]);
        splats.rotations.push([f.sin(), 0.0, 0.0, f.cos()]);
        splats.alphas.push(f.sin());
        splats.colors.push([f.sin(), f.cos(), 0.1]);
        for k in 0..45 {
            splats.sh.push(((i + k) as f32 * 0.0001).sin());
        }
    }
    let start = std::time::Instant::now();
    let _ = write_to_vec(&splats);
    println!("write_sog for {n} splats took {:?}", start.elapsed());
}
```

Run it in release mode:

```bash
cargo test -p og-io --release --test export_sog -- --ignored --nocapture time_large_scene
```

Expected: a printed duration in the tens of seconds. The brute-force
version this replaced never finished a single 16384-cluster iteration in
ten minutes, so any completed run is already the win; the question is
whether it is tolerable inside an interactive export.

Tuning, in this order, if it is too slow:

1. Lower `SH_COARSE_PROBES` to `2` — halves assignment work, costs accuracy.
2. Raise `SH_COARSE_GROUPS` to `512` — smaller groups mean fewer centroids
   scanned per probe, but more coarse distances per point.
3. Lower `SH_MAX_CLUSTERS` to `16_384`.

Re-run after each change and record every measurement, plus the final
constants, in the commit message. Re-run `sh_palette_approximates_input`
and `ivf_assignment_matches_brute_force` after any tuning — they are what
stops a speed win from silently becoming a quality loss.

Delete `time_large_scene` before committing — the committed suite must stay
fast.

- [ ] **Step 6: Commit**

```bash
cargo fmt
git add crates/og-io/
git commit -m "feat(io): SOG higher-order SH palette"
```

---

### Task 5: glTF `KHR_gaussian_splatting` writer

**Files:**
- Create: `crates/og-io/src/export/gltf.rs`
- Create: `crates/og-io/tests/export_gltf.rs`
- Modify: `crates/og-io/src/export/mod.rs`

**Interfaces:**
- Consumes: `SplatBuffers`, `sigmoid`, `dim_for_degree` (Task 1).
- Produces:
  - `pub fn write_glb(w: impl Write, splats: &SplatBuffers) -> Result<(), GltfError>`
  - `pub enum GltfError` with variants `InconsistentLengths { .. }`,
    `UnsupportedShDegree(u8)`, `TooManySplats(usize)`, `Encode(String)`,
    `Io(#[from] std::io::Error)`

- [ ] **Step 1: Write the failing test**

Create `crates/og-io/tests/export_gltf.rs`:

```rust
//! GLB writer tests for KHR_gaussian_splatting.

use og_io::export::SplatBuffers;
use og_io::export::gltf::write_glb;

fn sample_splats(sh_degree: u8) -> SplatBuffers {
    let n = 16;
    let dim = match sh_degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    };
    let mut s = SplatBuffers {
        sh_degree,
        ..Default::default()
    };
    for i in 0..n {
        let f = i as f32;
        s.means.push([f, -f, f * 0.5]);
        s.scales.push([-4.0, -3.0, -5.0]);
        s.rotations.push([0.0, 0.0, 0.0, 1.0]);
        s.alphas.push(f * 0.2 - 1.5);
        s.colors.push([0.1, 0.2, 0.3]);
        for k in 0..dim * 3 {
            s.sh.push((i * dim * 3 + k) as f32 * 0.001);
        }
    }
    s
}

fn write_to_vec(splats: &SplatBuffers) -> Vec<u8> {
    let mut out = Vec::new();
    write_glb(&mut out, splats).expect("write_glb failed");
    out
}

/// Split a GLB into its parsed JSON chunk and its binary chunk.
fn split_glb(glb: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&glb[0..4], b"glTF", "magic");
    assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2, "version");
    assert_eq!(
        u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize,
        glb.len(),
        "header length must match the file size"
    );

    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb[16..20], b"JSON", "first chunk must be JSON");
    assert_eq!(json_len % 4, 0, "JSON chunk must be 4-byte aligned");
    let json_end = 20 + json_len;
    let json: serde_json::Value =
        serde_json::from_slice(&glb[20..json_end]).expect("JSON chunk is not valid JSON");

    let bin_len = u32::from_le_bytes(glb[json_end..json_end + 4].try_into().unwrap()) as usize;
    assert_eq!(&glb[json_end + 4..json_end + 8], b"BIN\0", "second chunk");
    assert_eq!(bin_len % 4, 0, "BIN chunk must be 4-byte aligned");
    let bin = glb[json_end + 8..json_end + 8 + bin_len].to_vec();
    (json, bin)
}

#[test]
fn declares_the_extension_as_required() {
    let (json, _) = split_glb(&write_to_vec(&sample_splats(0)));
    let used: Vec<&str> = json["extensionsUsed"]
        .as_array()
        .expect("extensionsUsed")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    assert!(used.contains(&"KHR_gaussian_splatting"));
    let required: Vec<&str> = json["extensionsRequired"]
        .as_array()
        .expect("extensionsRequired")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    assert!(required.contains(&"KHR_gaussian_splatting"));
}

#[test]
fn primitive_is_points_with_required_attributes() {
    let (json, _) = split_glb(&write_to_vec(&sample_splats(0)));
    let prim = &json["meshes"][0]["primitives"][0];
    assert_eq!(prim["mode"], 0, "mode must be POINTS");
    let attrs = prim["attributes"].as_object().expect("attributes");
    for name in [
        "POSITION",
        "KHR_gaussian_splatting:ROTATION",
        "KHR_gaussian_splatting:SCALE",
        "KHR_gaussian_splatting:OPACITY",
        "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0",
    ] {
        assert!(attrs.contains_key(name), "missing attribute {name}");
    }
    let ext = &prim["extensions"]["KHR_gaussian_splatting"];
    assert_eq!(ext["kernel"], "ellipse");
    assert!(ext["colorSpace"].is_string());
}

#[test]
fn sh_degrees_are_complete_and_cumulative() {
    for (degree, expected) in [(0u8, 1usize), (1, 4), (2, 9), (3, 16)] {
        let (json, _) = split_glb(&write_to_vec(&sample_splats(degree)));
        let attrs = json["meshes"][0]["primitives"][0]["attributes"]
            .as_object()
            .expect("attributes");
        let sh_count = attrs
            .keys()
            .filter(|k| k.starts_with("KHR_gaussian_splatting:SH_DEGREE_"))
            .count();
        assert_eq!(sh_count, expected, "degree {degree} SH attribute count");
        // Every degree up to `degree` must be fully present.
        for d in 0..=degree {
            for m in 0..(2 * d + 1) {
                let key = format!("KHR_gaussian_splatting:SH_DEGREE_{d}_COEF_{m}");
                assert!(attrs.contains_key(&key), "missing {key}");
            }
        }
    }
}

#[test]
fn accessors_cover_the_bin_chunk_and_decode_correctly() {
    let splats = sample_splats(0);
    let (json, bin) = split_glb(&write_to_vec(&splats));
    let accessors = json["accessors"].as_array().expect("accessors");
    let views = json["bufferViews"].as_array().expect("bufferViews");

    for accessor in accessors {
        assert_eq!(accessor["count"], splats.means.len());
        let view = &views[accessor["bufferView"].as_u64().expect("view") as usize];
        let end = view["byteOffset"].as_u64().unwrap_or(0) + view["byteLength"].as_u64().expect("len");
        assert!(end as usize <= bin.len(), "bufferView runs past the BIN chunk");
    }

    let read_floats = |accessor_index: usize, components: usize| -> Vec<f32> {
        let accessor = &accessors[accessor_index];
        let view = &views[accessor["bufferView"].as_u64().expect("view") as usize];
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().expect("len") as usize;
        bin[offset..offset + len]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect::<Vec<f32>>()
            .chunks_exact(components)
            .flatten()
            .copied()
            .collect()
    };

    let attrs = json["meshes"][0]["primitives"][0]["attributes"]
        .as_object()
        .expect("attributes");

    let positions = read_floats(
        attrs["POSITION"].as_u64().expect("index") as usize,
        3,
    );
    for (i, want) in splats.means.iter().enumerate() {
        for c in 0..3 {
            assert!((positions[i * 3 + c] - want[c]).abs() < 1e-6);
        }
    }

    // Scales are exponentiated out of log domain and must be non-negative.
    let scales = read_floats(
        attrs["KHR_gaussian_splatting:SCALE"].as_u64().expect("index") as usize,
        3,
    );
    for (i, want) in splats.scales.iter().enumerate() {
        for c in 0..3 {
            let got = scales[i * 3 + c];
            assert!(got >= 0.0, "scale must not be negative");
            assert!((got - want[c].exp()).abs() < 1e-5);
        }
    }

    // Opacity is sigmoid-decoded out of logit space.
    let opacity = read_floats(
        attrs["KHR_gaussian_splatting:OPACITY"]
            .as_u64()
            .expect("index") as usize,
        1,
    );
    for (i, logit) in splats.alphas.iter().enumerate() {
        let want = 1.0 / (1.0 + (-logit).exp());
        assert!((opacity[i] - want).abs() < 1e-6);
    }
}

#[test]
fn rejects_inconsistent_buffers() {
    let mut splats = sample_splats(0);
    splats.colors.pop();
    let mut out = Vec::new();
    assert!(write_glb(&mut out, &splats).is_err());
}

#[test]
fn rejects_empty_input_without_panicking() {
    let mut out = Vec::new();
    let err = write_glb(&mut out, &SplatBuffers::default())
        .expect_err("an empty scene has nothing to export");
    assert!(err.to_string().contains("no splats"));
}
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cargo test -p og-io --test export_gltf
```

Expected: FAIL to compile with `unresolved import og_io::export::gltf`.

- [ ] **Step 3: Write the implementation**

Create `crates/og-io/src/export/gltf.rs`:

```rust
//! glTF 2.0 `KHR_gaussian_splatting` writer, GLB container.
//!
//! Spec: <https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md>
//! consulted 2026-07-19, when the extension was a **Release Candidate** and
//! not yet ratified. Re-read the registry before assuming this output is
//! still conformant.
//!
//! All attributes are written as float accessors. The spec permits
//! normalized byte/short variants for rotation, scale and opacity; we do not
//! use them, on the grounds that a provisional format is the wrong place to
//! spend correctness risk on size.

use std::io::Write;

use super::{SplatBuffers, dim_for_degree, sigmoid};

const EXTENSION: &str = "KHR_gaussian_splatting";
const MODE_POINTS: u32 = 0;
const COMPONENT_FLOAT: u32 = 5126;
const TARGET_ARRAY_BUFFER: u32 = 34962;

#[derive(Debug, thiserror::Error)]
pub enum GltfError {
    #[error(
        "inconsistent splat buffer lengths: means={means}, scales={scales}, \
         rotations={rotations}, alphas={alphas}, colors={colors}, sh={sh} \
         (expected sh len {expected_sh} for degree {sh_degree})"
    )]
    InconsistentLengths {
        means: usize,
        scales: usize,
        rotations: usize,
        alphas: usize,
        colors: usize,
        sh: usize,
        expected_sh: usize,
        sh_degree: u8,
    },
    #[error("unsupported SH degree {0} (KHR_gaussian_splatting supports 0..=3)")]
    UnsupportedShDegree(u8),
    #[error("too many splats for glTF ({0} > u32::MAX)")]
    TooManySplats(usize),
    #[error("encoding {0}")]
    Encode(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

fn validate(splats: &SplatBuffers) -> Result<u32, GltfError> {
    if splats.sh_degree > 3 {
        return Err(GltfError::UnsupportedShDegree(splats.sh_degree));
    }
    let n = splats.means.len();
    let expected_sh = n * dim_for_degree(splats.sh_degree) * 3;
    if splats.scales.len() != n
        || splats.rotations.len() != n
        || splats.alphas.len() != n
        || splats.colors.len() != n
        || splats.sh.len() != expected_sh
    {
        return Err(GltfError::InconsistentLengths {
            means: n,
            scales: splats.scales.len(),
            rotations: splats.rotations.len(),
            alphas: splats.alphas.len(),
            colors: splats.colors.len(),
            sh: splats.sh.len(),
            expected_sh,
            sh_degree: splats.sh_degree,
        });
    }
    u32::try_from(n).map_err(|_| GltfError::TooManySplats(n))
}

/// Accumulates float attribute arrays into the BIN chunk, emitting one
/// bufferView and one accessor per attribute.
struct BinBuilder {
    data: Vec<u8>,
    views: Vec<serde_json::Value>,
    accessors: Vec<serde_json::Value>,
    count: usize,
}

impl BinBuilder {
    fn new(count: usize) -> Self {
        Self {
            data: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
            count,
        }
    }

    /// Append `values` (already interleaved, `components` per element) and
    /// return the index of the accessor describing them.
    fn push(&mut self, values: &[f32], components: usize, ty: &str) -> usize {
        let offset = self.data.len();
        for v in values {
            self.data.extend_from_slice(&v.to_le_bytes());
        }
        let length = self.data.len() - offset;

        self.views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": length,
            "target": TARGET_ARRAY_BUFFER,
        }));
        self.accessors.push(serde_json::json!({
            "bufferView": self.views.len() - 1,
            "componentType": COMPONENT_FLOAT,
            "count": self.count,
            "type": ty,
        }));
        debug_assert_eq!(values.len(), self.count * components);
        self.accessors.len() - 1
    }
}

/// Write a binary glTF (`.glb`) holding the splats.
pub fn write_glb(mut w: impl Write, splats: &SplatBuffers) -> Result<(), GltfError> {
    let count = validate(splats)? as usize;
    if count == 0 {
        // glTF accessors must describe at least one element.
        return Err(GltfError::Encode("no splats to export".to_owned()));
    }
    let mut bin = BinBuilder::new(count);
    let mut attributes = serde_json::Map::new();

    let positions: Vec<f32> = splats.means.iter().flatten().copied().collect();
    attributes.insert(
        "POSITION".to_owned(),
        bin.push(&positions, 3, "VEC3").into(),
    );

    let rotations: Vec<f32> = splats.rotations.iter().flatten().copied().collect();
    attributes.insert(
        format!("{EXTENSION}:ROTATION"),
        bin.push(&rotations, 4, "VEC4").into(),
    );

    // Scales are stored log-domain during training; the spec wants linear,
    // non-negative values.
    let scales: Vec<f32> = splats
        .scales
        .iter()
        .flatten()
        .map(|s| s.exp().max(0.0))
        .collect();
    attributes.insert(
        format!("{EXTENSION}:SCALE"),
        bin.push(&scales, 3, "VEC3").into(),
    );

    let opacity: Vec<f32> = splats.alphas.iter().map(|a| sigmoid(*a)).collect();
    attributes.insert(
        format!("{EXTENSION}:OPACITY"),
        bin.push(&opacity, 1, "SCALAR").into(),
    );

    let dc: Vec<f32> = splats.colors.iter().flatten().copied().collect();
    attributes.insert(
        format!("{EXTENSION}:SH_DEGREE_0_COEF_0"),
        bin.push(&dc, 3, "VEC3").into(),
    );

    // Higher degrees. `splats.sh` is coefficient-major, channel-minor, with
    // DC already split out into `colors`, so coefficient `k` of splat `i`
    // occupies `sh[i * stride + k * 3 ..][..3]`. Coefficients run in the
    // spec's own m = -l..+l order within each degree.
    let sh_dim = dim_for_degree(splats.sh_degree);
    if sh_dim > 0 {
        let stride = sh_dim * 3;
        let mut coefficient = 0usize;
        for degree in 1..=splats.sh_degree {
            for m in 0..(2 * degree as usize + 1) {
                let mut values = Vec::with_capacity(count * 3);
                for i in 0..count {
                    let base = i * stride + coefficient * 3;
                    values.extend_from_slice(&splats.sh[base..base + 3]);
                }
                attributes.insert(
                    format!("{EXTENSION}:SH_DEGREE_{degree}_COEF_{m}"),
                    bin.push(&values, 3, "VEC3").into(),
                );
                coefficient += 1;
            }
        }
    }

    let json = serde_json::json!({
        "asset": {
            "version": "2.0",
            "generator": concat!("opengaussian ", env!("CARGO_PKG_VERSION")),
        },
        "extensionsUsed": [EXTENSION],
        "extensionsRequired": [EXTENSION],
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": attributes,
                "mode": MODE_POINTS,
                "extensions": {
                    EXTENSION: {
                        "kernel": "ellipse",
                        "colorSpace": "srgb_rec709_display",
                    },
                },
            }],
        }],
        "buffers": [{ "byteLength": bin.data.len() }],
        "bufferViews": bin.views,
        "accessors": bin.accessors,
    });

    let mut json_bytes =
        serde_json::to_vec(&json).map_err(|e| GltfError::Encode(e.to_string()))?;
    // Chunks are 4-byte aligned: JSON pads with spaces, BIN pads with zeros.
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.data;
    while bin_bytes.len() % 4 != 0 {
        bin_bytes.push(0);
    }

    let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    w.write_all(b"glTF")?;
    w.write_all(&2u32.to_le_bytes())?;
    w.write_all(&(total as u32).to_le_bytes())?;
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(b"JSON")?;
    w.write_all(&json_bytes)?;
    w.write_all(&(bin_bytes.len() as u32).to_le_bytes())?;
    w.write_all(b"BIN\0")?;
    w.write_all(&bin_bytes)?;
    Ok(())
}
```

Register the module in `crates/og-io/src/export/mod.rs` by adding above
`pub mod sog;`:

```rust
pub mod gltf;
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cargo test -p og-io --test export_gltf
```

Expected: PASS, 6 tests.

Note the `buffers[0]` entry declares `byteLength` as the *unpadded* BIN
length while the chunk itself is padded. If a validator objects, set
`byteLength` to the padded length — the test asserts bufferViews fit inside
the chunk, which holds either way.

- [ ] **Step 5: Verify against a real viewer**

The two details flagged in the spec cannot be settled by reading. Export a
`.glb` and load it:

```bash
cargo test -p og-io --test export_gltf
```

Then open the produced file in the PlayCanvas Viewer
(<https://playcanvas.com/viewer>) or another `KHR_gaussian_splatting`-capable
viewer, and check:

1. Colours are correct, not washed out or over-saturated. If they are wrong,
   switch `colorSpace` to `"lin_rec709_display"` and re-check.
2. View-dependent shading behaves sensibly when orbiting a degree-3 export.
   If specular highlights swim or invert, the SH coefficient ordering in the
   `for m in ...` loop does not match the spec's `m = -l..+l` and needs
   remapping.

Record whichever values proved correct in the spec's glTF section, replacing
the two open verification notes.

- [ ] **Step 6: Commit**

```bash
cargo fmt
git add crates/og-io/
git commit -m "feat(io): glTF KHR_gaussian_splatting GLB export"
```

---

### Task 6: Read splats back from a checkpoint

**Files:**
- Modify: `crates/og-train/src/session.rs`
- Modify: `crates/og-train/src/lib.rs`

**Interfaces:**
- Consumes: `og_io::export::SplatBuffers`, re-exported as
  `og_train::RawSplats`.
- Produces:
  ```rust
  pub async fn read_splats_from_checkpoint(
      path: &Path,
      device: burn_wgpu::WgpuDevice,
  ) -> anyhow::Result<RawSplats>
  ```

- [ ] **Step 1: Promote `burn-wgpu` to a real dependency**

`crates/og-train/Cargo.toml` currently lists `burn-wgpu` only under
`[dev-dependencies]`. Move it into `[dependencies]`, keeping the list
alphabetical:

```toml
burn-wgpu = { workspace = true }
```

Leave the `[dev-dependencies]` entry out — a normal dependency is already
visible to tests. This is the same `WgpuDevice` type
`Viewport::burn_device` returns (`apps/opengaussian/src/viewport.rs:728`),
so no conversion is needed at the call site beyond the `.into()` that
`into_splats` already expects.

- [ ] **Step 2: Add the function**

In `crates/og-train/src/session.rs`, add directly below the existing
`pub async fn read_splats_from(view: &SplatView) -> Option<RawSplats>`:

```rust
/// Decode a checkpoint PLY back into CPU-side splat buffers.
///
/// Routes through `into_splats` and the existing GPU readback rather than
/// reading `SplatData`'s vectors directly: its quaternion component order
/// and SH coefficient layout are brush-internal, and going through the same
/// path the live session uses guarantees both produce identical
/// `RawSplats`.
pub async fn read_splats_from_checkpoint(
    path: &Path,
    device: burn_wgpu::WgpuDevice,
) -> anyhow::Result<RawSplats> {
    use brush_render::gaussian_splats::SplatRenderMode;

    let file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("opening {}", path.display()))?;
    let message = brush_serde::load_splat_from_ply(file, None)
        .await
        .with_context(|| format!("parsing {}", path.display()))?;
    let splats = message
        .data
        .into_splats(&device.into(), SplatRenderMode::Default);
    read_splats(splats).await
}
```

This mirrors `Window::debug_open_ply` in
`apps/opengaussian/src/window.rs:580`, which already performs exactly this
`load_splat_from_ply` → `into_splats` conversion with the same device type.

- [ ] **Step 3: Export it**

In `crates/og-train/src/lib.rs`, add `read_splats_from_checkpoint` to the
existing `pub use session::{...}` list, keeping the list alphabetical.

- [ ] **Step 4: Verify it compiles**

```bash
cargo check -p og-train
```

Expected: no errors. There is no unit test here: the function needs a live
wgpu device, so it is covered by the end-to-end suite in Task 7 instead.

- [ ] **Step 5: Commit**

```bash
cargo fmt
git add crates/og-train/
git commit -m "feat(train): decode splats from a checkpoint PLY"
```

---

### Task 7: Wire up the Export stage

Removes the live-session gate and offers all four formats. Documentation
lands here too, since this is the task that makes the feature user-visible.

**Files:**
- Modify: `apps/opengaussian/src/stages/export.rs`
- Modify: `README.md`

**Interfaces:**
- Consumes: `og_io::export::sog::write_sog` (Task 3/4),
  `og_io::export::gltf::write_glb` (Task 5),
  `og_train::read_splats_from_checkpoint` (Task 6).
- Produces: no library API.

- [ ] **Step 1: Extend the `Format` enum**

In `apps/opengaussian/src/stages/export.rs`, replace the `Format` enum and
its `impl` with:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Ply,
    Spz,
    Sog,
    Gltf,
}

impl Format {
    fn extension(self) -> &'static str {
        match self {
            Format::Ply => "ply",
            Format::Spz => "spz",
            Format::Sog => "sog",
            Format::Gltf => "glb",
        }
    }

    fn filter_name(self) -> &'static str {
        match self {
            Format::Ply => "PLY splats",
            Format::Spz => "SPZ splats",
            Format::Sog => "SOG splats",
            Format::Gltf => "glTF binary",
        }
    }
}

const FORMATS: &[&str] = &["PLY", "SPZ", "SOG", "glTF (provisional)"];
```

Delete the old `FORMATS_LIVE` and `FORMATS_CHECKPOINT` constants.

- [ ] **Step 2: Replace the conditional combo-row logic**

In the `imp` struct definition, delete the `pub spz_offered: Cell<bool>`
field. Then in `refresh_state`, replace the whole block that begins
`if imp.spz_offered.get() != session_alive || imp.format_row.model().is_none()`
and ends just before `imp.state_stack.set_visible_child_name("ready");` with:

```rust
        if imp.format_row.model().is_none() {
            imp.format_row
                .set_model(Some(&gtk::StringList::new(FORMATS)));
            imp.format_row.set_selected(0);
        }
        imp.format_row.set_tooltip_text(Some(
            "glTF uses KHR_gaussian_splatting, a release candidate that may \
             change before ratification",
        ));
        imp.source_row.set_subtitle(if session_alive {
            &format!("Live training session (iteration {last_iter})")
        } else {
            "Newest saved checkpoint"
        });
```

Replace `selected_format` with:

```rust
    fn selected_format(&self) -> Format {
        match self.imp().format_row.selected() {
            1 => Format::Spz,
            2 => Format::Sog,
            3 => Format::Gltf,
            _ => Format::Ply,
        }
    }
```

In `export_flow`, replace the `filter.set_name(Some(match format { ... }))`
expression with:

```rust
        filter.set_name(Some(format.filter_name()));
```

- [ ] **Step 3: Capture the burn device before spawning**

In `begin_export`, add directly after the `let edited = win.cleanup_export_splats();`
line:

```rust
        let device = win.viewport().burn_device();
```

and change the spawned closure to pass it through:

```rust
        crate::runtime().spawn(async move {
            let _ = tx.send(run_export(format, view, edited, device, checkpoints_dir, job_path).await);
        });
```

- [ ] **Step 4: Rewrite `run_export` around a single splat source**

Replace the entire `async fn run_export` with:

```rust
async fn run_export(
    format: Format,
    view: Option<SplatView>,
    edited: Option<og_train::Splats>,
    device: Option<burn_wgpu::WgpuDevice>,
    checkpoints_dir: PathBuf,
    path: PathBuf,
) -> anyhow::Result<()> {
    use anyhow::Context as _;

    let live = view.as_ref().is_some_and(|v| !v.is_empty());

    // PLY from an unedited checkpoint stays a file copy: decoding and
    // re-encoding a PLY we already have on disk would only lose precision.
    if format == Format::Ply && edited.is_none() && !live {
        let newest = tokio::task::spawn_blocking(move || newest_checkpoint(&checkpoints_dir))
            .await
            .context("checkpoint scan task failed")?
            .context("no checkpoint found — run training again")?;
        create_parent(&path).await?;
        tokio::fs::copy(&newest, &path)
            .await
            .with_context(|| format!("copying {} to {}", newest.display(), path.display()))?;
        return Ok(());
    }

    if format == Format::Ply {
        create_parent(&path).await?;
        return match edited {
            Some(splats) => og_train::export_ply_splats(splats, &path).await,
            None => og_train::export_ply_from(view.as_ref().expect("live implies Some"), &path).await,
        };
    }

    let raw = match edited {
        Some(splats) => og_train::read_splats(splats).await?,
        None if live => og_train::read_splats_from(view.as_ref().expect("live implies Some"))
            .await
            .context("no splats available to export yet")?,
        None => {
            let device = device.context("Viewer is still starting up — try again in a moment")?;
            let newest = tokio::task::spawn_blocking(move || newest_checkpoint(&checkpoints_dir))
                .await
                .context("checkpoint scan task failed")?
                .context("no checkpoint found — run training again")?;
            og_train::read_splats_from_checkpoint(&newest, device).await?
        }
    };

    create_parent(&path).await?;
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        // Write beside the target and rename, so a failure never leaves a
        // half-written file where the user asked for their export.
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut temp = tempfile::NamedTempFile::new_in(dir)
            .with_context(|| format!("creating a temporary file in {}", dir.display()))?;
        match format {
            Format::Spz => {
                og_io::export::spz::write_spz(&mut temp, &raw).context("encoding SPZ")?;
            }
            Format::Sog => {
                og_io::export::sog::write_sog(&mut temp, &raw).context("encoding SOG")?;
            }
            Format::Gltf => {
                og_io::export::gltf::write_glb(&mut temp, &raw).context("encoding glTF")?;
            }
            Format::Ply => unreachable!("PLY is handled above"),
        }
        temp.flush().context("flushing export")?;
        temp.persist(&path)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    })
    .await
    .context("export write task failed")?
}

async fn create_parent(path: &Path) -> anyhow::Result<()> {
    use anyhow::Context as _;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    Ok(())
}
```

Update the imports at the top of the file: drop `use og_io::spz::write_spz;`,
and add `use std::path::Path;` if it is not already imported. `burn_wgpu` is
already a dependency of the app, so `burn_wgpu::WgpuDevice` resolves without
a new import; that is exactly what `Viewport::burn_device` returns
(`apps/opengaussian/src/viewport.rs:728`).

`tempfile` is currently a **dev-dependency only** in
`apps/opengaussian/Cargo.toml`. Move it into `[dependencies]`:

```toml
tempfile.workspace = true
```

and delete the now-redundant `[dev-dependencies]` entry.

- [ ] **Step 5: Verify it builds and the app runs**

```bash
cargo fmt
cargo clippy -p opengaussian -- -D warnings
cargo build -p opengaussian
```

Expected: clean build. Then run the app, open a project that already has a
checkpoint on disk, go straight to Export **without training**, and confirm
all four formats appear and each writes a non-empty file.

- [ ] **Step 6: Add an end-to-end test**

Append to `tests-e2e/pipeline.rs` a test following the file's existing
conventions that trains a tiny scene, then exports SOG and glTF from the
resulting checkpoint with no live session, asserting both files are non-empty
and that the SOG archive's `meta.json` reports the expected splat count.
Match the existing tests' setup helpers and `#[ignore]`/feature gating rather
than inventing a new harness — read the top of `tests-e2e/pipeline.rs` first
and follow what is there.

```bash
cargo test -p tests-e2e
```

Expected: PASS, including the new test.

- [ ] **Step 7: Update the README**

In `README.md`, replace the Export bullet in the "What it does (v1)" list
with:

```markdown
4. **Export** — save the result as standard binary **PLY**, compact **[SPZ]**,
   **[SOG]** (roughly 20x smaller than PLY, loads in PlayCanvas and SuperSplat),
   or **[glTF]** with the `KHR_gaussian_splatting` extension. The glTF
   extension is a Khronos release candidate and may change before
   ratification.
```

and add these link definitions beside the existing `[SPZ]:` line:

```markdown
[SOG]: https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/
[glTF]: https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting
```

- [ ] **Step 8: Commit**

```bash
cargo fmt
git add apps/opengaussian/ tests-e2e/ README.md
git commit -m "feat(app): offer SOG and glTF export, and export from checkpoints"
```

---

## Verification

Before considering the plan complete, run the full suite and confirm the
claims this work makes:

```bash
cargo fmt --check
cargo clippy --workspace -- -D warnings
cargo test --workspace
```

Then, by hand:

1. Export the same scene as PLY and as SOG. Confirm the `.sog` is roughly an
   order of magnitude smaller. If it is not, the SH palette is not doing its
   job.
2. Load the `.sog` in the SuperSplat editor (<https://superspl.at/editor>).
   It must render, not just parse.
3. Load the `.glb` in a `KHR_gaussian_splatting`-capable viewer and resolve
   the `colorSpace` and SH-ordering questions from Task 5 Step 5.
4. Update the spec's two open verification notes with what you found.
