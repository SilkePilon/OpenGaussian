# SOG and glTF Splat Export — Design

Date: 2026-07-19
Status: approved

## Goal

Add two export formats to OpenGaussian: PlayCanvas **SOG** (Spatially Ordered
Gaussians, ~20x smaller than PLY) and Khronos **glTF `KHR_gaussian_splatting`**
(`.glb`). Both write the trained model from the Export stage alongside the
existing PLY and SPZ writers.

Along the way, remove the restriction that SPZ export requires a live training
session, so every format works from a saved checkpoint after an app restart.

Why these two: SOG is the compact delivery format the splat viewer ecosystem
has converged on, and glTF is the interchange standard that Google, NVIDIA,
Apple and Bentley are backing. No free Linux 3DGS tool writes either today.

## Non-goals

- SOG *import*. Only writing is in scope.
- Streamed SOG (`lod-meta.json`, LOD chunk trees). Only the single bundled
  `.sog` container.
- Unbundled SOG (loose `meta.json` + `.webp` directory). Bundled only.
- Quantized glTF accessors. Float attributes only for the first version.
- `KHR_gaussian_splatting_compression` or any companion compression extension.
- Pose-free / feed-forward SfM initialization (VGGT and friends). That is a
  separate subsystem and gets its own spec.

## Reference specifications

- SOG version 2:
  <https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/>
- `KHR_gaussian_splatting`, **Release Candidate** (not yet ratified as of
  2026-07-19; the registry README still carries "TODO: Add known
  implementations before final ratification"):
  <https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md>

Both encoders pin the consulted spec revision in a module header comment so a
later ratification diff is cheap to review.

## Architecture

Splat writers move under one module:

```text
crates/og-io/src/export/
    mod.rs      SplatBuffers, shared quantization helpers
    spz.rs      moved unchanged from og-io/src/spz.rs
    sog.rs      new
    gltf.rs     new
```

`SplatBuffers` (means, scales, rotations, alphas, colors, sh, sh_degree) is
already the CPU-side representation the SPZ writer consumes; SOG and glTF
consume the same struct. Each format module owns its own `thiserror` error
enum, matching how `SpzError` works today.

`og-io/src/lib.rs` re-exports `export::spz` at the old `og_io::spz` path so
existing call sites and `crates/og-io/tests/` keep compiling.

New workspace dependency: `zip` (pure Rust). No new C dependencies — lossless
WebP comes from the `image` crate already in the workspace with its `webp`
feature, and GLB is hand-written with the existing `serde_json`.

## Splat source resolution

Today `run_export` in `apps/opengaussian/src/stages/export.rs` branches per
format, and SPZ is only offered when a live `TrainSession` exists, because
PLY-from-checkpoint is implemented as a file copy while SPZ needs decoded
buffers.

This design replaces that with a single source-resolution step, in priority
order:

1. Edited splats from the cleanup tools, if any.
2. The live training session's `SplatView`, if a session exists.
3. The newest checkpoint PLY on disk.

Case 3 needs a new function in og-train:

```rust
pub async fn read_splats_from_checkpoint(
    path: &Path,
    device: burn_wgpu::WgpuDevice,
) -> anyhow::Result<RawSplats>
```

implemented as `brush_serde::load_splat_from_ply` → `SplatData::into_splats`
→ the existing `read_splats`. `SplatData` does expose CPU-side vectors, so a
device-free conversion looks tempting, but its `sh_coeffs` and quaternion
component ordering are brush-internal and would have to be re-derived by
hand. Routing through `into_splats` and the existing readback guarantees the
checkpoint path produces byte-identical `RawSplats` to the live path, which
is the property that actually matters here.

The device comes from `viewport().burn_device()`, captured on the GTK thread
before the export task spawns — the same pattern `Window::debug_open_ply`
already uses. If the viewer has not finished starting, export reports
"Viewer is still starting up" rather than failing obscurely.

PLY export keeps its fast path: when the source is a checkpoint and no edits
are pending, it still copies the file rather than decoding and re-encoding.

## Export stage UI

The format combo row becomes a flat, unconditional four-entry list:

```text
PLY  ·  SPZ  ·  SOG  ·  glTF (provisional)
```

Deleted along with the conditional behaviour: the `spz_offered` `Cell`, the
`FORMATS_LIVE` / `FORMATS_CHECKPOINT` arrays, the model-swapping block in
`refresh_state`, and the "SPZ export needs an in-session training run"
tooltip.

The glTF entry is labelled provisional and its tooltip states that
`KHR_gaussian_splatting` is a release candidate and may change before
ratification.

`Format::extension` gains `sog` and `glb`. The file-dialog filter names gain
"SOG splats" and "glTF binary".

## SOG encoder

Targets SOG version 2. Images are **lossless** WebP — the spec requires it,
and lossy encoding would corrupt quantized values. This is also the only mode
the pure-Rust `image-webp` backend supports, so the constraint costs nothing.

### Ordering and texture layout

Splats are sorted by 21-bit-per-axis Morton code computed over positions
normalized into the scene bounding box. This is what makes the format
"GPU-ready" — a reader can upload without reordering.

Textures are `width = ceil(sqrt(count) / 4) * 4`,
`height = ceil(count / width / 4) * 4` — near-square with both dimensions
rounded up to a multiple of 4. Pixels past `count` replicate the last splat.

The exact width rule is the one detail not pinned down by the prose spec. It
was verified against `@playcanvas/splat-transform` v3.1.4 (`write-sog.ts`,
whose rule is exactly the above) by converting degree-0 PLY checkpoints of
5/64/100/1000/5000 splats and reading the WebP dimensions of its output:
4x4, 8x8, 12x12, 32x32, 72x72. The original `ceil(sqrt(count))` rule guessed
here differed at three of those counts and was corrected to match.

### Attribute encoding

**Positions** (`means_l.webp`, `means_u.webp`, RGB): apply the signed log
transform `sign(x) * ln(1 + |x|)` per axis, record per-axis `mins`/`maxs` of
the log-domain values in `meta.json`, quantize the normalized value to 16
bits, write the upper byte to `means_u` and the lower byte to `means_l`.
Readers dequantize by lerping between mins and maxs and applying
`sign(n) * (exp(|n|) - 1)`.

**Scales** (`scales.webp`, RGB): build a 256-entry codebook over the
log-domain scale values; each channel stores that axis's codebook index.
Readers recover linear units with `exp(codebook[index])`.

**Rotations** (`quats.webp`, RGBA): smallest-three. Drop the
largest-magnitude component, store the remaining three as bytes in RGB, and
put the dropped component's index in alpha as one of 252–255.

**DC colour and opacity** (`sh0.webp`, RGBA): RGB store indices into a
256-entry `sh0` codebook; readers decode with `0.5 + codebook[i] * SH_C0`
where `SH_C0 = 0.28209479177387814`. Alpha holds opacity directly as
`sigmoid(logit) * 255`, matching what the SPZ writer already does.

**Higher-order SH** (`shN_centroids.webp`, `shN_labels.webp`): k-means over
per-splat SH coefficient vectors, up to 65536 centroids. Labels are 16-bit,
split as `label = r + (g << 8)`. Centroids are written 64 entries per row,
so row width is `64 * coefficients_per_entry` (960 px at 3 bands), with
values quantized through their own 256-entry codebook. Omitted entirely when
`sh_degree == 0`.

`antialias` is written `false`: `apps/opengaussian/src/window.rs` constructs
splats with `SplatRenderMode::Default`, not `Mip`. If the training render
mode ever becomes configurable, this flag follows it.

### Container

A bundled `.sog` is a ZIP holding `meta.json` and the WebP files at the
archive root. Entries are **stored, not deflated** — WebP is already
compressed and deflating it wastes time for no size win.

### Performance

The k-means pass is the one real cost, and a plain Lloyd loop does not
survive contact with real scenes. Assignment is `n × k × stride` per
iteration; at a million splats, 65536 clusters and stride 45 that is
2.9×10¹² multiply-adds per iteration. A single-threaded attempt at 16384
clusters ran past ten minutes without completing one run. The reference
implementation (`@playcanvas/splat-transform`) sidesteps this with WGSL
compute kernels (`lib/gpu/gpu-kmeans`).

We stay on the CPU using an inverted-file index plus `rayon`:

- The centroids are themselves grouped under `SH_COARSE_GROUPS` (256)
  representatives. A point computes 256 coarse distances, then scans only
  the `SH_COARSE_PROBES` (4) nearest groups — roughly 1300 distance
  computations instead of 65536.
- Assignment runs across cores with `rayon`.
- The update step counting-sorts point ids by label and averages clusters in
  parallel. Per-thread sum buffers would need `k × stride` floats each —
  hundreds of megabytes at these cluster counts.
- Cluster count adapts as `min(65536, count)`; iterations are capped rather
  than run to convergence.

This makes assignment **approximate**: a point can miss its true nearest
centroid when that centroid falls in an unprobed group. Acceptable here —
Lloyd's is already a heuristic, initial centroids are a strided sample
rather than k-means++, and the output is a lossy palette. Two tests bound
the consequences: `sh_palette_approximates_input` caps reconstruction error,
and `ivf_assignment_matches_brute_force` requires the approximate assignment
to agree with exhaustive search on the large majority of points at a cluster
count where brute force is still cheap.

`rayon` becomes a workspace dependency for this.

## glTF encoder

Writes a single `.glb`: 12-byte header, JSON chunk, BIN chunk, each padded to
4-byte alignment.

One mesh with one primitive, `mode: 0` (POINTS), as the spec mandates.
Attributes, all float accessors:

| Data | Attribute | Type |
| --- | --- | --- |
| Position | `POSITION` | VEC3 |
| Rotation | `KHR_gaussian_splatting:ROTATION` | VEC4 |
| Scale | `KHR_gaussian_splatting:SCALE` | VEC3 |
| Opacity | `KHR_gaussian_splatting:OPACITY` | SCALAR |
| SH degree 0 | `KHR_gaussian_splatting:SH_DEGREE_0_COEF_0` | VEC3 |
| SH degree 1 | `KHR_gaussian_splatting:SH_DEGREE_1_COEF_[0-2]` | VEC3 |
| SH degree 2 | `KHR_gaussian_splatting:SH_DEGREE_2_COEF_[0-4]` | VEC3 |
| SH degree 3 | `KHR_gaussian_splatting:SH_DEGREE_3_COEF_[0-6]` | VEC3 |

Degrees are all-or-nothing and cumulative: a degree may only be written if
every lower degree is present, and a partially-populated degree is invalid.
The exporter writes degrees `0..=sh_degree` and no more.

Values are decoded out of training parameterization before writing: scales
are exponentiated to linear (the spec forbids negative scale) and opacity is
sigmoid-decoded. Rotations are unit quaternions in glTF order.

The primitive carries the extension object with `kernel: "ellipse"` and
`colorSpace: "srgb_rec709_display"` (see the verification note below). Both
`extensionsUsed` and `extensionsRequired` list
`KHR_gaussian_splatting`, since a viewer without the extension cannot render
the asset meaningfully.

Two details are resolved by testing against a real viewer during
implementation, not by reading the spec alone:

1. The mapping from brush's SH buffer layout to the spec's `m = -l .. +l`
   per-degree coefficient ordering.
2. Whether `colorSpace` should be `lin_rec709_display` or
   `srgb_rec709_display` for DC coefficients as brush stores them.

Both are recorded here once confirmed.

## Error handling

Each encoder returns its own error enum (`SogError`, `GltfError`) following
`SpzError`: inconsistent buffer lengths, unsupported SH degree, too many
splats for the format's index width, and wrapped IO. Encoding runs inside
`spawn_blocking` as SPZ does now, and the Export stage surfaces failures
through the existing toast path. A failed export leaves no partial file:
encoders write to a temporary path in the destination directory and rename on
success.

## Testing

- **Round-trip, per format.** Encode a synthetic `SplatBuffers`, decode with
  a test-only reader, assert per-attribute error bounds. This is the test
  that actually catches quantization sign and channel-order mistakes, which
  is how these encoders fail in practice.
- **`meta.json` shape.** Assert the emitted JSON against the fields and types
  in the spec example, including that `shN` is absent at degree 0.
- **GLB structure.** Assert chunk alignment, chunk lengths, accessor and
  bufferView counts, that `extensionsRequired` is present, and that no
  partial SH degree is emitted.
- **Checkpoint source.** A project with a checkpoint on disk and no live
  session can reach all four formats — the regression test for the gate this
  design removes.
- **Empty and degenerate input.** A single splat encodes cleanly. Zero splats
  returns an error rather than panicking or writing an unloadable file —
  SOG's textures would be zero-sized and glTF forbids empty accessors.

Tests live in `crates/og-io/tests/`, matching the existing `video_extract.rs`
convention.

## Documentation

`README.md` export bullet gains SOG and glTF. The glTF mention notes the
extension's release-candidate status so the claim does not outrun the
standard.
