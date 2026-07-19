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
//!
//! # Coordinate convention
//!
//! [`SplatBuffers`] carries data in PLY space, the convention shared by our
//! PLY, SPZ and SOG writers. GLB targets a different world convention:
//! splat-transform (the `KHR_gaussian_splatting` reference tooling) defines
//! `Transform.PLY` as a 180° rotation about Z "used by PLY, splat, KSplat,
//! SPZ, and SOG", and its GLB writer bakes that data into
//! `Transform.IDENTITY` space instead. Rather than baking the rotation into
//! every attribute (which would also demand sign flips on the odd-`m`
//! spherical-harmonic coefficients), we leave the mesh-local data in PLY
//! space and put the rotation on the glTF node: the scene graph applies it,
//! and the world-space result matches the ecosystem convention. This is
//! deliberate — do not "simplify" the node back to `{ "mesh": 0 }`.

use std::io::Write;

use super::{SplatBuffers, dim_for_degree, sigmoid};

const EXTENSION: &str = "KHR_gaussian_splatting";
/// 180° about Z in glTF's `[x, y, z, w]` quaternion order:
/// `(0, 0, sin 90°, cos 90°) = (0, 0, 1, 0)`. See the module docs.
const PLY_TO_GLTF_ROTATION: [f32; 4] = [0.0, 0.0, 1.0, 0.0];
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
    let position_index = bin.push(&positions, 3, "VEC3");
    // glTF 2.0 core requires min/max on POSITION accessors.
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for mean in &splats.means {
        for c in 0..3 {
            min[c] = min[c].min(mean[c]);
            max[c] = max[c].max(mean[c]);
        }
    }
    bin.accessors[position_index]["min"] = serde_json::json!(min);
    bin.accessors[position_index]["max"] = serde_json::json!(max);
    attributes.insert("POSITION".to_owned(), position_index.into());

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
        // Mesh-local data is PLY space; the node rotates it into glTF's
        // world convention. See the module docs before touching this.
        "nodes": [{ "mesh": 0, "rotation": PLY_TO_GLTF_ROTATION }],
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

    let mut json_bytes = serde_json::to_vec(&json).map_err(|e| GltfError::Encode(e.to_string()))?;
    // Chunks are 4-byte aligned: JSON pads with spaces, BIN pads with zeros.
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.data;
    while !bin_bytes.len().is_multiple_of(4) {
        bin_bytes.push(0);
    }

    // GLB lengths are u32; a degree-3 scene overflows 4 GiB at ~18 M splats,
    // well before the `TooManySplats` count check would trip.
    let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    let total = u32::try_from(total)
        .map_err(|_| GltfError::Encode(format!("GLB would exceed u32 length ({total} bytes)")))?;
    w.write_all(b"glTF")?;
    w.write_all(&2u32.to_le_bytes())?;
    w.write_all(&total.to_le_bytes())?;
    w.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    w.write_all(b"JSON")?;
    w.write_all(&json_bytes)?;
    w.write_all(&(bin_bytes.len() as u32).to_le_bytes())?;
    w.write_all(b"BIN\0")?;
    w.write_all(&bin_bytes)?;
    Ok(())
}
