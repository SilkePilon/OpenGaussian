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
            let t = if span > 0.0 {
                (m[c] - lo[c]) / span
            } else {
                0.0
            };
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
            let t = if span > 0.0 {
                (m[c] - mins[c]) / span
            } else {
                0.0
            };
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
        // Slices, not arrays: serde only implements Serialize for [T; N <= 32].
        "scales": { "codebook": &scale_codebook[..], "files": ["scales.webp"] },
        "quats": { "files": ["quats.webp"] },
        "sh0": { "codebook": &sh0_codebook[..], "files": ["sh0.webp"] },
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
