//! SPZ v2 export writer (Niantic Gaussian-splat format).
//!
//! Packing follows the reference implementation at
//! <https://github.com/nianticlabs/spz> (`src/cc/load-spz.cc`,
//! `packGaussians` / `serializePackedGaussians`, legacy gzip path):
//!
//! - 16-byte little-endian header: magic `0x5053474e` ("NGSP"), version 2,
//!   `numPoints` u32, `shDegree` u8, `fractionalBits` u8 (12), flags u8 (0),
//!   reserved u8 (0).
//! - Attribute streams in order: positions, alphas, colors, scales,
//!   rotations, spherical harmonics.
//! - The whole stream (header + payload) is gzip-compressed.

use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;

/// SPZ file magic, "NGSP" as a little-endian u32.
const MAGIC: u32 = 0x5053_474e;
/// SPZ format version this writer emits.
const VERSION: u32 = 2;
/// Fractional bits for 24-bit fixed-point positions (~0.25 mm resolution).
const FRACTIONAL_BITS: u8 = 12;
/// Scale factor for SH DC (color) components, per the reference
/// implementation's `colorScale`.
const COLOR_SCALE: f32 = 0.15;
/// Quantization bits for SH degree-1 coefficients (reference default).
const SH1_BITS: u8 = 5;
/// Quantization bits for SH degree-2+ coefficients (reference default).
const SH_REST_BITS: u8 = 4;

/// CPU-side splat data to export.
///
/// Field semantics (what later pipeline tasks must feed in):
///
/// - `means`: world-space positions, meters. Encoded as 24-bit signed
///   fixed-point with 12 fractional bits, so the usable range is
///   roughly ±2048 with ~1/4096 resolution.
/// - `scales`: **log**-space scales (natural log of the per-axis standard
///   deviation), matching brush's `log_scales` and the 3DGS convention. The
///   writer packs `(log_scale + 10) * 16` directly; do NOT pass linear
///   scales.
/// - `rotations`: quaternions in `[x, y, z, w]` order. They need not be
///   pre-normalized; the writer normalizes before packing.
/// - `alphas`: **raw pre-sigmoid** opacities. The writer applies
///   `sigmoid(alpha)` when packing, per the reference.
/// - `colors`: SH DC coefficients (`f_dc`), one RGB triple per splat, NOT
///   `[0, 1]` colors. Packed as `f_dc * 0.15 * 255 + 127.5`.
/// - `sh`: higher-order SH coefficients for degrees 1..=`sh_degree`, laid
///   out per splat as coefficient-major RGB-interleaved:
///   `[c0_r, c0_g, c0_b, c1_r, c1_g, c1_b, ...]` with
///   `dim_for_degree(sh_degree)` coefficients per channel. Empty when
///   `sh_degree == 0`.
/// - `sh_degree`: spherical-harmonics degree, 0..=3 for SPZ v2.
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

/// Errors from SPZ export.
#[derive(Debug, thiserror::Error)]
pub enum SpzError {
    /// The per-splat buffers disagree on the number of splats, or `sh` does
    /// not hold exactly `numPoints * dim_for_degree(sh_degree) * 3` values.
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
    /// SPZ v2 supports SH degrees 0 through 3.
    #[error("unsupported SH degree {0} (SPZ v2 supports 0..=3)")]
    UnsupportedShDegree(u8),
    /// More splats than the u32 `numPoints` header field can represent.
    #[error("too many splats for SPZ ({0} > u32::MAX)")]
    TooManySplats(usize),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Number of SH coefficients per color channel for a given degree,
/// excluding the DC term (which lives in `colors`).
fn dim_for_degree(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        3 => 15,
        _ => 0,
    }
}

/// Reference `toUint8`: round half away from zero, clamp to `[0, 255]`.
fn to_u8(x: f32) -> u8 {
    x.round().clamp(0.0, 255.0) as u8
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reference `quantizeSH`: quantize to 8 bits, then round to the nearest
/// bucket center (0 always maps to a bucket center).
fn quantize_sh(x: f32, bucket_size: i32) -> u8 {
    let q = ((x * 128.0).round() + 128.0) as i32;
    let q = (q + bucket_size / 2) / bucket_size * bucket_size;
    q.clamp(0, 255) as u8
}

fn validate(splats: &SplatBuffers) -> Result<u32, SpzError> {
    if splats.sh_degree > 3 {
        return Err(SpzError::UnsupportedShDegree(splats.sh_degree));
    }
    let n = splats.means.len();
    let expected_sh = n * dim_for_degree(splats.sh_degree) * 3;
    if splats.scales.len() != n
        || splats.rotations.len() != n
        || splats.alphas.len() != n
        || splats.colors.len() != n
        || splats.sh.len() != expected_sh
    {
        return Err(SpzError::InconsistentLengths {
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
    u32::try_from(n).map_err(|_| SpzError::TooManySplats(n))
}

/// Write `splats` to `w` as a gzip-compressed SPZ v2 stream.
///
/// Zero splats produce a valid empty file (header only). See
/// [`SplatBuffers`] for the expected space of each field.
pub fn write_spz(w: impl Write, splats: &SplatBuffers) -> Result<(), SpzError> {
    let num_points = validate(splats)?;
    let n = splats.means.len();
    let sh_dim = dim_for_degree(splats.sh_degree);

    let mut enc = GzEncoder::new(w, Compression::default());

    // Header: 16 bytes, little-endian.
    enc.write_all(&MAGIC.to_le_bytes())?;
    enc.write_all(&VERSION.to_le_bytes())?;
    enc.write_all(&num_points.to_le_bytes())?;
    enc.write_all(&[splats.sh_degree, FRACTIONAL_BITS, 0, 0])?;

    // Positions: 24-bit signed fixed point, 12 fractional bits, 3 bytes per
    // component, little-endian.
    let mut positions = Vec::with_capacity(n * 9);
    let fixed_scale = (1i32 << FRACTIONAL_BITS) as f32;
    for mean in &splats.means {
        for &v in mean {
            let fixed32 = (v * fixed_scale).round() as i32;
            positions.extend_from_slice(&fixed32.to_le_bytes()[..3]);
        }
    }
    enc.write_all(&positions)?;

    // Alphas: sigmoid-activated, one byte per splat.
    let alphas: Vec<u8> = splats
        .alphas
        .iter()
        .map(|&a| to_u8(sigmoid(a) * 255.0))
        .collect();
    enc.write_all(&alphas)?;

    // Colors: SH DC coefficients scaled to "wide RGB".
    let mut colors = Vec::with_capacity(n * 3);
    for color in &splats.colors {
        for &c in color {
            colors.push(to_u8(c * (COLOR_SCALE * 255.0) + 0.5 * 255.0));
        }
    }
    enc.write_all(&colors)?;

    // Scales: log-space, encoded as (s + 10) * 16.
    let mut scales = Vec::with_capacity(n * 3);
    for scale in &splats.scales {
        for &s in scale {
            scales.push(to_u8((s + 10.0) * 16.0));
        }
    }
    enc.write_all(&scales)?;

    // Rotations (v2 "first-three" packing): normalize, force w >= 0 by
    // negating, then store xyz mapped from [-1, 1] to [0, 255].
    let mut rotations = Vec::with_capacity(n * 3);
    for q in &splats.rotations {
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
        let scale = if q[3] * inv < 0.0 { -127.5 } else { 127.5 };
        for &c in &q[..3] {
            rotations.push(to_u8(c * inv * scale + 127.5));
        }
    }
    enc.write_all(&rotations)?;

    // Spherical harmonics: per-splat coefficient-major RGB-interleaved
    // layout, quantized coarsely (degree 1 at 5 bits, higher bands at 4
    // bits) to help gzip; layout is unchanged.
    if splats.sh_degree > 0 {
        let bucket_sh1 = 1i32 << (8 - SH1_BITS);
        let bucket_rest = 1i32 << (8 - SH_REST_BITS);
        let sh: Vec<u8> = splats
            .sh
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let coeff = (i % (sh_dim * 3)) / 3;
                let bucket = if coeff < 3 { bucket_sh1 } else { bucket_rest };
                quantize_sh(v, bucket)
            })
            .collect();
        enc.write_all(&sh)?;
    }

    enc.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use flate2::read::GzDecoder;

    use super::*;

    const HEADER_LEN: usize = 16;
    /// Bytes per splat at SH degree 0: 9 (position) + 1 (alpha) + 3 (color)
    /// + 3 (scale) + 3 (rotation).
    const BYTES_PER_SPLAT_D0: usize = 19;

    fn two_splats() -> SplatBuffers {
        SplatBuffers {
            means: vec![[1.0, -0.5, 0.25], [-2.0, 0.0, 3.5]],
            scales: vec![[-10.0, 0.0, -4.6], [-2.3, -1.0, 5.9375]],
            rotations: vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, -1.0]],
            alphas: vec![0.0, 2.0],
            colors: vec![[0.0, 1.0, -1.0], [0.5, -0.5, 2.0]],
            sh: vec![],
            sh_degree: 0,
        }
    }

    fn write_to_vec(splats: &SplatBuffers) -> Vec<u8> {
        let mut out = Vec::new();
        write_spz(&mut out, splats).expect("write_spz failed");
        out
    }

    fn gunzip(data: &[u8]) -> Vec<u8> {
        let mut raw = Vec::new();
        GzDecoder::new(data)
            .read_to_end(&mut raw)
            .expect("gunzip failed");
        raw
    }

    /// Minimal SPZ reader for round-trip checks: parses the header and
    /// unpacks 24-bit fixed-point positions.
    fn read_header_and_positions(raw: &[u8]) -> (u32, u32, u32, u8, u8, Vec<[f32; 3]>) {
        let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let num_points = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let sh_degree = raw[12];
        let fractional_bits = raw[13];
        let scale = 1.0 / (1u32 << fractional_bits) as f32;
        let mut positions = Vec::new();
        for p in 0..num_points as usize {
            let mut pos = [0.0f32; 3];
            for (j, v) in pos.iter_mut().enumerate() {
                let base = HEADER_LEN + (p * 3 + j) * 3;
                let mut fixed32 =
                    raw[base] as i32 | (raw[base + 1] as i32) << 8 | (raw[base + 2] as i32) << 16;
                // Sign-extend from 24 bits.
                if fixed32 & 0x80_0000 != 0 {
                    fixed32 -= 0x100_0000;
                }
                *v = fixed32 as f32 * scale;
            }
            positions.push(pos);
        }
        (
            magic,
            version,
            num_points,
            sh_degree,
            fractional_bits,
            positions,
        )
    }

    #[test]
    fn header_and_payload_size_degree0() {
        let raw = gunzip(&write_to_vec(&two_splats()));
        assert_eq!(&raw[0..4], b"NGSP");
        let (magic, version, num_points, sh_degree, fractional_bits, _) =
            read_header_and_positions(&raw);
        assert_eq!(magic, 0x5053_474e);
        assert_eq!(version, 2);
        assert_eq!(num_points, 2);
        assert_eq!(sh_degree, 0);
        assert_eq!(fractional_bits, 12);
        assert_eq!(raw[14], 0, "flags");
        assert_eq!(raw[15], 0, "reserved");
        assert_eq!(raw.len(), HEADER_LEN + 2 * BYTES_PER_SPLAT_D0);
    }

    #[test]
    fn positions_round_trip_within_fixed_point_tolerance() {
        let splats = two_splats();
        let raw = gunzip(&write_to_vec(&splats));
        let (_, _, num_points, _, _, positions) = read_header_and_positions(&raw);
        assert_eq!(num_points as usize, splats.means.len());
        let tolerance = 1.0 / 4096.0;
        for (got, want) in positions.iter().zip(&splats.means) {
            for j in 0..3 {
                assert!(
                    (got[j] - want[j]).abs() <= tolerance,
                    "position mismatch: got {got:?}, want {want:?}"
                );
            }
        }
    }

    #[test]
    fn packed_bytes_match_reference_formulas() {
        let raw = gunzip(&write_to_vec(&two_splats()));
        let body = &raw[HEADER_LEN..];

        // Positions: round(v * 4096) as 24-bit LE.
        // Splat 0: [4096, -2048, 1024]; splat 1: [-8192, 0, 14336].
        assert_eq!(
            &body[0..18],
            &[
                0x00, 0x10, 0x00, // 4096
                0x00, 0xf8, 0xff, // -2048
                0x00, 0x04, 0x00, // 1024
                0x00, 0xe0, 0xff, // -8192
                0x00, 0x00, 0x00, // 0
                0x00, 0x38, 0x00, // 14336
            ]
        );

        // Alphas: to_u8(sigmoid(a) * 255). sigmoid(0)=0.5 -> 128;
        // sigmoid(2)*255 = 224.66 -> 225.
        assert_eq!(&body[18..20], &[128, 225]);

        // Colors: to_u8(c * 38.25 + 127.5).
        // [0, 1, -1] -> [128, 166, 89]; [0.5, -0.5, 2.0] -> [147, 108, 204].
        assert_eq!(&body[20..26], &[128, 166, 89, 147, 108, 204]);

        // Scales: to_u8((s + 10) * 16).
        // [-10, 0, -4.6] -> [0, 160, 86]; [-2.3, -1, 5.9375] -> [123, 144, 255].
        assert_eq!(&body[26..32], &[0, 160, 86, 123, 144, 255]);

        // Rotations: normalized, w forced positive, xyz * 127.5 + 127.5.
        // Identity -> [128, 128, 128].
        // [1,0,0,-1]/sqrt(2), w<0 -> negate: x = -0.7071*127.5+127.5 = 37.34 -> 37.
        assert_eq!(&body[32..38], &[128, 128, 128, 37, 128, 128]);
    }

    #[test]
    fn sh_degree1_payload_and_quantization() {
        // One splat, degree 1: 3 coefficients * 3 channels = 9 SH values.
        let splats = SplatBuffers {
            means: vec![[0.0, 0.0, 0.0]],
            scales: vec![[0.0, 0.0, 0.0]],
            rotations: vec![[0.0, 0.0, 0.0, 1.0]],
            alphas: vec![0.0],
            colors: vec![[0.0, 0.0, 0.0]],
            sh: vec![0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 0.1, -0.1],
            sh_degree: 1,
        };
        let raw = gunzip(&write_to_vec(&splats));
        let (_, _, num_points, sh_degree, _, _) = read_header_and_positions(&raw);
        assert_eq!(num_points, 1);
        assert_eq!(sh_degree, 1);
        assert_eq!(raw.len(), HEADER_LEN + BYTES_PER_SPLAT_D0 + 9);

        // quantize_sh(x, 8): q = round(x*128)+128, snapped to buckets of 8.
        // 0.0 -> 128; 0.25 -> 160; -0.25 -> 96; 0.5 -> 192; -0.5 -> 64;
        // 1.0 -> 255 (256 clamped); -1.0 -> 0; 0.1 -> 144 (141 snaps);
        // -0.1 -> 112 (115 snaps).
        let sh_bytes = &raw[HEADER_LEN + BYTES_PER_SPLAT_D0..];
        assert_eq!(sh_bytes, &[128, 160, 96, 192, 64, 255, 0, 144, 112]);
    }

    #[test]
    fn sh_degree2_uses_coarser_buckets_for_higher_bands() {
        // One splat, degree 2: 8 coefficients per channel = 24 SH values.
        // Coefficients 0..3 use bucket 8 (5 bits), 3..8 use bucket 16 (4 bits).
        let mut sh = vec![0.0f32; 24];
        sh[0] = 0.1; // coeff 0, channel R: q=141, bucket 8 -> 144
        sh[9] = 0.1; // coeff 3, channel R: q=141, bucket 16 -> 144
        let splats = SplatBuffers {
            means: vec![[0.0, 0.0, 0.0]],
            scales: vec![[0.0, 0.0, 0.0]],
            rotations: vec![[0.0, 0.0, 0.0, 1.0]],
            alphas: vec![0.0],
            colors: vec![[0.0, 0.0, 0.0]],
            sh,
            sh_degree: 2,
        };
        let raw = gunzip(&write_to_vec(&splats));
        assert_eq!(raw.len(), HEADER_LEN + BYTES_PER_SPLAT_D0 + 24);
        let sh_bytes = &raw[HEADER_LEN + BYTES_PER_SPLAT_D0..];
        // 0.1: q = 141. Bucket 8: (141+4)/8*8 = 144. Bucket 16: (141+8)/16*16 = 144.
        // Use a value that distinguishes buckets: not needed for layout, but
        // verify zero maps to 128 in both bucket sizes and our two values.
        assert_eq!(sh_bytes[0], 144);
        assert_eq!(sh_bytes[9], 144);
        assert!(
            sh_bytes
                .iter()
                .enumerate()
                .all(|(i, &b)| i == 0 || i == 9 || b == 128)
        );
    }

    #[test]
    fn sh_bucket_boundary_differs_between_bands() {
        // 0.15: q = round(19.2)+128 = 147. Bucket 8 -> (147+4)/8*8 = 144.
        // Bucket 16 -> (147+8)/16*16 = 144. Try 0.2: q = round(25.6)+128 = 154.
        // Bucket 8 -> 158/8*8 = 152. Bucket 16 -> 162/16*16 = 160.
        let mut sh = vec![0.0f32; 24];
        sh[0] = 0.2; // coeff 0 -> bucket 8 -> 152
        sh[9] = 0.2; // coeff 3 -> bucket 16 -> 160
        let splats = SplatBuffers {
            means: vec![[0.0, 0.0, 0.0]],
            scales: vec![[0.0, 0.0, 0.0]],
            rotations: vec![[0.0, 0.0, 0.0, 1.0]],
            alphas: vec![0.0],
            colors: vec![[0.0, 0.0, 0.0]],
            sh,
            sh_degree: 2,
        };
        let raw = gunzip(&write_to_vec(&splats));
        let sh_bytes = &raw[HEADER_LEN + BYTES_PER_SPLAT_D0..];
        assert_eq!(sh_bytes[0], 152, "degree-1 band uses 5-bit buckets");
        assert_eq!(sh_bytes[9], 160, "higher bands use 4-bit buckets");
    }

    #[test]
    fn zero_splats_writes_valid_empty_file() {
        let raw = gunzip(&write_to_vec(&SplatBuffers::default()));
        assert_eq!(raw.len(), HEADER_LEN);
        let (magic, version, num_points, sh_degree, fractional_bits, positions) =
            read_header_and_positions(&raw);
        assert_eq!(magic, MAGIC);
        assert_eq!(version, 2);
        assert_eq!(num_points, 0);
        assert_eq!(sh_degree, 0);
        assert_eq!(fractional_bits, 12);
        assert!(positions.is_empty());
    }

    #[test]
    fn inconsistent_lengths_rejected() {
        let mut splats = two_splats();
        splats.alphas.pop();
        let err = write_spz(&mut Vec::new(), &splats).unwrap_err();
        assert!(matches!(err, SpzError::InconsistentLengths { .. }));

        // sh length must match degree.
        let mut splats = two_splats();
        splats.sh_degree = 1; // needs 2 * 3 * 3 = 18 values, has 0
        let err = write_spz(&mut Vec::new(), &splats).unwrap_err();
        assert!(matches!(err, SpzError::InconsistentLengths { .. }));
    }

    #[test]
    fn unsupported_sh_degree_rejected() {
        let mut splats = two_splats();
        splats.sh_degree = 4;
        let err = write_spz(&mut Vec::new(), &splats).unwrap_err();
        assert!(matches!(err, SpzError::UnsupportedShDegree(4)));
    }
}
