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

/// Inverse of [`log_signed`]. Test-only: the writer never decodes, and the
/// integration tests inline their own decoder so a shared bug can't cancel.
#[cfg(test)]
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
    for (i, &c) in wxyz.iter().enumerate() {
        if i == largest {
            continue;
        }
        let v = c * sign;
        out[j] = to_u8((v * std::f32::consts::SQRT_2 + 1.0) * 0.5 * 255.0);
        j += 1;
    }
    out[3] = 252 + largest as u8;
    out
}

/// Inverse of [`encode_quat`]. Returns `[x, y, z, w]`. Test-only, as with
/// [`unlog_signed`].
#[cfg(test)]
pub(crate) fn decode_quat(px: [u8; 4]) -> [f32; 4] {
    let largest = (px[3].saturating_sub(252)) as usize;
    let mut wxyz = [0.0f32; 4];
    let mut sum_sq = 0.0f32;
    let mut j = 0;
    for (i, slot) in wxyz.iter_mut().enumerate() {
        if i == largest {
            continue;
        }
        let v = (px[j] as f32 / 255.0 * 2.0 - 1.0) / std::f32::consts::SQRT_2;
        *slot = v;
        sum_sq += v * v;
        j += 1;
    }
    wxyz[largest] = (1.0 - sum_sq).max(0.0).sqrt();
    [wxyz[1], wxyz[2], wxyz[3], wxyz[0]]
}

/// Texture dimensions covering `count` splats.
///
/// Matches the reference writer (`@playcanvas/splat-transform` v3.1.4,
/// `write-sog.ts`): `width = ceil(sqrt(count) / 4) * 4`,
/// `height = ceil(count / width / 4) * 4` — near-square, with both
/// dimensions rounded up to a multiple of 4.
pub(crate) fn texture_dims(count: usize) -> (u32, u32) {
    let width = ((count as f64).sqrt() / 4.0).ceil().max(1.0) as u32 * 4;
    let height = (count as u32).div_ceil(width * 4).max(1) * 4;
    (width, height)
}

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

    #[test]
    fn texture_dims_match_reference_writer() {
        // Dimensions observed from @playcanvas/splat-transform v3.1.4 output
        // for the same splat counts (see task-3 verification).
        for (count, dims) in [
            (5usize, (4, 4)),
            (64, (8, 8)),
            (100, (12, 12)),
            (1000, (32, 32)),
            (5000, (72, 72)),
        ] {
            assert_eq!(texture_dims(count), dims, "count {count}");
        }
    }
}
