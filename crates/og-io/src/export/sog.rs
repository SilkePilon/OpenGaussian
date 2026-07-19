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
use rayon::prelude::*;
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

/// Centroids per row in `shN_centroids.webp`, fixed by the spec.
const SH_CENTROIDS_PER_ROW: usize = 64;
const SH_MAX_CLUSTERS: usize = 65_536;
const SH_KMEANS_ITERATIONS: usize = 10;
/// Coarse groups in the inverted-file index over centroids.
const SH_COARSE_GROUPS: usize = 256;
/// Coarse groups each point searches. Higher is more accurate and slower.
const SH_COARSE_PROBES: usize = 4;

/// SH palette size for a scene of `count` splats.
///
/// This mirrors splat-transform's `write-sog.ts`, which sizes the palette as
///
/// ```text
/// Math.min(64, 2 ** Math.floor(Math.log2(numRows / 1024))) * 1024
/// ```
///
/// — the largest power of two not exceeding the splat count, capped at
/// [`SH_MAX_CLUSTERS`]. Note that it does *not* floor at 1024: below that the
/// exponent goes negative and the palette keeps halving, so a 500-splat scene
/// gets 256 centroids and a 3-splat scene gets 2.
///
/// The obvious-looking `SH_MAX_CLUSTERS.min(count)` is what this replaced, and
/// it is a trap: under 65536 splats it hands out one cluster per splat, the
/// k-means becomes a no-op, every centroid is a verbatim copy of its own splat
/// and `shN_centroids.webp` grows to roughly the raw SH payload — which is the
/// entire thing the format exists to avoid.
fn sh_palette_size(count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    // Highest power of two <= count. Exact, unlike a float log2.
    let pow2 = 1usize << (usize::BITS - 1 - count.leading_zeros());
    pow2.min(SH_MAX_CLUSTERS)
}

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
        // `best_groups` below is a fixed SH_COARSE_PROBES-long array, so the
        // clamp has to cover the array bound as well as the group count. The
        // lower bound keeps `probes - 1` from wrapping.
        let probes = probes.min(groups).clamp(1, SH_COARSE_PROBES);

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

        let clusters = sh_palette_size(count);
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
            // A slice, not an array: serde only serializes [T; N <= 32].
            "codebook": &sh_codebook[..],
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        }));
    }

    // --- archive ---------------------------------------------------------
    let mut meta = serde_json::json!({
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
    if let Some(shn) = sh_meta {
        meta["shN"] = shn;
    }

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

    for (name, data) in &sh_files {
        zip.start_file(*name, options)?;
        zip.write_all(data)?;
    }

    zip.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG. Tests must not depend on a real RNG's stream.
    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in [-1, 1).
        fn unit(&mut self) -> f32 {
            self.next_u32() as f32 / (1u32 << 31) as f32 * 2.0 - 1.0
        }
    }

    /// `count` vectors drawn from `modes` random clusters, which is roughly
    /// how real SH vectors sit: a handful of dominant appearances plus
    /// per-splat variation. Uniform noise would make nearest-neighbour
    /// meaningless at this dimensionality and the test would measure nothing.
    fn clustered(
        rng: &mut Rng,
        anchors: &[f32],
        modes: usize,
        stride: usize,
        count: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(count * stride);
        for _ in 0..count {
            let m = rng.next_u32() as usize % modes;
            for d in 0..stride {
                out.push(anchors[m * stride + d] + 0.25 * rng.unit());
            }
        }
        out
    }

    /// Bounds the cost of the inverted-file approximation.
    ///
    /// This is a unit test rather than an end-to-end one through `write_sog`
    /// because it needs a brute-force reference, and it wants a fixture whose
    /// geometry it controls: clusters drawn from known anchors, so "nearest
    /// centroid" is a meaningful question at 45 dimensions. An export-level
    /// test gets whatever `sh_palette_size` hands it and cannot dial the
    /// centroids-per-group ratio independently of the splat count.
    ///
    /// So drive `CoarseIndex` directly, with more points than groups can hold
    /// individually: 1024 centroids over SH_COARSE_GROUPS (256) groups is ~4
    /// centroids per group, of which SH_COARSE_PROBES (4) groups are probed.
    #[test]
    fn ivf_nearest_matches_brute_force() {
        // Degree-3 SH: 15 coefficients, 3 channels.
        let stride = 15 * 3;
        let modes = 64;
        let k = 1024;
        let queries = 512;

        let mut rng = Rng(0x5eed);
        let anchors: Vec<f32> = (0..modes * stride).map(|_| rng.unit()).collect();
        let centroids = clustered(&mut rng, &anchors, modes, stride, k);
        let probe_set = clustered(&mut rng, &anchors, modes, stride, queries);

        let index = CoarseIndex::build(&centroids, stride, SH_COARSE_GROUPS);
        assert_eq!(index.groups(), SH_COARSE_GROUPS, "index must be split");

        let exact: Vec<f32> = probe_set
            .chunks_exact(stride)
            .map(|q| {
                centroids
                    .chunks_exact(stride)
                    .map(|c| sq_distance(q, c))
                    .fold(f32::INFINITY, f32::min)
            })
            .collect();

        let agreements = |probes: usize| -> usize {
            probe_set
                .chunks_exact(stride)
                .zip(&exact)
                .filter(|(q, best)| {
                    let c = index.nearest(q, &centroids, stride, probes) as usize;
                    sq_distance(q, &centroids[c * stride..(c + 1) * stride]) <= **best + 1e-6
                })
                .count()
        };

        let shipped = agreements(SH_COARSE_PROBES);
        let single = agreements(1);

        // Measured on this fixture: 495/512 (96.7%) at the shipped 4 probes,
        // 306/512 (59.8%) at 1 probe. The threshold sits at 90% — clear of
        // what we measure, and far enough above the 1-probe number that a
        // regression narrowing the search trips it. Both numbers are exactly
        // reproducible: the fixture is a fixed-seed LCG and the index is
        // deterministic.
        assert!(
            shipped * 100 >= queries * 90,
            "IVF at {SH_COARSE_PROBES} probes agreed with brute force on only \
             {shipped}/{queries} queries"
        );
        // Guards against the ratio going blind: if probing less did not hurt,
        // the fixture has stopped exercising the approximation.
        assert!(
            single < shipped,
            "1 probe agreed on {single}/{queries} and {SH_COARSE_PROBES} probes on \
             {shipped}/{queries}; this fixture no longer exercises the index"
        );
    }

    /// Pins the palette policy to splat-transform's, evaluated by hand.
    #[test]
    fn sh_palette_size_matches_reference_formula() {
        // The measured real export: 43763 / 1024 = 42.7, floor(log2) = 5,
        // min(64, 32) * 1024 = 32768.
        assert_eq!(sh_palette_size(43_763), 32_768);
        // Exactly the cap, and above it.
        assert_eq!(sh_palette_size(65_536), SH_MAX_CLUSTERS);
        assert_eq!(sh_palette_size(1_000_000), SH_MAX_CLUSTERS);
        // Around the 1024 "floor" that isn't one: the exponent goes negative.
        assert_eq!(sh_palette_size(2_000), 1_024);
        assert_eq!(sh_palette_size(1_024), 1_024);
        assert_eq!(sh_palette_size(1_023), 512);
        assert_eq!(sh_palette_size(500), 256);
        // Small scenes: never more centroids than splats.
        assert_eq!(sh_palette_size(3), 2);
        assert_eq!(sh_palette_size(2), 2);
        assert_eq!(sh_palette_size(1), 1);
        assert_eq!(sh_palette_size(0), 0);

        // The defining property, over a wide sweep: a power of two, no
        // larger than the count, and doubling it would exceed the count
        // (unless the cap bit).
        for count in (1..5_000).chain([70_000, 131_072, 200_000]) {
            let k = sh_palette_size(count);
            assert!(k.is_power_of_two(), "{count} -> {k} is not a power of two");
            assert!(k <= count, "{count} -> {k} exceeds the splat count");
            assert!(
                k == SH_MAX_CLUSTERS || k * 2 > count,
                "{count} -> {k} is not the largest power of two that fits"
            );
        }
    }

    /// `nearest` writes into a fixed SH_COARSE_PROBES-long array, so an
    /// over-large `probes` must clamp rather than index out of bounds.
    #[test]
    fn ivf_nearest_clamps_probe_count() {
        let stride = 3;
        let centroids: Vec<f32> = (0..300).map(|i| i as f32).collect();
        let index = CoarseIndex::build(&centroids, stride, SH_COARSE_GROUPS);
        let q = [7.0, 8.0, 9.0];
        let want = index.nearest(&q, &centroids, stride, SH_COARSE_PROBES);
        assert_eq!(index.nearest(&q, &centroids, stride, 4096), want);
        assert_eq!(
            index.nearest(&q, &centroids, stride, 0),
            index.nearest(&q, &centroids, stride, 1)
        );
    }
}
