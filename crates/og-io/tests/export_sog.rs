//! SOG v2 writer tests.
//!
//! The round-trip tests decode the archive by hand rather than using a SOG
//! reader, because a bug shared between a writer and its own reader would
//! cancel out and pass.

use std::io::{Cursor, Read};

use og_io::export::SplatBuffers;
use og_io::export::sog::write_sog;

fn sample_splats(sh_degree: u8) -> SplatBuffers {
    sample_splats_n(sh_degree, 64)
}

fn sample_splats_n(sh_degree: u8, n: usize) -> SplatBuffers {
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

/// Decode the position texture back to world-space means, in texel order.
///
/// Texel order is the writer's Morton order, not the source order, so this is
/// also how a test recovers which source splat landed in which texel.
fn decode_means(archive: &[u8], count: usize) -> Vec<[f32; 3]> {
    let m = meta(archive);
    let lower = decode_webp(&read_entry(archive, "means_l.webp"));
    let upper = decode_webp(&read_entry(archive, "means_u.webp"));
    let bound = |key: &str| -> Vec<f32> {
        m["means"][key]
            .as_array()
            .expect("bound")
            .iter()
            .map(|v| v.as_f64().expect("float") as f32)
            .collect()
    };
    let (mins, maxs) = (bound("mins"), bound("maxs"));
    let unlog = |n: f32| n.signum() * (n.abs().exp() - 1.0);

    let w = lower.width() as usize;
    (0..count)
        .map(|i| {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            let lo = lower.get_pixel(x, y);
            let hi = upper.get_pixel(x, y);
            let mut p = [0.0f32; 3];
            for (c, out) in p.iter_mut().enumerate() {
                let q = ((hi[c] as u32) << 8 | lo[c] as u32) as f32 / 65535.0;
                *out = unlog(mins[c] + (maxs[c] - mins[c]) * q);
            }
            p
        })
        .collect()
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
    let decoded = decode_means(&archive, splats.means.len());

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
fn emits_sh_palette_for_higher_degrees() {
    for (degree, bands, coeffs) in [(1u8, 1, 3usize), (2, 2, 8), (3, 3, 15)] {
        let archive = write_to_vec(&sample_splats(degree));
        let m = meta(&archive);
        let shn = &m["shN"];
        assert_eq!(shn["bands"], bands, "degree {degree}");
        assert_eq!(shn["files"][0], "shN_centroids.webp");
        assert_eq!(shn["files"][1], "shN_labels.webp");
        assert_eq!(shn["codebook"].as_array().expect("cb").len(), 256);

        // The palette is the largest power of two at or below the splat
        // count, capped at 65536; 64 splats give exactly 64 centroids.
        let clusters = shn["count"].as_u64().expect("count") as u32;
        assert_eq!(clusters, 64, "palette size for degree {degree}");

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

/// End-to-end check that the labels the writer emits are (nearly always) the
/// nearest centroids to the splats they belong to.
///
/// This asserts a high-agreement *threshold*, not exact equality. The writer
/// sizes its palette as the largest power of two at or below the splat count,
/// so 700 splats get 512 centroids: real k-means, where a centroid is an
/// average of several splats rather than a copy of one, and the inverted-file
/// index genuinely approximates — a point need not share a coarse group with
/// its true nearest centroid. Demanding exact agreement here would be
/// demanding that an approximate index never approximate.
///
/// (A power-of-two fixture such as 512 splats would still agree exactly, since
/// the palette would then hold one centroid per splat. That is precisely the
/// degenerate regime this test must avoid: it would pass without exercising
/// any clustering.)
///
/// The threshold matches `ivf_nearest_matches_brute_force` in
/// `src/export/sog.rs`, which bounds the index's error directly. 512 clusters
/// over SH_COARSE_GROUPS (256) groups also keeps the coarse index fully split,
/// so this walks the multi-member-group path.
#[test]
fn emitted_labels_are_nearest_centroids() {
    let splats = sample_splats_n(3, 700);
    let archive = write_to_vec(&splats);
    let m = meta(&archive);
    let coeffs = 15usize;
    let stride = coeffs * 3;
    let total = splats.means.len();

    let codebook: Vec<f32> = m["shN"]["codebook"]
        .as_array()
        .expect("cb")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect();
    let centroids_img = decode_webp(&read_entry(&archive, "shN_centroids.webp"));
    let labels_img = decode_webp(&read_entry(&archive, "shN_labels.webp"));
    let cluster_count = m["shN"]["count"].as_u64().expect("count") as usize;
    assert!(
        cluster_count > 256,
        "need more clusters than coarse groups to walk the grouped path, got {cluster_count}"
    );

    let centroid_vec = |cluster: usize| -> Vec<f32> {
        let (cx, cy) = ((cluster % 64) as u32, (cluster / 64) as u32);
        let mut v = vec![0.0f32; stride];
        for k in 0..coeffs {
            let p = centroids_img.get_pixel(cx * coeffs as u32 + k as u32, cy);
            for c in 0..3 {
                v[k * 3 + c] = codebook[p[c] as usize];
            }
        }
        v
    };
    let all: Vec<Vec<f32>> = (0..cluster_count).map(centroid_vec).collect();

    // Splats are Morton-reordered, so recover texel -> source index by
    // matching decoded positions against the (distinct, well-separated)
    // source means. Anything else compares a texel's label against the wrong
    // point's SH vector.
    let decoded = decode_means(&archive, total);
    let mut source_of = vec![usize::MAX; total];
    let mut used = vec![false; total];
    for (texel, got) in decoded.iter().enumerate() {
        let (best, _) = splats
            .means
            .iter()
            .enumerate()
            .map(|(s, want)| {
                let d: f32 = (0..3).map(|c| (got[c] - want[c]).powi(2)).sum();
                (s, d)
            })
            .fold((usize::MAX, f32::INFINITY), |acc, cur| {
                if cur.1 < acc.1 { cur } else { acc }
            });
        assert!(!used[best], "position matching is not a bijection");
        used[best] = true;
        source_of[texel] = best;
    }

    let lw = labels_img.width() as usize;
    let mut agreements = 0usize;
    for (texel, &s) in source_of.iter().enumerate() {
        let px = labels_img.get_pixel((texel % lw) as u32, (texel / lw) as u32);
        let chosen = (px[0] as u32 | ((px[1] as u32) << 8)) as usize;

        let src = &splats.sh[s * stride..(s + 1) * stride];
        let dist =
            |v: &Vec<f32>| -> f32 { src.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum() };
        let chosen_dist = dist(&all[chosen]);
        let best_dist = all.iter().map(dist).fold(f32::INFINITY, f32::min);
        if chosen_dist <= best_dist + 1e-3 {
            agreements += 1;
        }
    }
    assert!(
        agreements * 100 >= total * 90,
        "writer emitted the nearest label for only {agreements} of {total} splats"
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

    // Every splat's reconstruction should be near *some* input vector. 64 is
    // a power of two, so the palette policy gives 64 splats 64 centroids and
    // each reconstruction is in fact near its own splat; the assertion is
    // written against the weaker property so it survives a fixture resize.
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
