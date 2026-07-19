use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strength {
    Gentle,
    Balanced,
    Aggressive,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsolationSettings {
    pub k: usize,
    pub sigma: f32,
    pub min_ratio: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanupSettings {
    pub opacity_below: Option<f32>,
    pub scale_above_median: Option<f32>,
    pub isolation: Option<IsolationSettings>,
}

impl CleanupSettings {
    pub fn preset(strength: Strength) -> Self {
        match strength {
            Strength::Gentle => Self {
                opacity_below: Some(0.02),
                scale_above_median: Some(20.0),
                isolation: Some(IsolationSettings {
                    k: 16,
                    sigma: 3.0,
                    min_ratio: 4.0,
                }),
            },
            Strength::Balanced => Self {
                opacity_below: Some(0.05),
                scale_above_median: Some(10.0),
                isolation: Some(IsolationSettings {
                    k: 16,
                    sigma: 2.0,
                    min_ratio: 3.0,
                }),
            },
            Strength::Aggressive => Self {
                opacity_below: Some(0.10),
                scale_above_median: Some(5.0),
                isolation: Some(IsolationSettings {
                    k: 24,
                    sigma: 1.5,
                    min_ratio: 2.0,
                }),
            },
        }
    }

    pub fn any_enabled(&self) -> bool {
        self.opacity_below.is_some()
            || self.scale_above_median.is_some()
            || self.isolation.is_some()
    }
}

impl Default for CleanupSettings {
    fn default() -> Self {
        Self::preset(Strength::Balanced)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    NotFinite,
    Transparent,
    Oversized,
    Isolated,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub not_finite: u32,
    pub transparent: u32,
    pub oversized: u32,
    pub isolated: u32,
    pub flags: Vec<Option<Reason>>,
}

impl CleanupReport {
    pub fn flagged(&self) -> u32 {
        self.not_finite + self.transparent + self.oversized + self.isolated
    }

    pub fn mask(&self) -> Vec<bool> {
        self.flags.iter().map(Option::is_some).collect()
    }

    pub fn breakdown(&self) -> Vec<(&'static str, u32)> {
        [
            ("unrenderable", self.not_finite),
            ("near-transparent", self.transparent),
            ("oversized", self.oversized),
            ("isolated", self.isolated),
        ]
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SplatAttrs<'a> {
    pub means: &'a [Vec3],
    pub max_scales: &'a [f32],
    pub opacities: &'a [f32],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub label: &'static str,
    pub fraction: f32,
}

const PROGRESS_CHUNKS: usize = 100;

const ATTRIBUTE_PASS_SHARE: f32 = 0.05;

pub fn flag_splats(attrs: SplatAttrs<'_>, settings: &CleanupSettings) -> CleanupReport {
    flag_splats_with_progress(attrs, settings, &mut |_| {})
}

pub fn flag_splats_with_progress(
    attrs: SplatAttrs<'_>,
    settings: &CleanupSettings,
    on_progress: &mut dyn FnMut(Progress),
) -> CleanupReport {
    let n = attrs.means.len();
    assert_eq!(attrs.max_scales.len(), n, "max_scales length mismatch");
    assert_eq!(attrs.opacities.len(), n, "opacities length mismatch");

    let mut report = CleanupReport {
        flags: vec![None; n],
        ..Default::default()
    };
    on_progress(Progress {
        label: "Reading splat attributes",
        fraction: 0.0,
    });

    for i in 0..n {
        if !attrs.means[i].is_finite()
            || !attrs.max_scales[i].is_finite()
            || !attrs.opacities[i].is_finite()
        {
            report.flags[i] = Some(Reason::NotFinite);
            report.not_finite += 1;
        }
    }

    if let Some(threshold) = settings.opacity_below {
        on_progress(Progress {
            label: "Checking opacity",
            fraction: ATTRIBUTE_PASS_SHARE / 3.0,
        });
        for i in 0..n {
            if report.flags[i].is_none() && attrs.opacities[i] < threshold {
                report.flags[i] = Some(Reason::Transparent);
                report.transparent += 1;
            }
        }
    }

    if let Some(factor) = settings.scale_above_median {
        on_progress(Progress {
            label: "Checking splat sizes",
            fraction: ATTRIBUTE_PASS_SHARE * 2.0 / 3.0,
        });
        let surviving: Vec<f32> = (0..n)
            .filter(|&i| report.flags[i].is_none())
            .map(|i| attrs.max_scales[i])
            .collect();
        if let Some(median) = median(&surviving)
            && median > 0.0
        {
            let limit = median * factor;
            for i in 0..n {
                if report.flags[i].is_none() && attrs.max_scales[i] > limit {
                    report.flags[i] = Some(Reason::Oversized);
                    report.oversized += 1;
                }
            }
        }
    }

    if let Some(isolation) = settings.isolation {
        let survivors: Vec<u32> = (0..n)
            .filter(|&i| report.flags[i].is_none())
            .map(|i| i as u32)
            .collect();
        let mut report_isolation = |fraction: f32| {
            on_progress(Progress {
                label: "Looking for isolated splats",
                fraction: ATTRIBUTE_PASS_SHARE + fraction * (1.0 - ATTRIBUTE_PASS_SHARE),
            });
        };
        report_isolation(0.0);
        for index in isolated_indices(attrs.means, &survivors, isolation, &mut report_isolation) {
            report.flags[index as usize] = Some(Reason::Isolated);
            report.isolated += 1;
        }
    }

    on_progress(Progress {
        label: "Done",
        fraction: 1.0,
    });
    report
}

fn median(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(sorted[sorted.len() / 2])
}

fn isolated_indices(
    means: &[Vec3],
    candidates: &[u32],
    settings: IsolationSettings,
    on_progress: &mut dyn FnMut(f32),
) -> Vec<u32> {
    let k = settings.k.max(1);
    if candidates.len() <= k + 1 {
        return Vec::new();
    }

    let grid = Grid::build(means, candidates);
    let chunk = candidates.len().div_ceil(PROGRESS_CHUNKS).max(1);
    let mut distances: Vec<f32> = Vec::with_capacity(candidates.len());
    for batch in candidates.chunks(chunk) {
        distances.par_extend(
            batch
                .par_iter()
                .map(|&i| grid.mean_knn_distance(means, i, k)),
        );
        on_progress(distances.len() as f32 / candidates.len() as f32);
    }

    let finite: Vec<f32> = distances
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .collect();
    if finite.is_empty() {
        return Vec::new();
    }
    let mean = finite.iter().sum::<f32>() / finite.len() as f32;
    let variance = finite.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / finite.len() as f32;
    let std_dev = variance.sqrt();
    if std_dev <= 0.0 {
        return Vec::new();
    }
    let typical = median(&finite).unwrap_or(mean);
    let limit = (mean + settings.sigma * std_dev).max(typical * settings.min_ratio);

    candidates
        .iter()
        .zip(&distances)
        .filter(|&(_, &d)| d > limit)
        .map(|(&i, _)| i)
        .collect()
}

struct Grid {
    cell: f32,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl Grid {
    fn build(means: &[Vec3], candidates: &[u32]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &i in candidates {
            let p = means[i as usize];
            if p.is_finite() {
                min = min.min(p);
                max = max.max(p);
            }
        }
        let extent = (max - min).max_element().max(f32::MIN_POSITIVE);
        let per_axis = (candidates.len() as f32).cbrt().max(1.0);
        let cell = (extent / per_axis).max(f32::MIN_POSITIVE);

        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for &i in candidates {
            let p = means[i as usize];
            if p.is_finite() {
                cells.entry(cell_of(p, cell)).or_default().push(i);
            }
        }
        Self { cell, cells }
    }

    fn mean_knn_distance(&self, means: &[Vec3], index: u32, k: usize) -> f32 {
        let origin = means[index as usize];
        if !origin.is_finite() {
            return f32::INFINITY;
        }
        let home = cell_of(origin, self.cell);
        let mut best: Vec<f32> = Vec::with_capacity(k + 1);

        let max_ring: i32 = 64;
        for ring in 0..=max_ring {
            if best.len() == k {
                let ring_floor = (ring - 1).max(0) as f32 * self.cell;
                if ring_floor * ring_floor > best[0] {
                    break;
                }
            }
            let mut visited_any = false;
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring > 0 && dx.abs() != ring && dy.abs() != ring && dz.abs() != ring {
                            continue;
                        }
                        let key = [home[0] + dx, home[1] + dy, home[2] + dz];
                        let Some(bucket) = self.cells.get(&key) else {
                            continue;
                        };
                        visited_any = true;
                        for &other in bucket {
                            if other == index {
                                continue;
                            }
                            let d2 = origin.distance_squared(means[other as usize]);
                            push_best(&mut best, d2, k);
                        }
                    }
                }
            }
            if ring > 0 && !visited_any && best.len() == k {
                break;
            }
        }

        if best.is_empty() {
            return f32::INFINITY;
        }
        best.iter().map(|d2| d2.sqrt()).sum::<f32>() / best.len() as f32
    }
}

fn push_best(best: &mut Vec<f32>, value: f32, k: usize) {
    if best.len() == k {
        if value >= best[0] {
            return;
        }
        best[0] = value;
    } else {
        best.push(value);
    }
    best.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
}

fn cell_of(p: Vec3, cell: f32) -> [i32; 3] {
    [
        (p.x / cell).floor() as i32,
        (p.y / cell).floor() as i32,
        (p.z / cell).floor() as i32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs<'a>(means: &'a [Vec3], scales: &'a [f32], opacities: &'a [f32]) -> SplatAttrs<'a> {
        SplatAttrs {
            means,
            max_scales: scales,
            opacities,
        }
    }

    fn only_opacity(threshold: f32) -> CleanupSettings {
        CleanupSettings {
            opacity_below: Some(threshold),
            scale_above_median: None,
            isolation: None,
        }
    }

    fn only_scale(factor: f32) -> CleanupSettings {
        CleanupSettings {
            opacity_below: None,
            scale_above_median: Some(factor),
            isolation: None,
        }
    }

    fn only_isolation(k: usize, sigma: f32) -> CleanupSettings {
        CleanupSettings {
            opacity_below: None,
            scale_above_median: None,
            isolation: Some(IsolationSettings {
                k,
                sigma,
                min_ratio: 3.0,
            }),
        }
    }

    fn lattice() -> Vec<Vec3> {
        let mut points = Vec::new();
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    points.push(Vec3::new(x as f32, y as f32, z as f32));
                }
            }
        }
        points
    }

    #[test]
    fn transparent_splats_are_flagged_below_the_threshold() {
        let means = vec![Vec3::ZERO; 4];
        let scales = vec![1.0; 4];
        let opacities = vec![0.9, 0.05, 0.049, 0.0];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_opacity(0.05));
        assert_eq!(report.transparent, 2);
        assert_eq!(
            report.mask(),
            vec![false, false, true, true],
            "0.05 is not below 0.05"
        );
    }

    #[test]
    fn oversized_splats_are_measured_against_the_median() {
        let means = vec![Vec3::ZERO; 5];
        let scales = vec![1.0, 1.0, 1.0, 1.0, 25.0];
        let opacities = vec![1.0; 5];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_scale(10.0));
        assert_eq!(report.oversized, 1);
        assert_eq!(report.flags[4], Some(Reason::Oversized));
    }

    #[test]
    fn a_uniformly_scaled_model_loses_nothing_to_the_scale_pass() {
        let means = vec![Vec3::ZERO; 100];
        let scales = vec![0.3; 100];
        let opacities = vec![1.0; 100];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_scale(10.0));
        assert_eq!(report.flagged(), 0);
    }

    #[test]
    fn a_speck_far_from_the_cluster_is_isolated() {
        let mut means = lattice();
        means.push(Vec3::new(500.0, 500.0, 500.0));
        let scales = vec![1.0; means.len()];
        let opacities = vec![1.0; means.len()];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_isolation(8, 2.0));
        assert_eq!(report.isolated, 1);
        assert_eq!(report.flags[means.len() - 1], Some(Reason::Isolated));
    }

    #[test]
    fn an_even_cloud_keeps_all_its_splats() {
        let means = lattice();
        let scales = vec![1.0; means.len()];
        let opacities = vec![1.0; means.len()];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_isolation(8, 2.0));
        assert_eq!(report.isolated, 0, "a regular lattice has no outliers");
    }

    #[test]
    fn the_edge_of_a_cloud_survives_the_sigma_test() {
        let means = lattice();
        let scales = vec![1.0; means.len()];
        let opacities = vec![1.0; means.len()];
        let without_guard = CleanupSettings {
            opacity_below: None,
            scale_above_median: None,
            isolation: Some(IsolationSettings {
                k: 8,
                sigma: 2.0,
                min_ratio: 1.0,
            }),
        };
        let report = flag_splats(attrs(&means, &scales, &opacities), &without_guard);
        assert!(
            report.isolated > 0,
            "sigma alone should flag the lattice corners"
        );
        let guarded = flag_splats(attrs(&means, &scales, &opacities), &only_isolation(8, 2.0));
        assert_eq!(guarded.isolated, 0);
    }

    #[test]
    fn isolation_needs_more_points_than_neighbours() {
        let means = vec![Vec3::ZERO, Vec3::X, Vec3::new(90.0, 0.0, 0.0)];
        let scales = vec![1.0; 3];
        let opacities = vec![1.0; 3];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_isolation(8, 2.0));
        assert_eq!(report.flagged(), 0);
    }

    #[test]
    fn transparent_splats_do_not_skew_the_scale_median() {
        let means = vec![Vec3::ZERO; 6];
        let scales = vec![1.0, 1.0, 20.0, 40.0, 40.0, 40.0];
        let opacities = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let settings = CleanupSettings {
            opacity_below: Some(0.05),
            scale_above_median: Some(10.0),
            isolation: None,
        };
        let report = flag_splats(attrs(&means, &scales, &opacities), &settings);
        assert_eq!(report.transparent, 3);
        assert_eq!(report.oversized, 1);
        assert_eq!(report.flags[2], Some(Reason::Oversized));
    }

    #[test]
    fn non_finite_splats_are_always_flagged() {
        let means = vec![Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ZERO];
        let scales = vec![1.0, 1.0, f32::INFINITY];
        let opacities = vec![1.0; 3];
        let report = flag_splats(
            attrs(&means, &scales, &opacities),
            &CleanupSettings::default(),
        );
        assert_eq!(report.not_finite, 2);
        assert_eq!(report.flags[0], None);
    }

    #[test]
    fn an_empty_model_reports_nothing() {
        let report = flag_splats(attrs(&[], &[], &[]), &CleanupSettings::default());
        assert_eq!(report.flagged(), 0);
        assert!(report.flags.is_empty());
        assert!(report.breakdown().is_empty());
    }

    #[test]
    fn disabled_passes_flag_nothing() {
        let means = lattice();
        let scales = vec![1.0; means.len()];
        let opacities = vec![0.001; means.len()];
        let settings = CleanupSettings {
            opacity_below: None,
            scale_above_median: None,
            isolation: None,
        };
        assert!(!settings.any_enabled());
        let report = flag_splats(attrs(&means, &scales, &opacities), &settings);
        assert_eq!(report.flagged(), 0);
    }

    #[test]
    fn presets_get_stricter_with_strength() {
        let gentle = CleanupSettings::preset(Strength::Gentle);
        let balanced = CleanupSettings::preset(Strength::Balanced);
        let aggressive = CleanupSettings::preset(Strength::Aggressive);
        assert!(gentle.opacity_below < balanced.opacity_below);
        assert!(balanced.opacity_below < aggressive.opacity_below);
        assert!(gentle.scale_above_median > balanced.scale_above_median);
        assert!(balanced.scale_above_median > aggressive.scale_above_median);
    }

    #[test]
    fn breakdown_lists_only_the_passes_that_caught_something() {
        let means = vec![Vec3::ZERO; 3];
        let scales = vec![1.0; 3];
        let opacities = vec![1.0, 0.0, 0.0];
        let report = flag_splats(attrs(&means, &scales, &opacities), &only_opacity(0.05));
        assert_eq!(report.breakdown(), vec![("near-transparent", 2)]);
    }

    #[test]
    fn progress_runs_from_zero_to_one_without_going_backwards() {
        let mut means = lattice();
        means.push(Vec3::new(500.0, 500.0, 500.0));
        let scales = vec![1.0; means.len()];
        let opacities = vec![1.0; means.len()];

        let mut seen: Vec<Progress> = Vec::new();
        let report = flag_splats_with_progress(
            attrs(&means, &scales, &opacities),
            &CleanupSettings::default(),
            &mut |p| seen.push(p),
        );

        assert_eq!(report.isolated, 1, "the run itself must still be correct");
        assert!(
            seen.len() >= 2,
            "expected several updates, got {}",
            seen.len()
        );
        assert_eq!(seen.first().unwrap().fraction, 0.0);
        assert_eq!(seen.last().unwrap().fraction, 1.0);
        for pair in seen.windows(2) {
            assert!(
                pair[1].fraction >= pair[0].fraction,
                "progress went backwards: {:?} then {:?}",
                pair[0],
                pair[1]
            );
        }
        assert!(
            seen.iter().all(|p| (0.0..=1.0).contains(&p.fraction)),
            "fractions must stay in range: {seen:?}"
        );
        assert!(
            seen.iter()
                .any(|p| p.label == "Looking for isolated splats"),
            "the slow pass must announce itself: {seen:?}"
        );
    }

    #[test]
    fn progress_still_completes_when_every_pass_is_off() {
        let means = lattice();
        let scales = vec![1.0; means.len()];
        let opacities = vec![1.0; means.len()];
        let settings = CleanupSettings {
            opacity_below: None,
            scale_above_median: None,
            isolation: None,
        };
        let mut seen = Vec::new();
        flag_splats_with_progress(attrs(&means, &scales, &opacities), &settings, &mut |p| {
            seen.push(p)
        });
        assert_eq!(seen.last().unwrap().fraction, 1.0);
    }

    #[test]
    fn knn_ring_search_matches_brute_force() {
        let means = lattice();
        let candidates: Vec<u32> = (0..means.len() as u32).collect();
        let grid = Grid::build(&means, &candidates);
        let k = 5;
        for &i in &candidates {
            let mut brute: Vec<f32> = candidates
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| means[i as usize].distance(means[j as usize]))
                .collect();
            brute.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let expected = brute[..k].iter().sum::<f32>() / k as f32;
            let actual = grid.mean_knn_distance(&means, i, k);
            assert!(
                (actual - expected).abs() < 1e-4,
                "splat {i}: grid {actual} vs brute force {expected}"
            );
        }
    }
}
