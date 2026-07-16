//! Pure data model behind the metrics chart: fixed-capacity ring buffers of
//! `(iteration, value)` samples and min/max normalization into the unit
//! square. Kept free of GTK so the math is unit-testable.

use std::collections::VecDeque;

/// Samples kept per series; the oldest are dropped beyond this.
pub const SERIES_CAPACITY: usize = 4096;

/// A fixed-capacity ring buffer of `(iteration, value)` samples.
#[derive(Debug, Clone)]
pub struct RingSeries {
    points: VecDeque<(u32, f32)>,
    capacity: usize,
}

impl Default for RingSeries {
    fn default() -> Self {
        Self::new(SERIES_CAPACITY)
    }
}

impl RingSeries {
    /// # Panics
    ///
    /// Panics if `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "ring capacity must be nonzero");
        Self {
            points: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Append a sample, dropping the oldest one when full.
    pub fn push(&mut self, iter: u32, value: f32) {
        if self.points.len() == self.capacity {
            self.points.pop_front();
        }
        self.points.push_back((iter, value));
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// The most recently pushed sample.
    pub fn last(&self) -> Option<(u32, f32)> {
        self.points.back().copied()
    }

    /// All samples, oldest first.
    pub fn points(&self) -> Vec<(u32, f32)> {
        self.points.iter().copied().collect()
    }

    /// Samples in insertion order (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.points.iter().copied()
    }
}

/// The combined iteration range across all given series, or `None` when
/// every series is empty. Chart polylines share this x domain so both curves
/// line up on the same iteration axis.
pub fn x_domain(series: &[&RingSeries]) -> Option<(u32, u32)> {
    let mut range: Option<(u32, u32)> = None;
    for s in series {
        for (iter, _) in s.iter() {
            range = Some(match range {
                Some((min, max)) => (min.min(iter), max.max(iter)),
                None => (iter, iter),
            });
        }
    }
    range
}

/// Map samples into the unit square: x by iteration position within
/// `[x_min, x_max]`, y min/max-normalized over the samples themselves
/// (0 = smallest value, 1 = largest).
///
/// Degenerate ranges never divide by zero: a single-point x domain and a
/// constant (or all-NaN) series both map to the centre, `0.5`.
pub fn normalize(points: &[(u32, f32)], x_min: u32, x_max: u32) -> Vec<(f32, f32)> {
    if points.is_empty() {
        return Vec::new();
    }
    let (mut y_min, mut y_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(_, v) in points {
        y_min = y_min.min(v);
        y_max = y_max.max(v);
    }
    let x_span = x_max.saturating_sub(x_min) as f32;
    let y_span = y_max - y_min;
    points
        .iter()
        .map(|&(iter, value)| {
            let x = if x_span > 0.0 {
                iter.saturating_sub(x_min) as f32 / x_span
            } else {
                0.5
            };
            let y = if y_span > 0.0 {
                (value - y_min) / y_span
            } else {
                0.5
            };
            (x, y)
        })
        .collect()
}

/// Compact human-readable count: `950` → `"950"`, `12_345` → `"12.3k"`,
/// `3_000_000` → `"3.0M"`.
pub fn format_count(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", f64::from(n) / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}k", f64::from(n) / 1e3)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_keeps_samples_in_order() {
        let mut s = RingSeries::new(8);
        s.push(10, 1.0);
        s.push(20, 2.0);
        s.push(30, 3.0);
        assert_eq!(s.points(), vec![(10, 1.0), (20, 2.0), (30, 3.0)]);
        assert_eq!(s.last(), Some((30, 3.0)));
    }

    #[test]
    fn ring_drops_oldest_on_wraparound() {
        let mut s = RingSeries::new(3);
        for i in 0..5 {
            s.push(i, f32::from(i as u16));
        }
        assert_eq!(s.points(), vec![(2, 2.0), (3, 3.0), (4, 4.0)]);
    }

    #[test]
    fn ring_clear_empties() {
        let mut s = RingSeries::new(3);
        s.push(1, 1.0);
        s.clear();
        assert!(s.points().is_empty());
        assert_eq!(s.last(), None);
    }

    #[test]
    fn default_ring_uses_series_capacity() {
        let mut s = RingSeries::default();
        for i in 0..(SERIES_CAPACITY as u32 + 10) {
            s.push(i, 0.0);
        }
        assert_eq!(s.points().len(), SERIES_CAPACITY);
        assert_eq!(s.points().first(), Some(&(10, 0.0)));
    }

    #[test]
    fn normalize_maps_min_max_to_unit_square() {
        let points = [(100, 10.0), (200, 30.0), (300, 20.0)];
        let norm = normalize(&points, 100, 300);
        assert_eq!(norm[0], (0.0, 0.0)); // x_min, y_min
        assert_eq!(norm[1], (0.5, 1.0)); // midpoint, y_max
        assert_eq!(norm[2], (1.0, 0.5)); // x_max, mid value
    }

    #[test]
    fn normalize_uses_shared_x_domain_wider_than_series() {
        // A series covering only part of the shared domain stays in its slot.
        let points = [(50, 1.0), (100, 2.0)];
        let norm = normalize(&points, 0, 200);
        assert_eq!(norm[0], (0.25, 0.0));
        assert_eq!(norm[1], (0.5, 1.0));
    }

    #[test]
    fn constant_series_centers_without_dividing_by_zero() {
        let points = [(0, 7.5), (10, 7.5), (20, 7.5)];
        let norm = normalize(&points, 0, 20);
        for &(x, y) in &norm {
            assert!(x.is_finite());
            assert_eq!(y, 0.5);
        }
    }

    #[test]
    fn single_point_centers_on_both_axes() {
        let norm = normalize(&[(42, 31.5)], 42, 42);
        assert_eq!(norm, vec![(0.5, 0.5)]);
    }

    #[test]
    fn empty_series_normalizes_to_nothing() {
        assert!(normalize(&[], 0, 100).is_empty());
    }

    #[test]
    fn x_domain_spans_all_series() {
        let mut a = RingSeries::new(4);
        a.push(100, 1.0);
        a.push(400, 2.0);
        let mut b = RingSeries::new(4);
        b.push(50, 3.0);
        b.push(300, 4.0);
        assert_eq!(x_domain(&[&a, &b]), Some((50, 400)));
    }

    #[test]
    fn x_domain_of_empty_series_is_none() {
        let a = RingSeries::new(4);
        let b = RingSeries::new(4);
        assert_eq!(x_domain(&[&a, &b]), None);
        assert_eq!(x_domain(&[]), None);
    }

    #[test]
    fn format_count_scales_units() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(950), "950");
        assert_eq!(format_count(12_345), "12.3k");
        assert_eq!(format_count(3_000_000), "3.0M");
    }
}
