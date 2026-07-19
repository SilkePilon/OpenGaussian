use rayon::prelude::*;

const MIN_ROWS_PER_BAND: usize = 32;

#[derive(Clone, Copy, Default)]
struct Moments {
    count: f64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn push(&mut self, value: f64) {
        self.count += 1.0;
        let delta = value - self.mean;
        self.mean += delta / self.count;
        self.m2 += delta * (value - self.mean);
    }

    fn merge(self, other: Self) -> Self {
        if self.count == 0.0 {
            return other;
        }
        if other.count == 0.0 {
            return self;
        }
        let count = self.count + other.count;
        let delta = other.mean - self.mean;
        Self {
            count,
            mean: self.mean + delta * other.count / count,
            m2: self.m2 + other.m2 + delta * delta * self.count * other.count / count,
        }
    }

    fn variance(self) -> f64 {
        if self.count < 1.0 {
            0.0
        } else {
            self.m2 / self.count
        }
    }
}

fn band_moments(gray: &[u8], w: usize, rows: std::ops::Range<usize>) -> Moments {
    let mut moments = Moments::default();
    for y in rows {
        for x in 1..w - 1 {
            let center = f64::from(gray[y * w + x]);
            let lap = f64::from(gray[(y - 1) * w + x])
                + f64::from(gray[(y + 1) * w + x])
                + f64::from(gray[y * w + x - 1])
                + f64::from(gray[y * w + x + 1])
                - 4.0 * center;
            moments.push(lap);
        }
    }
    moments
}

pub fn variance_of_laplacian_par(gray: &[u8], w: u32, h: u32) -> f64 {
    let (w, h) = (w as usize, h as usize);
    assert_eq!(
        gray.len(),
        w * h,
        "gray buffer length must be exactly w * h"
    );
    if w < 3 || h < 3 {
        return 0.0;
    }

    let interior = h - 2;
    let threads = rayon::current_num_threads().max(1);
    let bands = (interior / MIN_ROWS_PER_BAND).clamp(1, threads);
    let rows_per_band = interior.div_ceil(bands);

    (0..bands)
        .into_par_iter()
        .map(|band| {
            let start = 1 + band * rows_per_band;
            let end = (start + rows_per_band).min(h - 1);
            if start >= end {
                Moments::default()
            } else {
                band_moments(gray, w, start..end)
            }
        })
        .reduce(Moments::default, Moments::merge)
        .variance()
}

pub fn variance_of_laplacian(gray: &[u8], w: u32, h: u32) -> f64 {
    let (w, h) = (w as usize, h as usize);
    assert_eq!(
        gray.len(),
        w * h,
        "gray buffer length must be exactly w * h"
    );
    if w < 3 || h < 3 {
        return 0.0;
    }

    let mut count: f64 = 0.0;
    let mut mean: f64 = 0.0;
    let mut m2: f64 = 0.0;

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let center = f64::from(gray[y * w + x]);
            let lap = f64::from(gray[(y - 1) * w + x])
                + f64::from(gray[(y + 1) * w + x])
                + f64::from(gray[y * w + x - 1])
                + f64::from(gray[y * w + x + 1])
                - 4.0 * center;
            count += 1.0;
            let delta = lap - mean;
            mean += delta / count;
            m2 += delta * (lap - mean);
        }
    }

    if count < 1.0 { 0.0 } else { m2 / count }
}

#[cfg(test)]
mod tests {
    use super::variance_of_laplacian;

    fn box_blur(src: &[u8], w: usize, h: usize) -> Vec<u8> {
        let mut out = src.to_vec();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let mut sum: u32 = 0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        sum += u32::from(src[(y + dy - 1) * w + (x + dx - 1)]);
                    }
                }
                out[y * w + x] = (sum / 9) as u8;
            }
        }
        out
    }

    fn checkerboard(w: usize, h: usize, cell: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if ((x / cell) + (y / cell)).is_multiple_of(2) {
                    img[y * w + x] = 255;
                }
            }
        }
        img
    }

    fn noisy(base: u8, len: usize) -> Vec<u8> {
        let mut state: u32 = 0x1234_5678;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                base.wrapping_add((state % 64) as u8)
            })
            .collect()
    }

    #[test]
    fn flat_image_scores_zero() {
        let img = vec![128u8; 32 * 32];
        let score = variance_of_laplacian(&img, 32, 32);
        assert!(
            score.abs() < 1e-9,
            "flat image should score ~0, got {score}"
        );
    }

    #[test]
    fn noise_scores_higher_than_flat() {
        let flat = vec![128u8; 32 * 32];
        let noisy = noisy(128, 32 * 32);
        let flat_score = variance_of_laplacian(&flat, 32, 32);
        let noisy_score = variance_of_laplacian(&noisy, 32, 32);
        assert!(
            noisy_score > flat_score + 1.0,
            "noise ({noisy_score}) should score well above flat ({flat_score})"
        );
    }

    #[test]
    fn checkerboard_scores_higher_than_blurred_checkerboard() {
        let (w, h) = (32usize, 32usize);
        let sharp = checkerboard(w, h, 4);
        let blurred = box_blur(&sharp, w, h);
        let sharp_score = variance_of_laplacian(&sharp, w as u32, h as u32);
        let blurred_score = variance_of_laplacian(&blurred, w as u32, h as u32);
        assert!(
            sharp_score > blurred_score,
            "sharp ({sharp_score}) should outscore blurred ({blurred_score})"
        );
        assert!(blurred_score > 0.0, "blurred checkerboard still has edges");
    }

    #[test]
    fn tiny_image_scores_zero() {
        assert_eq!(variance_of_laplacian(&[1, 2, 3, 4], 2, 2), 0.0);
        assert_eq!(super::variance_of_laplacian_par(&[1, 2, 3, 4], 2, 2), 0.0);
    }

    #[test]
    fn the_parallel_scorer_matches_the_serial_one() {
        for (w, h) in [(32usize, 32usize), (129, 71), (640, 360), (7, 401)] {
            let img = noisy(60, w * h);
            let serial = variance_of_laplacian(&img, w as u32, h as u32);
            let parallel = super::variance_of_laplacian_par(&img, w as u32, h as u32);
            assert!(
                (serial - parallel).abs() <= serial.abs() * 1e-9 + 1e-9,
                "{w}x{h}: serial {serial} vs parallel {parallel}"
            );
        }
    }

    #[test]
    fn the_parallel_scorer_ranks_sharp_above_blurred() {
        let (w, h) = (128usize, 96usize);
        let sharp = checkerboard(w, h, 4);
        let blurred = box_blur(&sharp, w, h);
        assert!(
            super::variance_of_laplacian_par(&sharp, w as u32, h as u32)
                > super::variance_of_laplacian_par(&blurred, w as u32, h as u32)
        );
    }
}
