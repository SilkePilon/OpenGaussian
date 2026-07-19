use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wheel {
    pub level: f32,
    pub color: [f32; 3],
    pub strength: f32,
}

impl Default for Wheel {
    fn default() -> Self {
        Self {
            level: 0.0,
            color: [0.5; 3],
            strength: 0.0,
        }
    }
}

impl Wheel {
    pub fn offset(&self) -> [f32; 3] {
        let mut out = [0.0; 3];
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.level + (self.color[i] - 0.5) * 2.0 * self.strength;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grade {
    pub exposure_ev: f32,
    pub temperature: f32,
    pub tint: f32,
    pub shadows: Wheel,
    pub midtones: Wheel,
    pub highlights: Wheel,
    pub contrast: f32,
    pub saturation: f32,
    pub tone_map: bool,
    pub background: [f32; 4],
}

impl Default for Grade {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            temperature: 0.0,
            tint: 0.0,
            shadows: Wheel::default(),
            midtones: Wheel::default(),
            highlights: Wheel::default(),
            contrast: 1.0,
            saturation: 1.0,
            tone_map: false,
            background: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

impl Grade {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn white_balance(&self) -> [f32; 3] {
        [
            1.0 + 0.3 * self.temperature,
            1.0 + 0.3 * self.tint,
            1.0 - 0.3 * self.temperature,
        ]
    }

    pub fn uniform(&self) -> GradeUniform {
        let lift = self.shadows.offset();
        let mid = self.midtones.offset();
        let gain_off = self.highlights.offset();
        let wb = self.white_balance();
        GradeUniform {
            lift: [lift[0], lift[1], lift[2], 0.0],
            gamma: [exp2(-mid[0]), exp2(-mid[1]), exp2(-mid[2]), 0.0],
            gain: [exp2(gain_off[0]), exp2(gain_off[1]), exp2(gain_off[2]), 0.0],
            white_balance: [wb[0], wb[1], wb[2], 0.0],
            background: [
                self.background[0] * self.background[3],
                self.background[1] * self.background[3],
                self.background[2] * self.background[3],
                self.background[3],
            ],
            params: [
                exp2(self.exposure_ev),
                self.contrast,
                self.saturation,
                f32::from(u8::from(self.tone_map)),
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GradeUniform {
    pub lift: [f32; 4],
    pub gamma: [f32; 4],
    pub gain: [f32; 4],
    pub white_balance: [f32; 4],
    pub background: [f32; 4],
    pub params: [f32; 4],
}

impl Default for GradeUniform {
    fn default() -> Self {
        Grade::default().uniform()
    }
}

const LUMA_709: [f32; 3] = [0.2126, 0.7152, 0.0722];
const CONTRAST_PIVOT: f32 = 0.18;

fn exp2(x: f32) -> f32 {
    x.exp2()
}

pub fn apply(grade: &Grade, pixel: [f32; 4]) -> [f32; 4] {
    let u = grade.uniform();
    let alpha = pixel[3];
    let mut rgb = if alpha > 1e-6 {
        [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha]
    } else {
        [0.0; 3]
    };

    for (i, c) in rgb.iter_mut().enumerate() {
        *c *= u.params[0];
        *c *= u.white_balance[i];
        *c += u.lift[i] * (1.0 - *c);
        *c = c.max(0.0).powf(u.gamma[i]);
        *c *= u.gain[i];
        *c = (*c - CONTRAST_PIVOT) * u.params[1] + CONTRAST_PIVOT;
    }

    let luma = rgb[0] * LUMA_709[0] + rgb[1] * LUMA_709[1] + rgb[2] * LUMA_709[2];
    for c in &mut rgb {
        *c = luma + (*c - luma) * u.params[2];
    }

    if u.params[3] > 0.5 {
        for c in &mut rgb {
            *c = aces(*c);
        }
    }
    for c in &mut rgb {
        *c = c.clamp(0.0, 1.0);
    }

    let inv = 1.0 - alpha;
    [
        rgb[0] * alpha + u.background[0] * inv,
        rgb[1] * alpha + u.background[1] * inv,
        rgb[2] * alpha + u.background[2] * inv,
        alpha + u.background[3] * inv,
    ]
}

fn aces(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn opaque(rgb: [f32; 3]) -> [f32; 4] {
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    fn assert_close(got: [f32; 4], want: [f32; 4]) {
        for i in 0..4 {
            assert!(
                (got[i] - want[i]).abs() < 1e-4,
                "channel {i}: got {got:?}, want {want:?}"
            );
        }
    }

    #[test]
    fn the_default_grade_changes_nothing() {
        let grade = Grade::default();
        assert!(grade.is_default());
        for rgb in [[0.0, 0.0, 0.0], [0.18, 0.5, 1.0], [1.0, 1.0, 1.0]] {
            assert_close(apply(&grade, opaque(rgb)), opaque(rgb));
        }
    }

    #[test]
    fn the_default_grade_keeps_transparency() {
        let pixel = [0.1, 0.2, 0.3, 0.5];
        assert_close(apply(&Grade::default(), pixel), pixel);
    }

    #[test]
    fn one_stop_of_exposure_doubles_the_colour() {
        let grade = Grade {
            exposure_ev: 1.0,
            ..Default::default()
        };
        assert_close(
            apply(&grade, opaque([0.2, 0.3, 0.4])),
            opaque([0.4, 0.6, 0.8]),
        );
    }

    #[test]
    fn exposure_cannot_push_past_white() {
        let grade = Grade {
            exposure_ev: 4.0,
            ..Default::default()
        };
        assert_close(
            apply(&grade, opaque([0.5, 0.5, 0.5])),
            opaque([1.0, 1.0, 1.0]),
        );
    }

    #[test]
    fn zero_saturation_leaves_luma() {
        let grade = Grade {
            saturation: 0.0,
            ..Default::default()
        };
        let out = apply(&grade, opaque([1.0, 0.0, 0.0]));
        assert!((out[0] - LUMA_709[0]).abs() < 1e-4, "{out:?}");
        assert!((out[0] - out[1]).abs() < EPS && (out[1] - out[2]).abs() < EPS);
    }

    #[test]
    fn contrast_pivots_around_middle_grey() {
        let grade = Grade {
            contrast: 2.0,
            ..Default::default()
        };
        let pivot = apply(&grade, opaque([CONTRAST_PIVOT; 3]));
        assert!((pivot[0] - CONTRAST_PIVOT).abs() < 1e-4, "{pivot:?}");
        let bright = apply(&grade, opaque([0.38; 3]));
        assert!(bright[0] > 0.38, "contrast should push highlights up");
        let dark = apply(&grade, opaque([0.08; 3]));
        assert!(dark[0] < 0.08, "contrast should push shadows down");
    }

    #[test]
    fn warming_trades_red_against_blue() {
        let grade = Grade {
            temperature: 1.0,
            ..Default::default()
        };
        let out = apply(&grade, opaque([0.5, 0.5, 0.5]));
        assert!(out[0] > 0.5 && out[2] < 0.5, "{out:?}");
        assert!((out[1] - 0.5).abs() < EPS, "tint untouched: {out:?}");
    }

    #[test]
    fn lifting_shadows_brightens_black_but_not_white() {
        let grade = Grade {
            shadows: Wheel {
                level: 0.2,
                ..Default::default()
            },
            ..Default::default()
        };
        let black = apply(&grade, opaque([0.0; 3]));
        let white = apply(&grade, opaque([1.0; 3]));
        assert!(black[0] > 0.19 && black[0] < 0.21, "{black:?}");
        assert!((white[0] - 1.0).abs() < EPS, "{white:?}");
    }

    #[test]
    fn raising_highlights_gains_and_raising_midtones_gammas() {
        let gained = apply(
            &Grade {
                highlights: Wheel {
                    level: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            opaque([0.25; 3]),
        );
        assert!((gained[0] - 0.5).abs() < 1e-4, "{gained:?}");

        let mids = apply(
            &Grade {
                midtones: Wheel {
                    level: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            opaque([0.25; 3]),
        );
        assert!((mids[0] - 0.5).abs() < 1e-4, "pow(0.25, 0.5): {mids:?}");
    }

    #[test]
    fn a_wheel_colour_only_bites_with_strength() {
        let wheel = Wheel {
            color: [1.0, 0.0, 0.0],
            strength: 0.0,
            level: 0.0,
        };
        assert_eq!(wheel.offset(), [0.0; 3]);
        let pushed = Wheel {
            strength: 0.5,
            ..wheel
        };
        let off = pushed.offset();
        assert!(off[0] > 0.0 && off[1] < 0.0, "{off:?}");
    }

    #[test]
    fn tone_mapping_compresses_highlights_and_keeps_black() {
        let grade = Grade {
            tone_map: true,
            ..Default::default()
        };
        let black = apply(&grade, opaque([0.0; 3]));
        assert!(black[0] < 1e-3, "{black:?}");
        let white = apply(&grade, opaque([1.0; 3]));
        assert!(
            white[0] < 1.0,
            "ACES should not reach 1.0 at 1.0: {white:?}"
        );
        assert!(white[0] > 0.7, "{white:?}");
    }

    #[test]
    fn the_background_shows_through_transparent_pixels() {
        let grade = Grade {
            background: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        let empty = apply(&grade, [0.0, 0.0, 0.0, 0.0]);
        assert_close(empty, [1.0, 0.0, 0.0, 1.0]);
        let covered = apply(&grade, [0.0, 1.0, 0.0, 1.0]);
        assert_close(covered, [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn the_uniform_packs_defaults_as_no_ops() {
        let u = Grade::default().uniform();
        assert_eq!(u.lift, [0.0; 4]);
        assert_eq!(u.gamma, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(u.gain, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(u.white_balance, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(u.background, [0.0; 4]);
        assert_eq!(u.params, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(std::mem::size_of::<GradeUniform>(), 96);
    }
}
