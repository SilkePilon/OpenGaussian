//! Image-space effects: everything that happens to the finished picture.
//!
//! Every active clip folds its strength into one flat [`ImageFx`], so the blit
//! shader applies a fixed list of steps with no dynamic loop. Each step is a
//! no-op at its default, which is what an empty clip list produces.

use crate::effects::{Active, Direction, Effect};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageFx {
    pub flash_color: [f32; 3],
    pub flash_amount: f32,
    pub leak_color: [f32; 3],
    pub leak_amount: f32,
    pub leak_angle: f32,
    pub leak_softness: f32,
    pub leak_phase: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub vignette_amount: f32,
    pub vignette_radius: f32,
    pub vignette_softness: f32,
    pub split_offset: f32,
    pub split_angle: f32,
    pub block_size: f32,
    pub block_jitter: f32,
    pub block_chance: f32,
    pub time_s: f32,
}

impl Default for ImageFx {
    fn default() -> Self {
        Self {
            flash_color: [0.0; 3],
            flash_amount: 0.0,
            leak_color: [0.0; 3],
            leak_amount: 0.0,
            leak_angle: 0.0,
            leak_softness: 0.5,
            leak_phase: 0.0,
            grain_amount: 0.0,
            grain_size: 1.0,
            vignette_amount: 0.0,
            vignette_radius: 0.5,
            vignette_softness: 0.5,
            split_offset: 0.0,
            split_angle: 0.0,
            block_size: 1.0,
            block_jitter: 0.0,
            block_chance: 0.0,
            time_s: 0.0,
        }
    }
}

impl ImageFx {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Folds every image-space effect in `active` into one set of strengths.
    /// Strengths of the same kind add and clamp, so two vignettes read as one
    /// stronger vignette rather than fighting each other.
    pub fn from_active(active: &[Active]) -> Self {
        let mut fx = Self::default();
        for a in active.iter().filter(|a| !a.effect.is_splat_space()) {
            let p = a.progress.clamp(0.0, 1.0);
            fx.time_s = a.time_s;
            match a.effect {
                Effect::Fade { color, direction } => {
                    fx.flash_color = color;
                    fx.flash_amount += match direction {
                        Direction::In => p,
                        Direction::Out => 1.0 - p,
                    };
                }
                Effect::Vignette {
                    amount,
                    radius,
                    softness,
                } => {
                    fx.vignette_amount += amount * p;
                    fx.vignette_radius = radius;
                    fx.vignette_softness = softness.max(1e-3);
                }
                Effect::LightLeak {
                    color,
                    angle,
                    softness,
                    drift,
                } => {
                    fx.leak_color = color;
                    fx.leak_amount += p;
                    fx.leak_angle = angle;
                    fx.leak_softness = softness.max(1e-3);
                    fx.leak_phase = a.time_s * drift;
                }
                Effect::Grain { amount, size } => {
                    fx.grain_amount += amount * p;
                    fx.grain_size = size.max(0.25);
                }
                Effect::RgbSplit { offset, angle } => {
                    fx.split_offset += offset * p;
                    fx.split_angle = angle;
                }
                Effect::BlockGlitch {
                    block,
                    jitter,
                    chance,
                } => {
                    fx.block_size = block.max(1.0);
                    fx.block_jitter += jitter * p;
                    fx.block_chance += chance * p;
                }
                _ => {}
            }
        }
        fx.flash_amount = fx.flash_amount.clamp(0.0, 1.0);
        fx.leak_amount = fx.leak_amount.clamp(0.0, 1.0);
        fx.grain_amount = fx.grain_amount.clamp(0.0, 1.0);
        fx.vignette_amount = fx.vignette_amount.clamp(0.0, 1.0);
        fx.block_jitter = fx.block_jitter.clamp(0.0, 1.0);
        fx.block_chance = fx.block_chance.clamp(0.0, 1.0);
        fx.split_offset = fx.split_offset.max(0.0);
        fx
    }

    pub fn uniform(&self) -> ImageFxUniform {
        ImageFxUniform {
            flash: [
                self.flash_color[0],
                self.flash_color[1],
                self.flash_color[2],
                self.flash_amount,
            ],
            leak: [
                self.leak_color[0],
                self.leak_color[1],
                self.leak_color[2],
                self.leak_amount,
            ],
            leak_params: [
                self.leak_angle,
                self.leak_softness,
                self.leak_phase,
                self.grain_amount,
            ],
            vignette: [
                self.vignette_amount,
                self.vignette_radius,
                self.vignette_softness,
                self.grain_size,
            ],
            glitch: [
                self.split_offset,
                self.split_angle,
                self.block_size,
                self.block_jitter,
            ],
            glitch2: [self.block_chance, self.time_s, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImageFxUniform {
    /// flash colour rgb, flash amount in w
    pub flash: [f32; 4],
    /// leak colour rgb, leak amount in w
    pub leak: [f32; 4],
    /// leak angle, leak softness, leak drift phase, grain amount
    pub leak_params: [f32; 4],
    /// vignette amount, vignette radius, vignette softness, grain size
    pub vignette: [f32; 4],
    /// split offset in pixels, split angle, block size in pixels, block jitter
    pub glitch: [f32; 4],
    /// block chance, time in seconds, unused, unused
    pub glitch2: [f32; 4],
}

impl Default for ImageFxUniform {
    fn default() -> Self {
        ImageFx::default().uniform()
    }
}

/// Cheap deterministic hash in 0..1, the same fract-of-sine form the shader uses.
pub fn hash2(x: f32, y: f32) -> f32 {
    let v = (x * 127.1 + y * 311.7).sin() * 43758.545;
    v - v.floor()
}

/// The reference for the screen-space half of the shader: leak, vignette, grain
/// and flash, in that order, against a `uv` in 0..1. The two coordinate-warping
/// steps (RGB split and block glitch) are not modelled here — they change which
/// texel is read, not what happens to it.
pub fn apply(fx: &ImageFx, uv: [f32; 2], rgb: [f32; 3]) -> [f32; 3] {
    let mut out = rgb;

    if fx.leak_amount > 0.0 {
        let (s, c) = (fx.leak_angle * std::f32::consts::TAU).sin_cos();
        let d = (uv[0] - 0.5) * c + (uv[1] - 0.5) * s + fx.leak_phase.sin() * 0.25;
        let band = (1.0 - (d.abs() / fx.leak_softness.max(1e-3)).min(1.0)).powi(2);
        for (c, leak) in out.iter_mut().zip(fx.leak_color) {
            *c += leak * band * fx.leak_amount;
        }
    }

    if fx.vignette_amount > 0.0 {
        let dx = uv[0] - 0.5;
        let dy = uv[1] - 0.5;
        let r = (dx * dx + dy * dy).sqrt() * std::f32::consts::SQRT_2;
        let t =
            ((r - fx.vignette_radius.max(1e-3)) / fx.vignette_softness.max(1e-3)).clamp(0.0, 1.0);
        let shade = 1.0 - t * t * fx.vignette_amount;
        for c in &mut out {
            *c *= shade;
        }
    }

    if fx.grain_amount > 0.0 {
        let size = fx.grain_size.max(1e-3);
        let n = hash2(uv[0] / size, uv[1] / size) - 0.5;
        for c in &mut out {
            *c += n * fx.grain_amount * 0.5;
        }
    }

    if fx.flash_amount > 0.0 {
        for (c, flash) in out.iter_mut().zip(fx.flash_color) {
            *c += (flash - *c) * fx.flash_amount;
        }
    }

    for c in &mut out {
        *c = c.clamp(0.0, 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Active, Direction, Effect};

    fn active(effect: Effect, progress: f32) -> Active {
        Active {
            effect,
            progress,
            time_s: 0.0,
            lane: 0,
        }
    }

    const MID: [f32; 3] = [0.5, 0.5, 0.5];
    const CENTER: [f32; 2] = [0.5, 0.5];

    #[test]
    fn nothing_active_changes_nothing() {
        let fx = ImageFx::from_active(&[]);
        assert!(fx.is_default());
        assert_eq!(apply(&fx, CENTER, MID), MID);
        let u = fx.uniform();
        assert_eq!(u.flash, [0.0; 4]);
        assert_eq!(u.leak, [0.0; 4]);
        assert_eq!(u.vignette[0], 0.0);
        assert_eq!(u.glitch[0], 0.0);
        assert_eq!(std::mem::size_of::<ImageFxUniform>(), 96);
    }

    #[test]
    fn an_effect_at_progress_zero_is_a_no_op() {
        for effect in Effect::CATALOGUE
            .into_iter()
            .filter(|e| !e.is_splat_space() && !matches!(e, Effect::Fade { .. }))
        {
            let fx = ImageFx::from_active(&[active(effect, 0.0)]);
            let out = apply(&fx, [0.2, 0.8], MID);
            for i in 0..3 {
                assert!(
                    (out[i] - MID[i]).abs() < 1e-6,
                    "{} moved a pixel: {out:?}",
                    effect.name()
                );
            }
        }
    }

    #[test]
    fn a_fade_in_ends_on_the_fade_colour() {
        let effect = Effect::Fade {
            color: [0.0, 0.0, 0.0],
            direction: Direction::In,
        };
        let start = apply(&ImageFx::from_active(&[active(effect, 0.0)]), CENTER, MID);
        assert!(start.iter().all(|c| (*c - 0.5).abs() < 1e-6), "{start:?}");
        let end = apply(&ImageFx::from_active(&[active(effect, 1.0)]), CENTER, MID);
        assert!(end.iter().all(|c| *c < 1e-6), "{end:?}");
    }

    #[test]
    fn a_fade_out_starts_on_the_fade_colour_and_clears() {
        let effect = Effect::Fade {
            color: [1.0, 1.0, 1.0],
            direction: Direction::Out,
        };
        let start = apply(&ImageFx::from_active(&[active(effect, 0.0)]), CENTER, MID);
        assert!(start.iter().all(|c| (*c - 1.0).abs() < 1e-6), "{start:?}");
        let end = apply(&ImageFx::from_active(&[active(effect, 1.0)]), CENTER, MID);
        assert!(end.iter().all(|c| (*c - 0.5).abs() < 1e-6), "{end:?}");
    }

    #[test]
    fn a_vignette_darkens_the_corner_and_spares_the_centre() {
        let effect = Effect::Vignette {
            amount: 1.0,
            radius: 0.4,
            softness: 0.3,
        };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        let middle = apply(&fx, CENTER, MID);
        let corner = apply(&fx, [0.0, 0.0], MID);
        assert!((middle[0] - 0.5).abs() < 1e-3, "{middle:?}");
        assert!(corner[0] < 0.2, "{corner:?}");
    }

    #[test]
    fn a_light_leak_only_brightens() {
        let effect = Effect::LightLeak {
            color: [1.0, 0.5, 0.0],
            angle: 0.0,
            softness: 0.5,
            drift: 0.0,
        };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        for uv in [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]] {
            let out = apply(&fx, uv, MID);
            assert!(
                out.iter().zip(MID).all(|(o, m)| *o >= m - 1e-6),
                "{uv:?} -> {out:?}"
            );
        }
    }

    #[test]
    fn grain_moves_pixels_but_stays_in_range() {
        let effect = Effect::Grain {
            amount: 0.5,
            size: 1.0,
        };
        let fx = ImageFx::from_active(&[active(effect, 1.0)]);
        let a = apply(&fx, [0.11, 0.42], MID);
        let b = apply(&fx, [0.83, 0.17], MID);
        assert!(a != b, "grain should differ per pixel");
        assert!(a.iter().chain(b.iter()).all(|c| (0.0..=1.0).contains(c)));
    }

    #[test]
    fn strengths_from_two_clips_add_up_and_clamp() {
        let v = Effect::Vignette {
            amount: 0.8,
            radius: 0.5,
            softness: 0.5,
        };
        let fx = ImageFx::from_active(&[active(v, 1.0), active(v, 1.0)]);
        assert!(
            (fx.vignette_amount - 1.0).abs() < 1e-6,
            "{}",
            fx.vignette_amount
        );
    }

    #[test]
    fn splat_space_effects_are_ignored_here() {
        let fx = ImageFx::from_active(&[active(
            Effect::default_for("Dissolve").expect("catalogue"),
            1.0,
        )]);
        assert!(fx.is_default());
    }

    #[test]
    fn glitch_and_split_reach_the_uniform_in_pixels() {
        let fx = ImageFx::from_active(&[
            active(
                Effect::RgbSplit {
                    offset: 6.0,
                    angle: 0.25,
                },
                1.0,
            ),
            active(
                Effect::BlockGlitch {
                    block: 20.0,
                    jitter: 0.2,
                    chance: 0.5,
                },
                1.0,
            ),
        ]);
        let u = fx.uniform();
        assert!((u.glitch[0] - 6.0).abs() < 1e-6);
        assert!((u.glitch[1] - 0.25).abs() < 1e-6);
        assert!((u.glitch[2] - 20.0).abs() < 1e-6);
        assert!((u.glitch[3] - 0.2).abs() < 1e-6);
        assert!((u.glitch2[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn hashes_are_stable_and_spread_out() {
        assert!((hash2(0.3, 0.7) - hash2(0.3, 0.7)).abs() < 1e-9);
        let values: Vec<f32> = (0..64).map(|i| hash2(i as f32 * 0.13, 0.4)).collect();
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.2, "hash is lopsided: {mean}");
    }
}
