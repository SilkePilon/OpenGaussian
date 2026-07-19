//! Splat-space effects: the ones that bend the gaussians themselves.
//!
//! Each effect answers three questions per splat — how visible is it, where has
//! it moved, and how much bigger or smaller is it. The scalar functions here are
//! the reference; [`apply_splat_effects`] runs the same maths as elementwise
//! tensor ops over all splats at once. Splats are only ever made transparent,
//! never removed, so the tensor shapes stay put and nothing has to be resorted.
//!
//! Distances are normalised by the scene radius, so an effect looks the same on
//! a tabletop scan and on a building.

use brush_render::Splats;
use burn::Tensor;
use burn::tensor::{TensorData, activation::sigmoid, s};

use crate::effects::{Active, Axis, Direction, Effect, Origin, Shape};

/// Where the scene sits, so an effect can size itself to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatContext {
    pub center: [f32; 3],
    pub radius: f32,
    pub camera_pos: [f32; 3],
}

impl Default for SplatContext {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 1.0,
            camera_pos: [0.0, 0.0, 1.0],
        }
    }
}

impl SplatContext {
    fn radius(&self) -> f32 {
        self.radius.max(1e-4)
    }

    fn origin(&self, origin: Origin) -> [f32; 3] {
        match origin {
            Origin::Center => self.center,
            Origin::Camera => self.camera_pos,
            Origin::Custom(p) => p,
        }
    }
}

const TAU: f32 = std::f32::consts::TAU;
/// Log-space room between "invisibly small" and full size.
const SCALE_RANGE: f32 = 6.0;
/// Per-channel frequencies for the noise field, so the three axes disagree.
const NOISE_K: [f32; 3] = [12.9898, 78.233, 37.719];

/// Cheap deterministic hash of a splat index, in 0..1.
pub fn hash1(index: u32) -> f32 {
    let v = ((index as f32) * 127.1).sin() * 43758.545;
    v - v.floor()
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// How much of the splat survives this effect, 0..1.
pub fn reveal_alpha(
    effect: &Effect,
    p: [f32; 3],
    index: u32,
    progress: f32,
    _time_s: f32,
    ctx: SplatContext,
) -> f32 {
    match *effect {
        Effect::Dissolve {
            shape,
            origin,
            direction,
            softness,
            noise,
        } => {
            let d = shape_distance(shape, sub(p, ctx.origin(origin)), ctx.radius());
            let front = progress * (1.0 + softness + noise);
            let offset = hash1(index) * noise;
            let e1 = front - offset;
            let e0 = e1 - softness;
            let vis = smoothstep(e0, e1, d);
            match direction {
                Direction::In => vis,
                Direction::Out => 1.0 - vis,
            }
        }
        Effect::CropSweep {
            axis,
            width,
            feather,
        } => {
            let a = sub(p, ctx.center)[axis.index()] / ctx.radius();
            let travel = 1.0 + width;
            let cut = -travel + progress * 2.0 * travel;
            smoothstep(cut, cut + feather.max(1e-6), a)
        }
        _ => 1.0,
    }
}

fn shape_distance(shape: Shape, diff: [f32; 3], radius: f32) -> f32 {
    match shape {
        Shape::Sphere => length(diff) / radius,
        Shape::Box => diff.iter().fold(0.0f32, |m, c| m.max(c.abs())) / radius,
        // A plane has a signed distance; remap it so 0..1 spans the scene the
        // same way the other shapes do.
        Shape::Plane => (diff[1] / radius + 1.0) * 0.5,
    }
}

/// Where this effect has moved the splat, in world units.
pub fn displacement(
    effect: &Effect,
    p: [f32; 3],
    index: u32,
    progress: f32,
    time_s: f32,
    ctx: SplatContext,
) -> [f32; 3] {
    match *effect {
        Effect::NoiseDisplace {
            amplitude,
            frequency,
            speed,
        } => {
            let scale = amplitude * ctx.radius() * progress;
            let i = index as f32 * frequency;
            let mut out = [0.0; 3];
            for (j, o) in out.iter_mut().enumerate() {
                *o = (i * NOISE_K[j] + time_s * speed).sin() * scale;
            }
            out
        }
        Effect::Wave {
            axis,
            amplitude,
            wavelength,
            speed,
        } => {
            let coord = sub(p, ctx.center)[axis.other().index()] / wavelength.max(1e-4);
            let swing =
                ((coord + time_s * speed) * TAU).sin() * amplitude * ctx.radius() * progress;
            let mut out = [0.0; 3];
            out[axis.index()] = swing;
            out
        }
        Effect::Explode { distance, falloff } => {
            let dir = sub(p, ctx.center);
            let len = length(dir);
            let unit = if len < 1e-6 {
                let h = hash1(index) * TAU;
                [h.cos(), h.sin(), 0.0]
            } else {
                [dir[0] / len, dir[1] / len, dir[2] / len]
            };
            let reach = distance
                * ctx.radius()
                * progress
                * (1.0 - falloff * (len / ctx.radius())).max(0.0);
            [unit[0] * reach, unit[1] * reach, unit[2] * reach]
        }
        _ => [0.0; 3],
    }
}

/// How much this effect grows or shrinks the splat, in log space.
pub fn scale_delta(
    effect: &Effect,
    _p: [f32; 3],
    index: u32,
    progress: f32,
    _time_s: f32,
    _ctx: SplatContext,
) -> f32 {
    match *effect {
        Effect::ScaleBuild { spread, delay } => {
            let delay = delay.clamp(0.0, 0.95);
            let t = ((progress - hash1(index) * delay) / (1.0 - delay)).clamp(0.0, 1.0);
            (t - 1.0) * SCALE_RANGE * spread
        }
        Effect::PointCloud { size, .. } => -progress * SCALE_RANGE * (1.0 - size.clamp(0.0, 1.0)),
        Effect::Explode { falloff, .. } => -progress * falloff * 2.0,
        _ => 0.0,
    }
}

/// How much brighter this effect makes a splat, as a multiplier on opacity.
pub fn opacity_gain(effect: &Effect, progress: f32) -> f32 {
    match *effect {
        Effect::PointCloud { opacity_boost, .. } => 1.0 + progress * opacity_boost,
        _ => 1.0,
    }
}

fn tensor_hash(x: Tensor<2>) -> Tensor<2> {
    let v = x.mul_scalar(127.1).sin().mul_scalar(43758.545);
    v.clone().sub(v.floor())
}

fn tensor_smoothstep(x: Tensor<2>, edge0: Tensor<2>, width: f32) -> Tensor<2> {
    if width.abs() < 1e-6 {
        return x.greater_equal(edge0).float();
    }
    let t = x.sub(edge0).div_scalar(width).clamp(0.0, 1.0);
    let inner = t.clone().mul_scalar(-2.0).add_scalar(3.0);
    t.clone().mul(t).mul(inner)
}

fn column(means: Tensor<2>, axis: Axis) -> Tensor<2> {
    let i = axis.index();
    means.slice(s![.., i..i + 1])
}

fn broadcast_point(p: [f32; 3], device: &burn::tensor::Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(p.to_vec(), [1, 3]), device)
}

/// Runs every splat-space effect in `active` over `splats`, in the order given.
/// Returns an untouched clone when there is nothing to do, so a project with no
/// effects costs nothing.
pub fn apply_splat_effects(splats: &Splats, active: &[Active], ctx: SplatContext) -> Splats {
    let running: Vec<&Active> = active
        .iter()
        .filter(|a| a.effect.is_splat_space())
        .collect();
    let mut out = splats.clone();
    if running.is_empty() {
        return out;
    }

    let device = splats.device();
    let n = splats.num_splats() as usize;
    if n == 0 {
        return out;
    }
    let radius = ctx.radius();
    let index: Tensor<2> = Tensor::from_data(
        TensorData::new((0..n).map(|i| i as f32).collect::<Vec<f32>>(), [n, 1]),
        &device,
    );

    for a in running {
        let progress = a.progress.clamp(0.0, 1.0);
        let time_s = a.time_s;
        let transforms = out.transforms.val();
        let means = transforms.clone().slice(s![.., 0..3]);

        let mut alpha: Option<Tensor<2>> = None;
        let mut displace: Option<Tensor<2>> = None;
        let mut delta: Option<Tensor<2>> = None;

        match a.effect {
            Effect::Dissolve {
                shape,
                origin,
                direction,
                softness,
                noise,
            } => {
                let diff = means
                    .clone()
                    .sub(broadcast_point(ctx.origin(origin), &device));
                let d = match shape {
                    Shape::Sphere => diff.clone().mul(diff).sum_dim(1).sqrt().div_scalar(radius),
                    Shape::Box => diff.abs().max_dim(1).div_scalar(radius),
                    Shape::Plane => column(diff, Axis::Y)
                        .div_scalar(radius)
                        .add_scalar(1.0)
                        .mul_scalar(0.5),
                };
                let front = progress * (1.0 + softness + noise);
                let offset = tensor_hash(index.clone()).mul_scalar(noise);
                let e1 = offset.neg().add_scalar(front);
                let e0 = e1.sub_scalar(softness);
                let vis = tensor_smoothstep(d, e0, softness);
                alpha = Some(match direction {
                    Direction::In => vis,
                    Direction::Out => vis.neg().add_scalar(1.0),
                });
            }
            Effect::CropSweep {
                axis,
                width,
                feather,
            } => {
                let coord = column(
                    means.clone().sub(broadcast_point(ctx.center, &device)),
                    axis,
                )
                .div_scalar(radius);
                let travel = 1.0 + width;
                let cut = -travel + progress * 2.0 * travel;
                let feather = feather.max(1e-6);
                let edge0: Tensor<2> = coord.clone().zeros_like().add_scalar(cut);
                alpha = Some(tensor_smoothstep(coord, edge0, feather));
            }
            Effect::ScaleBuild { spread, delay } => {
                let delay = delay.clamp(0.0, 0.95);
                let t = tensor_hash(index.clone())
                    .mul_scalar(delay)
                    .neg()
                    .add_scalar(progress)
                    .div_scalar(1.0 - delay)
                    .clamp(0.0, 1.0);
                delta = Some(t.sub_scalar(1.0).mul_scalar(SCALE_RANGE * spread));
            }
            Effect::PointCloud { size, .. } => {
                let shrink = -progress * SCALE_RANGE * (1.0 - size.clamp(0.0, 1.0));
                delta = Some(index.clone().zeros_like().add_scalar(shrink));
                let gain = opacity_gain(&a.effect, progress);
                alpha = Some(index.clone().zeros_like().add_scalar(gain));
            }
            Effect::NoiseDisplace {
                amplitude,
                frequency,
                speed,
            } => {
                let scale = amplitude * radius * progress;
                let base = index.clone().mul_scalar(frequency);
                let channels: Vec<Tensor<2>> = (0..3)
                    .map(|j| {
                        base.clone()
                            .mul_scalar(NOISE_K[j])
                            .add_scalar(time_s * speed)
                            .sin()
                            .mul_scalar(scale)
                    })
                    .collect();
                displace = Some(Tensor::cat(channels, 1));
            }
            Effect::Wave {
                axis,
                amplitude,
                wavelength,
                speed,
            } => {
                let coord = column(
                    means.clone().sub(broadcast_point(ctx.center, &device)),
                    axis.other(),
                )
                .div_scalar(wavelength.max(1e-4));
                let swing = coord
                    .add_scalar(time_s * speed)
                    .mul_scalar(TAU)
                    .sin()
                    .mul_scalar(amplitude * radius * progress);
                let zero = swing.clone().zeros_like();
                let channels: Vec<Tensor<2>> = (0..3)
                    .map(|j| {
                        if j == axis.index() {
                            swing.clone()
                        } else {
                            zero.clone()
                        }
                    })
                    .collect();
                displace = Some(Tensor::cat(channels, 1));
            }
            Effect::Explode { distance, falloff } => {
                let dir = means.clone().sub(broadcast_point(ctx.center, &device));
                let len = dir.clone().mul(dir.clone()).sum_dim(1).sqrt();
                let unit = dir.div(len.clone().clamp_min(1e-6));
                let reach = len
                    .div_scalar(radius)
                    .mul_scalar(-falloff)
                    .add_scalar(1.0)
                    .clamp_min(0.0)
                    .mul_scalar(distance * radius * progress);
                displace = Some(unit.mul(reach));
                delta = Some(
                    index
                        .clone()
                        .zeros_like()
                        .add_scalar(-progress * falloff * 2.0),
                );
            }
            _ => {}
        }

        if let Some(d) = displace {
            let moved = means.clone().add(d);
            out.transforms = out.transforms.map(|t| t.slice_assign(s![.., 0..3], moved));
        }
        if let Some(d) = delta {
            let transforms = out.transforms.val();
            let scales = transforms.slice(s![.., 7..10]);
            let grown = scales.add(d.repeat_dim(1, 3));
            out.transforms = out.transforms.map(|t| t.slice_assign(s![.., 7..10], grown));
        }
        if let Some(m) = alpha {
            let m = m.reshape([n]);
            out.raw_opacities = out.raw_opacities.map(|raw| scale_opacity(raw, m.clone()));
        }
    }

    out
}

/// Multiplies opacity by `m`, staying in logit space the way brush's own
/// `fold_min_scale` does so the value can never blow up.
fn scale_opacity(raw: Tensor<1>, m: Tensor<1>) -> Tensor<1> {
    let opac = sigmoid(raw).mul(m).clamp(1e-6, 1.0 - 1e-6);
    opac.clone().div(opac.neg().add_scalar(1.0)).log()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Axis, Direction, Effect, Origin, Shape};

    const CTX: SplatContext = SplatContext {
        center: [0.0, 0.0, 0.0],
        radius: 1.0,
        camera_pos: [0.0, 0.0, 4.0],
    };

    fn dissolve(direction: Direction) -> Effect {
        Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction,
            softness: 0.0,
            noise: 0.0,
        }
    }

    /// The end at which an effect leaves the scene exactly as it found it.
    fn neutral_end(effect: &Effect) -> f32 {
        match effect {
            Effect::ScaleBuild { .. } => 1.0,
            _ => 0.0,
        }
    }

    #[test]
    fn every_effect_leaves_the_scene_untouched_at_one_end() {
        let point = [0.3, -0.2, 0.6];
        for effect in Effect::CATALOGUE.into_iter().filter(Effect::is_splat_space) {
            let p = neutral_end(&effect);
            for index in [0, 7, 41] {
                assert!(
                    (reveal_alpha(&effect, point, index, p, 0.0, CTX) - 1.0).abs() < 1e-6,
                    "{} hid a splat at progress {p}",
                    effect.name()
                );
                let d = displacement(&effect, point, index, p, 0.0, CTX);
                assert!(
                    d.iter().all(|v| v.abs() < 1e-6),
                    "{} moved a splat: {d:?}",
                    effect.name()
                );
                let s = scale_delta(&effect, point, index, p, 0.0, CTX);
                assert!(s.abs() < 1e-6, "{} resized a splat: {s}", effect.name());
            }
        }
    }

    #[test]
    fn a_sphere_dissolve_in_clears_the_scene_from_the_middle() {
        let inner = [0.1, 0.0, 0.0];
        let outer = [0.95, 0.0, 0.0];
        let e = dissolve(Direction::In);
        assert!(
            reveal_alpha(&e, inner, 0, 0.5, 0.0, CTX) < 0.01,
            "the middle should go first"
        );
        assert!(
            reveal_alpha(&e, outer, 0, 0.5, 0.0, CTX) > 0.99,
            "the edge should still be there"
        );
        assert!(
            reveal_alpha(&e, outer, 0, 1.0, 0.0, CTX) < 0.01,
            "everything should be gone at the end"
        );
    }

    #[test]
    fn direction_out_is_the_mirror_of_direction_in() {
        let p = [0.5, 0.0, 0.0];
        let a = reveal_alpha(&dissolve(Direction::In), p, 0, 0.3, 0.0, CTX);
        let b = reveal_alpha(&dissolve(Direction::Out), p, 0, 0.3, 0.0, CTX);
        assert!((a + b - 1.0).abs() < 1e-6, "{a} and {b} should complement");
    }

    #[test]
    fn a_box_dissolve_measures_the_widest_axis() {
        let e = Effect::Dissolve {
            shape: Shape::Box,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.0,
            noise: 0.0,
        };
        // Inside the box at half progress, on the sphere's shell but not the box's.
        assert!(reveal_alpha(&e, [0.4, 0.4, 0.0], 0, 0.5, 0.0, CTX) < 0.01);
        assert!(reveal_alpha(&e, [0.6, 0.0, 0.0], 0, 0.5, 0.0, CTX) > 0.99);
    }

    #[test]
    fn softness_gives_a_gradient_instead_of_a_hard_edge() {
        let soft = Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.5,
            noise: 0.0,
        };
        let a = reveal_alpha(&soft, [0.5, 0.0, 0.0], 0, 0.5, 0.0, CTX);
        assert!(a > 0.01 && a < 0.99, "expected a partial alpha, got {a}");
    }

    #[test]
    fn noise_gives_each_splat_its_own_moment_and_stays_stable() {
        let noisy = Effect::Dissolve {
            shape: Shape::Sphere,
            origin: Origin::Center,
            direction: Direction::In,
            softness: 0.1,
            noise: 1.0,
        };
        let p = [0.5, 0.0, 0.0];
        let alphas: Vec<f32> = (0..32)
            .map(|i| reveal_alpha(&noisy, p, i, 0.5, 0.0, CTX))
            .collect();
        assert!(
            alphas.iter().any(|a| (a - alphas[0]).abs() > 1e-3),
            "every splat dissolved together: {alphas:?}"
        );
        assert!(
            (alphas[3] - reveal_alpha(&noisy, p, 3, 0.5, 0.0, CTX)).abs() < 1e-9,
            "a splat must keep its own moment"
        );
    }

    #[test]
    fn a_crop_sweep_travels_along_its_axis() {
        let e = Effect::CropSweep {
            axis: Axis::Y,
            width: 0.2,
            feather: 0.05,
        };
        let low = [0.0, -0.9, 0.0];
        let high = [0.0, 0.9, 0.0];
        assert!(
            reveal_alpha(&e, low, 0, 0.5, 0.0, CTX) < reveal_alpha(&e, high, 0, 0.5, 0.0, CTX),
            "the cut should have passed the low end first"
        );
        assert!(
            reveal_alpha(&e, high, 0, 1.0, 0.0, CTX) < 0.01,
            "nothing should be left at the end"
        );
    }

    #[test]
    fn explode_pushes_outward_from_the_centre() {
        let e = Effect::Explode {
            distance: 1.0,
            falloff: 0.0,
        };
        let d = displacement(&e, [1.0, 0.0, 0.0], 0, 1.0, 0.0, CTX);
        assert!(
            d[0] > 0.5 && d[1].abs() < 1e-6 && d[2].abs() < 1e-6,
            "{d:?}"
        );
    }

    #[test]
    fn a_splat_on_the_centre_still_gets_a_direction() {
        let e = Effect::Explode {
            distance: 1.0,
            falloff: 0.0,
        };
        let d = displacement(&e, [0.0; 3], 5, 1.0, 0.0, CTX);
        assert!(length(d) > 0.5, "{d:?}");
    }

    #[test]
    fn a_wave_swings_both_ways_over_a_wavelength() {
        let e = Effect::Wave {
            axis: Axis::X,
            amplitude: 1.0,
            wavelength: 1.0,
            speed: 0.0,
        };
        let a = displacement(&e, [0.0, 0.25, 0.0], 0, 1.0, 0.0, CTX)[0];
        let b = displacement(&e, [0.0, 0.75, 0.0], 0, 1.0, 0.0, CTX)[0];
        assert!(
            a * b < 0.0,
            "half a wavelength apart should oppose: {a}, {b}"
        );
    }

    #[test]
    fn noise_displace_moves_with_time() {
        let e = Effect::NoiseDisplace {
            amplitude: 1.0,
            frequency: 1.0,
            speed: 1.0,
        };
        let a = displacement(&e, [0.2, 0.3, 0.4], 5, 1.0, 0.0, CTX);
        let b = displacement(&e, [0.2, 0.3, 0.4], 5, 1.0, 1.0, CTX);
        assert!(a != b, "the field should drift");
    }

    #[test]
    fn point_cloud_shrinks_and_scale_build_grows() {
        let shrink = Effect::PointCloud {
            size: 0.2,
            opacity_boost: 0.5,
        };
        assert!(scale_delta(&shrink, [0.0; 3], 0, 1.0, 0.0, CTX) < -0.5);
        assert!(opacity_gain(&shrink, 1.0) > 1.0);

        let build = Effect::ScaleBuild {
            spread: 1.0,
            delay: 0.0,
        };
        let early = scale_delta(&build, [0.0; 3], 0, 0.1, 0.0, CTX);
        let late = scale_delta(&build, [0.0; 3], 0, 0.9, 0.0, CTX);
        assert!(early < late && late < 0.0, "{early} then {late}");
    }

    #[test]
    fn effects_scale_with_the_scene() {
        let big = SplatContext {
            radius: 100.0,
            ..CTX
        };
        let e = Effect::Explode {
            distance: 1.0,
            falloff: 0.0,
        };
        let small_move = displacement(&e, [1.0, 0.0, 0.0], 0, 1.0, 0.0, CTX)[0];
        let big_move = displacement(&e, [100.0, 0.0, 0.0], 0, 1.0, 0.0, big)[0];
        assert!(
            (big_move / small_move - 100.0).abs() < 1e-3,
            "{small_move} vs {big_move}"
        );
    }

    #[test]
    fn hashes_are_stable_and_spread_out() {
        assert!((hash1(42) - hash1(42)).abs() < 1e-9);
        let values: Vec<f32> = (0..64).map(hash1).collect();
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.2, "hash is lopsided: {mean}");
    }
}
