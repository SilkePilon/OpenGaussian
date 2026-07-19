//! Splat export formats.
//!
//! Every writer here consumes [`SplatBuffers`], the CPU-side splat
//! representation read back from a training session or a checkpoint.

pub mod gltf;
pub mod sog;
mod sog_math;
pub mod spz;

/// Splat attributes in brush's training parameterization.
///
/// `scales` are log-domain, `alphas` are logits, and `colors` are the DC
/// spherical-harmonic coefficients rather than RGB. Writers are responsible
/// for decoding these into whatever their format expects.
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

/// Number of higher-order SH coefficients per colour channel, excluding DC.
pub(crate) fn dim_for_degree(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        3 => 15,
        _ => 0,
    }
}

pub(crate) fn to_u8(x: f32) -> u8 {
    x.round().clamp(0.0, 255.0) as u8
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
