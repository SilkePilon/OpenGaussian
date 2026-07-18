use brush_render::Splats;
use burn::tensor::{Tensor, TensorData};

pub const HIGHLIGHT_COLOR: [f32; 3] = [1.0, 0.6, 0.1];

const SH_C0: f32 = 0.282_094_79;

pub fn keep_rows(splats: &Splats, keep: &[i32]) -> Splats {
    let device = splats.device();
    let mut splats = splats.clone().bake_min_scale();
    let keep_tensor = Tensor::from_data(TensorData::new(keep.to_vec(), [keep.len()]), &device);
    splats.transforms = splats.transforms.map(|t| t.select(0, keep_tensor.clone()));
    splats.sh_coeffs = splats.sh_coeffs.map(|c| c.select(0, keep_tensor.clone()));
    splats.raw_opacities = splats
        .raw_opacities
        .map(|o| o.select(0, keep_tensor.clone()));
    splats
}

pub fn tint_rows(splats: &Splats, selected: &[bool], color: [f32; 3]) -> Splats {
    let n = splats.num_splats() as usize;
    assert_eq!(selected.len(), n, "selection mask length mismatch");
    let device = splats.device();
    let [_, coeffs, _] = splats.sh_coeffs.dims();

    let mask_data: Vec<f32> = selected.iter().map(|s| f32::from(u8::from(*s))).collect();
    let mask: Tensor<3> = Tensor::from_data(TensorData::new(mask_data, [n, 1, 1]), &device);
    let inv_mask = mask.clone().mul_scalar(-1.0).add_scalar(1.0);

    let mut desired = vec![0.0f32; coeffs * 3];
    for (ch, c) in color.iter().enumerate() {
        desired[ch] = (c - 0.5) / SH_C0;
    }
    let desired: Tensor<3> = Tensor::from_data(TensorData::new(desired, [1, coeffs, 3]), &device);

    let mut splats = splats.clone();
    splats.sh_coeffs = splats.sh_coeffs.map(|sh| sh * inv_mask + desired * mask);
    splats
}
