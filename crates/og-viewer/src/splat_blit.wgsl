struct Uniforms {
    img_width: u32,
    img_height: u32,
    pad: vec2<u32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    white_balance: vec4<f32>,
    background: vec4<f32>,
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> image_data: array<f32>;

const LUMA_709 = vec3<f32>(0.2126, 0.7152, 0.0722);
const CONTRAST_PIVOT: f32 = 0.18;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    out.position = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 1.0 - y);
    return out;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let c = max(x, vec3<f32>(0.0));
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let pixel_x = u32(in.uv.x * f32(uniforms.img_width));
    let pixel_y = u32(in.uv.y * f32(uniforms.img_height));

    if (pixel_x >= uniforms.img_width || pixel_y >= uniforms.img_height) {
        return uniforms.background;
    }

    let base = (pixel_y * uniforms.img_width + pixel_x) * 4u;
    let alpha = image_data[base + 3u];
    let premultiplied = vec3<f32>(image_data[base], image_data[base + 1u], image_data[base + 2u]);

    var rgb = select(vec3<f32>(0.0), premultiplied / max(alpha, 1e-6), alpha > 1e-6);

    rgb = rgb * uniforms.params.x;
    rgb = rgb * uniforms.white_balance.xyz;
    rgb = rgb + uniforms.lift.xyz * (vec3<f32>(1.0) - rgb);
    rgb = pow(max(rgb, vec3<f32>(0.0)), uniforms.gamma.xyz);
    rgb = rgb * uniforms.gain.xyz;
    rgb = (rgb - CONTRAST_PIVOT) * uniforms.params.y + CONTRAST_PIVOT;

    let luma = dot(rgb, LUMA_709);
    rgb = mix(vec3<f32>(luma), rgb, uniforms.params.z);

    if (uniforms.params.w > 0.5) {
        rgb = aces(rgb);
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    let inv = 1.0 - alpha;
    return vec4<f32>(
        rgb * alpha + uniforms.background.rgb * inv,
        alpha + uniforms.background.a * inv,
    );
}
