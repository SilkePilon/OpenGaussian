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
    // Image effects, matching ImageFxUniform field for field.
    flash: vec4<f32>,        // flash colour rgb, amount in w
    leak: vec4<f32>,         // leak colour rgb, amount in w
    leak_params: vec4<f32>,  // angle, softness, drift phase, grain amount
    vignette: vec4<f32>,     // amount, radius, softness, grain size
    glitch: vec4<f32>,       // split offset px, split angle, block size px, block jitter
    glitch2: vec4<f32>,      // block chance, time seconds, unused, unused
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> image_data: array<f32>;

const LUMA_709 = vec3<f32>(0.2126, 0.7152, 0.0722);
const CONTRAST_PIVOT: f32 = 0.18;
const TAU: f32 = 6.2831853;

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

fn hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.545);
}

/// Reads one texel, clamping to the edge so a warped coordinate cannot fall off
/// the image.
fn fetch(px: vec2<i32>) -> vec4<f32> {
    let x = u32(clamp(px.x, 0, i32(uniforms.img_width) - 1));
    let y = u32(clamp(px.y, 0, i32(uniforms.img_height) - 1));
    let base = (y * uniforms.img_width + x) * 4u;
    return vec4<f32>(
        image_data[base],
        image_data[base + 1u],
        image_data[base + 2u],
        image_data[base + 3u],
    );
}

fn unpremultiply(texel: vec4<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), texel.rgb / max(texel.a, 1e-6), texel.a > 1e-6);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(f32(uniforms.img_width), f32(uniforms.img_height));
    var px = vec2<i32>(in.uv * size);

    if (px.x < 0 || px.y < 0 || px.x >= i32(uniforms.img_width) || px.y >= i32(uniforms.img_height)) {
        return uniforms.background;
    }

    // 1. block glitch — whole rows of blocks tear sideways
    let block = max(uniforms.glitch.z, 1.0);
    let row = floor(f32(px.y) / block);
    let beat = floor(uniforms.glitch2.y * 12.0);
    if (uniforms.glitch2.x > 0.0 && hash2(vec2<f32>(row, beat)) < uniforms.glitch2.x) {
        let shift = (hash2(vec2<f32>(beat, row)) - 0.5) * uniforms.glitch.w * size.x;
        px.x = px.x + i32(shift);
    }

    // 2. rgb split — the channels are read from either side of the pixel
    let angle = uniforms.glitch.y * TAU;
    let offset = uniforms.glitch.x * vec2<f32>(cos(angle), sin(angle));
    let center = fetch(px);
    let plus = fetch(px + vec2<i32>(offset));
    let minus = fetch(px - vec2<i32>(offset));
    let alpha = center.a;
    var rgb = vec3<f32>(
        unpremultiply(plus).r,
        unpremultiply(center).g,
        unpremultiply(minus).b,
    );

    // grading, unchanged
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

    // The image effects work on the finished picture, so the background is
    // composited first: a fade has to take the backdrop with it.
    let inv = 1.0 - alpha;
    let out_alpha = alpha + uniforms.background.a * inv;
    rgb = rgb * alpha + uniforms.background.rgb * inv;

    // 3. light leak
    if (uniforms.leak.w > 0.0) {
        let a = uniforms.leak_params.x * TAU;
        let d = (in.uv.x - 0.5) * cos(a) + (in.uv.y - 0.5) * sin(a) + sin(uniforms.leak_params.z) * 0.25;
        let band = pow(1.0 - min(abs(d) / max(uniforms.leak_params.y, 1e-3), 1.0), 2.0);
        rgb = rgb + uniforms.leak.rgb * band * uniforms.leak.w;
    }

    // 4. vignette
    if (uniforms.vignette.x > 0.0) {
        let d = length(in.uv - vec2<f32>(0.5)) * 1.4142136;
        let t = clamp((d - max(uniforms.vignette.y, 1e-3)) / max(uniforms.vignette.z, 1e-3), 0.0, 1.0);
        rgb = rgb * (1.0 - t * t * uniforms.vignette.x);
    }

    // 5. grain
    if (uniforms.leak_params.w > 0.0) {
        let scale = max(uniforms.vignette.w, 1e-3);
        let n = hash2(in.uv / scale) - 0.5;
        rgb = rgb + n * uniforms.leak_params.w * 0.5;
    }

    // 6. flash
    rgb = mix(rgb, uniforms.flash.rgb, uniforms.flash.w);
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(rgb, out_alpha);
}
