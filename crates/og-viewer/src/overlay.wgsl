struct Uniforms {
    view_proj: mat4x4<f32>,
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec3<f32>,
}

struct ThickIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) other: vec3<f32>,
    @location(3) side: f32,
}

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.position = uniforms.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@vertex
fn vs_thick(in: ThickIn) -> VsOut {
    var out: VsOut;
    let here = uniforms.view_proj * vec4<f32>(in.pos, 1.0);
    let there = uniforms.view_proj * vec4<f32>(in.other, 1.0);

    let resolution = max(uniforms.params.xy, vec2<f32>(1.0, 1.0));
    let screen_here = here.xy / max(abs(here.w), 1e-6) * resolution;
    let screen_there = there.xy / max(abs(there.w), 1e-6) * resolution;

    var direction = screen_there - screen_here;
    if (length(direction) < 1e-6) {
        direction = vec2<f32>(1.0, 0.0);
    }
    direction = normalize(direction);
    let normal = vec2<f32>(-direction.y, direction.x);

    let offset = normal * uniforms.params.z / resolution * in.side * abs(here.w);
    out.position = vec4<f32>(here.xy + offset, here.z, here.w);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
