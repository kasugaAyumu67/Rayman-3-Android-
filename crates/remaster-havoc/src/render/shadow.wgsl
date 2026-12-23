// Characters and static world/foliage seen from the sun into shadow maps (depth only).
// Cut-out parts (leaves, canopies, wings, hair cards) test their texture's alpha and
// apply live breeze sway to wind-animated plants so dappled tree shadows move naturally.

struct Light {
    view_proj: mat4x4<f32>,
    // World pass packs: xy = steady wind dir * strength, z = elapsed time, w = wind active (1 or 0)
    params: vec4<f32>,
};

// The same material block as level.wgsl; texture & wind sway are read here.
struct Material {
    scroll: vec4<f32>,
    params: vec4<u32>,
    water: vec4<f32>,
    water2: vec4<f32>,
    wind: vec4<f32>,
};

struct MoverTransform {
    model: mat4x4<f32>,
    normal: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: Light;
@group(0) @binding(1) var<storage, read> movers: array<MoverTransform>;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var tex0: texture_2d<f32>;
@group(1) @binding(2) var samp0: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) wind: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) alpha: f32,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_shadow(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
    var pos = v.position;
    if (inst > 0u) {
        pos = (movers[inst].model * vec4<f32>(pos, 1.0)).xyz;
    }
    // Smooth wind-aligned sway on overhead tree canopies & foliage casting dappled sun shadows
    // (matches `level.wgsl::wind_offset` without per-card seed shear or phase-whip).
    if (light.params.w > 0.5 && material.wind.x > 0.0 && v.wind.x > 0.001) {
        let t = light.params.z;
        let wxy = light.params.xy;
        let strength = length(wxy);
        let dir = select(vec2<f32>(1.0, 0.0), wxy / strength, strength > 1e-4);
        let swell = 0.92 + 0.30 * sin(pos.x * 0.075 + pos.y * 0.055 - t * 0.90);
        let bend_t = pow(clamp(v.wind.x, 0.0, 1.0), 1.65);
        let lever = min(abs(v.wind.y), 5.8);
        let theta = min(strength * swell * material.wind.x * 0.44 * bend_t, 0.70);
        pos += vec3<f32>(
            dir * (lever * sin(theta)),
            select(lever, -lever, v.wind.y < 0.0) * (cos(theta) - 1.0),
        );
    }
    var out: VertexOut;
    out.clip = light.view_proj * vec4<f32>(pos, 1.0);
    out.alpha = v.color.a;
    out.uv = v.uv0;
    return out;
}

@fragment
fn fs_cutout(in: VertexOut) {
    let a = in.alpha * textureSample(tex0, samp0, in.uv).a;
    if (a < 0.42) {
        discard;
    }
}
