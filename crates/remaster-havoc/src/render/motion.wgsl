// Single-pass DLSS input preparation at render resolution:
// 1. `@location(0)` converts gamma-encoded HDR scene radiance into linear HDR
//    (the exact color space NVIDIA DLSS IsHDR + AutoExposure expects).
// 2. `@location(1)` computes jitter-free screen-space pixel motion vectors
//    (`prev_px - curr_px`, matching NGX MVLowRes + MVScale = (1, 1)).

struct MotionUniform {
    // Inverse of the CURRENT frame's JITTERED view_proj (recovers exact world position
    // for the jittered depth sample at this pixel center).
    curr_jittered_inv_vp: mat4x4<f32>,
    // Unjittered CURRENT view_proj (cancels sub-pixel jitter cleanly).
    curr_unjittered_vp: mat4x4<f32>,
    // Unjittered PREVIOUS view_proj (projects the same world point into previous frame).
    prev_unjittered_vp: mat4x4<f32>,
    // xy = render dimensions (w, h), zw = (1/w, 1/h)
    dims: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MotionUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) linear_hdr: vec4<f32>,
    @location(1) motion_px: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = f32((idx & 1u) << 2u) - 1.0;
    let y = f32((idx & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn clip_to_uv(c: vec4<f32>) -> vec2<f32> {
    let ndc = c.xy / max(c.w, 1e-6);
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

@fragment
fn fs_prep(in: VsOut) -> FsOut {
    let max_px = vec2<i32>(u.dims.xy) - vec2<i32>(1, 1);
    let px = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0, 0), max_px);

    // 1. Gamma-HDR -> Linear-HDR (exact inverse of post.wgsl `to_linear`)
    let raw = max(textureLoad(scene_hdr, px, 0).rgb, vec3<f32>(0.0));
    let linear_rgb = pow(raw, vec3<f32>(2.2));

    // 2. Unjittered camera-reprojection motion vector in render pixels (`prev_px - curr_px`)
    let d = textureLoad(scene_depth, px, 0);
    let uv_center = (vec2<f32>(px) + vec2<f32>(0.5)) * u.dims.zw;
    let ndc = vec2<f32>(uv_center.x * 2.0 - 1.0, 1.0 - uv_center.y * 2.0);

    // For reverse-Z sky pixels (d == 0), reproject a distant point along the view ray
    // so camera rotations still produce exact sky motion vectors instead of smearing.
    let sample_d = max(d, 0.0001);
    let h_world = u.curr_jittered_inv_vp * vec4<f32>(ndc, sample_d, 1.0);
    var mv_px = vec2<f32>(0.0);
    if (abs(h_world.w) > 1e-6) {
        let world = h_world.xyz / h_world.w;
        let curr_c = u.curr_unjittered_vp * vec4<f32>(world, 1.0);
        let prev_c = u.prev_unjittered_vp * vec4<f32>(world, 1.0);
        if (curr_c.w > 1e-5 && prev_c.w > 1e-5) {
            let curr_uv = clip_to_uv(curr_c);
            let prev_uv = clip_to_uv(prev_c);
            mv_px = (prev_uv - curr_uv) * u.dims.xy;
        }
    }

    var out: FsOut;
    out.linear_hdr = vec4<f32>(linear_rgb, 1.0);
    out.motion_px = mv_px;
    return out;
}
