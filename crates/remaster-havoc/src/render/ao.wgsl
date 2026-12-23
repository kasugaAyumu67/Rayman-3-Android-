// Screen-space ambient occlusion, screen-space contact shadows, 1-bounce SSGI,
// and glossy floor SSR over a shared half-resolution Normal + R32Float Depth
// G-buffer (`fs_half_gbuf`):
// 0. `fs_half_gbuf`: reconstructs world normals ONCE at half resolution and
//    exports single-sample R32Float depth (8× smaller than 4× MSAA depth).
// 1. `fs_ao_ssgi`: half-res 12-tap hemisphere SSAO + 8-step contact shadow march
//    + 8-tap 1-bounce diffuse SSGI using linear clip-space stepping.
// 1b/1c. `fs_ao_blur_h` / `fs_ao_blur_v`: separable 9-tap plane+normal
//    cross-bilateral filter at half-res (eliminates all IGN stipple &
//    checkerboarding while preserving razor-sharp shoe & ledge silhouettes).
// 2. `fs_ssr`: half-res upward-floor-gated glossy SSR + rain puddle reflections.
// 4. `fs_combined_composite`: unified full-res exact 4-tap joint bilateral
//    upsample (AO + SSGI) + 3×3 bilateral SSR composite.

struct AoUniform {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    // Exact infinite reverse-Z world-ray basis at d = 1:
    // world_pos(uv, d) = eye + (ray_tl + uv.x * ray_dx + uv.y * ray_dy) / d
    ray_tl: vec4<f32>,
    ray_dx: vec4<f32>,
    ray_dy: vec4<f32>,
    // xy: full screen size (px), zw: half-res target size (px)
    screen: vec4<f32>,
    // x: radius (world units), y: bias (world units), z: AO strength (0..1), w: fog fade end
    params: vec4<f32>,
    // xyz: unit vector TOWARD key sun light, w: contact shadow strength (0..1)
    sun_dir: vec4<f32>,
    // x: ssr strength (0..1), y: nearest water Z, z: 1 if water Z valid, w: elapsed time
    ssr: vec4<f32>,
};

struct RainInfo {
    rect: vec4<f32>,
    params: vec4<f32>,
};

// Group 0 (`depth_layout` uses bindings 0, 1; `half_gbuf_layout` uses bindings 0, 2, 3, 4, 5)
@group(0) @binding(0) var<uniform> ao: AoUniform;
@group(0) @binding(1) var scene_depth: texture_depth_multisampled_2d;
@group(0) @binding(2) var<uniform> rain_info: RainInfo;
@group(0) @binding(3) var rain_map: texture_2d<f32>;
@group(0) @binding(4) var half_depth: texture_2d<f32>;
@group(0) @binding(5) var half_normal: texture_2d<f32>;

// Group 1 auxiliary bindings:
// - `fs_ssgi` / `fs_ssr`: binding 0 = opaque_resolved, binding 1 = linear_clamp
// - `fs_combined_composite`: binding 0 = ao_view, binding 1 = linear_clamp,
//   binding 2 = gi_view, binding 3 = ssr_view, binding 4 = half_depth
@group(1) @binding(0) var aux_tex: texture_2d<f32>;
@group(1) @binding(1) var linear_clamp: sampler;
@group(1) @binding(2) var gi_tex: texture_2d<f32>;
@group(1) @binding(3) var ssr_tex: texture_2d<f32>;
@group(1) @binding(4) var comp_half_depth: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct HalfGbufOut {
    @location(0) normal: vec4<f32>,
    @location(1) depth: f32,
    @location(2) color: vec4<f32>,
};

struct AoSsgiOut {
    @location(0) ao: f32,
    @location(1) gi: vec4<f32>,
};

// Precomputed golden-angle hemisphere directions (cos*xy*r_mul, sin*xy*r_mul, z*r_mul, is_wide).
// Rotating the tangent basis once per pixel by `rot` eliminates 24 trig + 18 sqrt calls per pixel.
const SSAO_DIRS = array<vec4<f32>, 12>(
    vec4<f32>( 0.113618,  0.000000,  0.149329, 0.0),
    vec4<f32>(-0.290003,  0.265666,  0.516909, 1.0),
    vec4<f32>( 0.020633, -0.235106,  0.223438, 0.0),
    vec4<f32>( 0.497069,  0.648338,  0.773438, 1.0),
    vec4<f32>(-0.336811, -0.059577,  0.243003, 0.0),
    vec4<f32>( 0.998993, -0.635478,  0.841164, 1.0),
    vec4<f32>(-0.113700,  0.422959,  0.233743, 0.0),
    vec4<f32>(-0.698767, -1.345433,  0.809111, 1.0),
    vec4<f32>( 0.492795,  0.179968,  0.204057, 0.0),
    vec4<f32>(-1.678633,  0.692916,  0.706352, 1.0),
    vec4<f32>( 0.255109, -0.545153,  0.158175, 0.0),
    vec4<f32>( 0.623549,  1.987970,  0.547529, 1.0),
);

const SSGI_DIRS = array<vec4<f32>, 8>(
    vec4<f32>( 0.817210,  0.000000,  1.187358,  1.441406),
    vec4<f32>(-0.862710,  0.790313,  1.331708,  1.772656),
    vec4<f32>( 0.156344, -1.781457,  1.652862,  2.435156),
    vec4<f32>( 1.659165,  2.164086,  2.078774,  3.428906),
    vec4<f32>(-3.958651, -0.700229,  2.537397,  4.753906),
    vec4<f32>( 4.798892, -3.052663,  2.956685,  6.410156),
    vec4<f32>(-2.008589,  7.471858,  3.264589,  8.397656),
    vec4<f32>(-4.685765, -9.022151,  3.389063, 10.716406),
);

fn decode_half_color(e: vec3<f32>) -> vec3<f32> {
    return e / max(vec3<f32>(1.0) - e, vec3<f32>(0.05));
}

@vertex
fn vs_full(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = f32((idx & 1u) << 2u) - 1.0;
    let y = f32((idx & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn depth_at(px: vec2<i32>) -> f32 {
    let max_px = vec2<i32>(ao.screen.xy) - vec2<i32>(1, 1);
    let c = clamp(px, vec2<i32>(0, 0), max_px);
    return textureLoad(scene_depth, c, 0);
}

fn half_depth_at(hpx: vec2<i32>) -> f32 {
    let max_px = vec2<i32>(ao.screen.zw) - vec2<i32>(1, 1);
    let c = clamp(hpx, vec2<i32>(0, 0), max_px);
    return textureLoad(half_depth, c, 0).r;
}

fn half_depth_uv(uv: vec2<f32>) -> f32 {
    return half_depth_at(vec2<i32>(uv * ao.screen.zw));
}

fn world_ray(uv: vec2<f32>) -> vec3<f32> {
    return ao.ray_tl.xyz + uv.x * ao.ray_dx.xyz + uv.y * ao.ray_dy.xyz;
}

fn world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    return ao.eye.xyz + world_ray(uv) / depth;
}

fn reconstruct_normal(px: vec2<i32>, p: vec3<f32>, d: f32) -> vec3<f32> {
    let step = 2;
    let px_l = px - vec2<i32>(step, 0);
    let px_r = px + vec2<i32>(step, 0);
    let px_u = px - vec2<i32>(0, step);
    let px_d = px + vec2<i32>(0, step);
    let dl = depth_at(px_l);
    let dr = depth_at(px_r);
    let du = depth_at(px_u);
    let dd = depth_at(px_d);

    let inv = 1.0 / ao.screen.xy;
    var dx = vec3<f32>(1.0, 0.0, 0.0);
    if (abs(dr - d) < abs(dl - d) && dr > 0.0) {
        dx = world_pos((vec2<f32>(px_r) + 0.5) * inv, dr) - p;
    } else if (dl > 0.0) {
        dx = p - world_pos((vec2<f32>(px_l) + 0.5) * inv, dl);
    }

    var dy = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(dd - d) < abs(du - d) && dd > 0.0) {
        dy = world_pos((vec2<f32>(px_d) + 0.5) * inv, dd) - p;
    } else if (du > 0.0) {
        dy = p - world_pos((vec2<f32>(px_u) + 0.5) * inv, du);
    }

    var n = cross(dx, dy);
    let len = length(n);
    if (len < 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / len;
    if (dot(n, ao.eye.xyz - p) < 0.0) {
        n = -n;
    }
    return n;
}

fn ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn load_half_normal(hpx: vec2<i32>) -> vec3<f32> {
    return normalize(textureLoad(half_normal, hpx, 0).xyz * 2.0 - vec3<f32>(1.0));
}

// ---- Pass 0: Shared Half-Res World Normal + Depth + L2-Hot Color Pre-Pass --
@fragment
fn fs_half_gbuf(in: VsOut) -> HalfGbufOut {
    let hpx = vec2<i32>(in.clip.xy);
    let full_px = min(hpx * 2, vec2<i32>(ao.screen.xy) - vec2<i32>(1, 1));
    let src_col = max(textureSampleLevel(aux_tex, linear_clamp, in.uv, 0.0).rgb, vec3<f32>(0.0));
    let enc_col = src_col / (vec3<f32>(1.0) + src_col);
    let d = depth_at(full_px);
    if (d <= 0.0) {
        return HalfGbufOut(vec4<f32>(0.5, 0.5, 1.0, 0.0), 0.0, vec4<f32>(enc_col, 1.0));
    }
    let uv_c = (vec2<f32>(full_px) + 0.5) / ao.screen.xy;
    let p = world_pos(uv_c, d);
    let n = reconstruct_normal(full_px, p, d);
    return HalfGbufOut(vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0), d, vec4<f32>(enc_col, 1.0));
}

// ---- Pass 1: Fused Half-Res SSAO + Contact Shadows + 1-Bounce Diffuse SSGI -
@fragment
fn fs_ao_ssgi(in: VsOut) -> AoSsgiOut {
    let hpx = vec2<i32>(in.clip.xy);
    let d = textureLoad(half_depth, hpx, 0).r;
    if (d <= 0.0) {
        return AoSsgiOut(1.0, vec4<f32>(0.0));
    }

    let full_px = min(hpx * 2, vec2<i32>(ao.screen.xy) - vec2<i32>(1, 1));
    let ray = world_ray((vec2<f32>(full_px) + 0.5) / ao.screen.xy);
    let offset_eye = ray / d;
    let p = ao.eye.xyz + offset_eye;
    let dist_eye = length(offset_eye);
    let dist_fade = 1.0 - smoothstep(ao.params.w * 0.45, ao.params.w, dist_eye);
    if (dist_fade <= 0.01) {
        return AoSsgiOut(1.0, vec4<f32>(0.0));
    }

    let n = load_half_normal(hpx);
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);

    let base_radius = ao.params.x * clamp(0.55 + dist_eye * 0.03, 0.55, 2.2);
    let base_bias = ao.params.y * clamp(0.6 + dist_eye * 0.025, 0.6, 2.5);
    let jitter = ign(floor(in.clip.xy));
    let rot = jitter * 6.2831853;
    let cr = cos(rot);
    let sr = sin(rot);

    // Pre-project & rotate tangent basis ONCE for both SSAO (12 taps) and SSGI (8 taps).
    let p_clip = ao.view_proj * vec4<f32>(p, 1.0);
    let vp_t = ao.view_proj * vec4<f32>(t, 0.0);
    let vp_b = ao.view_proj * vec4<f32>(b, 0.0);
    let vp_n = ao.view_proj * vec4<f32>(n, 0.0);
    let rvp_t = vp_t * cr + vp_b * sr;
    let rvp_b = vp_b * cr - vp_t * sr;

    // 1. Two-scale 12-tap hemisphere SSAO (zero trig / zero mat4 inside loop)
    var occ = 0.0;
    for (var i = 0u; i < 12u; i++) {
        let dir = SSAO_DIRS[i];
        let wide = dir.w > 0.5;
        let radius = select(base_radius * 0.65, base_radius * 2.25, wide);
        let bias = select(base_bias, base_bias * 1.8, wide);
        let clip = p_clip + (rvp_t * dir.x + rvp_b * dir.y + vp_n * dir.z) * base_radius;
        if (clip.w <= 0.0) {
            continue;
        }
        let inv_w = 1.0 / clip.w;
        let suv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if (any(suv < vec2<f32>(0.0)) || any(suv > vec2<f32>(1.0))) {
            continue;
        }
        let sd = half_depth_uv(suv);
        if (sd <= 0.0) {
            continue;
        }
        let occluder = world_pos(suv, sd);
        let v = occluder - p;
        let v2 = dot(v, v);
        let max_r = radius * 1.45;
        if (v2 > bias * bias && v2 < max_r * max_r) {
            let vdn = dot(v, n);
            if (vdn > 0.0 && vdn * vdn > 0.0196 * v2) {
                let vlen = sqrt(v2);
                let vn = vdn / vlen;
                let range = 1.0 - smoothstep(radius * 0.35, max_r, vlen);
                let scale_w = select(1.15, 0.85, wide);
                occ += clamp((vn - 0.14) / 0.86, 0.0, 1.0) * range * scale_w;
            }
        }
    }
    let ao_vis = 1.0 - clamp(occ * (2.45 / 12.0), 0.0, 1.0) * dist_fade;

    // 2. Screen-Space Contact Shadows: short 8-step raymarch toward the key sun
    var contact_occ = 0.0;
    let sun_l = ao.sun_dir.xyz;
    let cs_strength = ao.sun_dir.w;
    let ndl_sun = dot(n, sun_l);
    if (cs_strength > 0.01 && dist_eye < 36.0 && ndl_sun > 0.08) {
        let cs_fade = (1.0 - smoothstep(22.0, 36.0, dist_eye)) * smoothstep(0.08, 0.28, ndl_sun);
        let max_len = clamp(0.85 + dist_eye * 0.016, 0.85, 1.65);
        let step_len = max_len / 8.0;
        let origin_off = offset_eye + n * (0.04 + dist_eye * 0.002);
        let orig_clip = p_clip + vp_n * (0.04 + dist_eye * 0.002);
        let sun_clip = ao.view_proj * vec4<f32>(sun_l, 0.0);
        for (var s = 0u; s < 8u; s++) {
            let march_d = (f32(s) + 0.25 + jitter * 0.75) * step_len;
            let clip = orig_clip + sun_clip * march_d;
            if (clip.w <= 0.0) {
                break;
            }
            let inv_w = 1.0 / clip.w;
            let ndc_z = clip.z * inv_w;
            let suv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
            if (any(suv < vec2<f32>(0.0)) || any(suv > vec2<f32>(1.0))) {
                break;
            }
            let sd = half_depth_uv(suv);
            if (sd <= 0.0) {
                continue;
            }
            if (sd > ndc_z) {
                let ray_dist = length(origin_off + sun_l * march_d);
                let occ_dist = length(world_ray(suv)) / sd;
                let thickness = ray_dist - occ_dist;
                if (thickness > 0.02 && thickness < 0.65) {
                    let dist_w = 1.0 - (march_d / max_len) * 0.82;
                    let thick_w = smoothstep(0.02, 0.075, thickness) * (1.0 - smoothstep(0.32, 0.65, thickness));
                    contact_occ = max(contact_occ, dist_w * thick_w);
                    if (contact_occ > 0.92) {
                        break;
                    }
                }
            }
        }
        contact_occ *= cs_strength * cs_fade;
    }
    let ao_out = clamp(ao_vis * (1.0 - contact_occ * 0.45), 0.0, 1.0);

    // 3. 1-Bounce Diffuse SSGI (reuses `p`, `n`, `p_clip`, `rvp_t`, `rvp_b`, `vp_n`, and L2-hot `half_color`)
    var gi = vec3<f32>(0.0);
    let gi_fade = 1.0 - smoothstep(46.0, 86.0, dist_eye);
    if (gi_fade > 0.01) {
        let self_col = decode_half_color(textureSampleLevel(aux_tex, linear_clamp, in.uv, 0.0).rgb);
        let self_luma = dot(self_col, vec3<f32>(0.2126, 0.7152, 0.0722));
        let dark_gate = smoothstep(0.012, 0.14, self_luma);
        if (dark_gate > 0.01) {
            let headroom = 1.0 - smoothstep(0.60, 1.65, self_luma) * 0.62;
            let max_c = max(self_col.r, max(self_col.g, self_col.b));
            let recv_tint = clamp(self_col / max(max_c, 0.16), vec3<f32>(0.22), vec3<f32>(1.0));
            let recv_albedo = mix(vec3<f32>(0.78), recv_tint, 0.62) * dark_gate * headroom;
            let dist_scale = clamp(0.65 + dist_eye * 0.024, 0.65, 1.85);
            for (var i = 0u; i < 8u; i++) {
                let dir = SSGI_DIRS[i];
                let clip = p_clip + (rvp_t * dir.x + rvp_b * dir.y + vp_n * dir.z) * dist_scale;
                if (clip.w <= 0.0) {
                    continue;
                }
                let inv_w = 1.0 / clip.w;
                let suv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
                if (any(suv < vec2<f32>(0.005)) || any(suv > vec2<f32>(0.995))) {
                    continue;
                }
                let sd = half_depth_uv(suv);
                if (sd <= 0.0) {
                    continue;
                }
                let sender = world_pos(suv, sd);
                let v = sender - p;
                let v2 = dot(v, v);
                let radius = dir.w * dist_scale;
                let max_range = radius * 1.85;
                if (v2 > 0.09 && v2 < max_range * max_range) {
                    let vdn = dot(v, n);
                    if (vdn > 0.0 && vdn * vdn > 0.0064 * v2) {
                        let vlen = sqrt(v2);
                        let cos_r = vdn / vlen;
                        let att = (1.0 - smoothstep(radius * 0.35, max_range, vlen)) / (1.0 + vlen * 0.22);
                        let raw_rad = decode_half_color(textureSampleLevel(aux_tex, linear_clamp, suv, 0.0).rgb);
                        let rad = raw_rad / (vec3<f32>(1.0) + max(raw_rad - vec3<f32>(1.15), vec3<f32>(0.0)) * 0.8);
                        let rl = dot(rad, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let bounce = max(mix(vec3<f32>(rl), rad, 1.30), vec3<f32>(0.0));
                        gi += bounce * cos_r * att;
                    }
                }
            }
            gi = (gi * (0.56 / 8.0)) * recv_albedo * gi_fade;
            gi = gi / (vec3<f32>(1.0) + gi * 0.90);
        }
    }
    return AoSsgiOut(ao_out, vec4<f32>(clamp(gi * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---- Pass 1b / 1c: Half-Res Separable Plane+Normal Cross-Bilateral Blur ----
// Runs H then V over the half-res AO + SSGI MRTs using point-to-plane distance
// and normal alignment so slanted floors blur smoothly across all 9x9 neighbors
// (completely eliminating IGN checkerboarding) while shoe & edge silhouettes
// remain razor-sharp with zero dark haloing.
fn blur_ao_gi_1d(hpx: vec2<i32>, axis: vec2<i32>) -> AoSsgiOut {
    let d0 = textureLoad(half_depth, hpx, 0).r;
    if (d0 <= 0.0) {
        return AoSsgiOut(1.0, vec4<f32>(0.0));
    }
    let max_hpx = vec2<i32>(ao.screen.zw) - vec2<i32>(1, 1);
    let max_full = vec2<i32>(ao.screen.xy) - vec2<i32>(1, 1);
    let inv_full = 1.0 / ao.screen.xy;
    let full0 = min(hpx * 2, max_full);
    let off0 = world_ray((vec2<f32>(full0) + 0.5) * inv_full) / d0;
    let dist0 = length(off0);
    let n0 = load_half_normal(hpx);
    let inv_sigma = 1.0 / max(0.08, dist0 * 0.015);
    let weights = array<f32, 5>(1.0, 0.88, 0.60, 0.32, 0.13);

    var ao_sum = textureLoad(aux_tex, hpx, 0).r;
    var gi_sum = textureLoad(gi_tex, hpx, 0).rgb;
    var w_sum = 1.0;

    for (var r = 1; r <= 4; r = r + 1) {
        let gw = weights[r];
        for (var s = -1; s <= 1; s = s + 2) {
            let spx = clamp(hpx + axis * (r * s), vec2<i32>(0), max_hpx);
            let sd = textureLoad(half_depth, spx, 0).r;
            if (sd <= 0.0) {
                continue;
            }
            let sfull = min(spx * 2, max_full);
            let offs = world_ray((vec2<f32>(sfull) + 0.5) * inv_full) / sd;
            let plane_t = abs(dot(offs - off0, n0)) * inv_sigma;
            let w_plane = 1.0 / (1.0 + plane_t * plane_t * 4.0);
            let sn = load_half_normal(spx);
            let ndn = max(dot(n0, sn), 0.0);
            let ndn2 = ndn * ndn;
            let w_n = ndn2 * ndn2;
            let w = gw * w_plane * w_n;
            ao_sum += textureLoad(aux_tex, spx, 0).r * w;
            gi_sum += textureLoad(gi_tex, spx, 0).rgb * w;
            w_sum += w;
        }
    }
    let inv_w = 1.0 / w_sum;
    return AoSsgiOut(ao_sum * inv_w, vec4<f32>(gi_sum * inv_w, 1.0));
}

@fragment
fn fs_ao_blur_h(in: VsOut) -> AoSsgiOut {
    return blur_ao_gi_1d(vec2<i32>(in.clip.xy), vec2<i32>(1, 0));
}

@fragment
fn fs_ao_blur_v(in: VsOut) -> AoSsgiOut {
    return blur_ao_gi_1d(vec2<i32>(in.clip.xy), vec2<i32>(0, 1));
}

// ---- Pass 3: Glossy Floor & Rain-Puddle SSR (Half-Resolution) --------------

fn ao_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn ao_hash2(p: vec2<i32>) -> f32 {
    return f32(ao_pcg(u32(p.x) + ao_pcg(u32(p.y)))) / 4294967295.0;
}

fn ao_noise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(ao_hash2(i), ao_hash2(i + vec2<i32>(1, 0)), u.x),
        mix(ao_hash2(i + vec2<i32>(0, 1)), ao_hash2(i + vec2<i32>(1, 1)), u.x),
        u.y,
    );
}

fn ao_sky_z_at(xy: vec2<f32>) -> f32 {
    let u = (xy.x - rain_info.rect.x) * rain_info.rect.z;
    let v = (xy.y - rain_info.rect.y) * rain_info.rect.w;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        return -1.0e6;
    }
    let sz = i32(round(rain_info.params.z));
    let px = clamp(vec2<i32>(i32(u * rain_info.params.z), i32(v * rain_info.params.z)), vec2<i32>(0), vec2<i32>(sz - 1));
    return textureLoad(rain_map, px, 0).r;
}

fn ao_puddle_mask(p: vec3<f32>, moss_mask: f32, floor_luma: f32) -> f32 {
    if (rain_info.params.y <= 0.005 || moss_mask > 0.95 || floor_luma < 0.015) {
        return 0.0;
    }
    let z0 = ao_sky_z_at(p.xy);
    if (z0 < -5.0e5) {
        return 0.0;
    }
    let e0 = 1.0 - smoothstep(0.38, 1.35, z0 - p.z);
    let e1 = 1.0 - smoothstep(0.38, 1.35, ao_sky_z_at(p.xy + vec2<f32>(0.65, 0.0)) - p.z);
    let e2 = 1.0 - smoothstep(0.38, 1.35, ao_sky_z_at(p.xy - vec2<f32>(0.65, 0.0)) - p.z);
    let e3 = 1.0 - smoothstep(0.38, 1.35, ao_sky_z_at(p.xy + vec2<f32>(0.0, 0.65)) - p.z);
    let e4 = 1.0 - smoothstep(0.38, 1.35, ao_sky_z_at(p.xy - vec2<f32>(0.0, 0.65)) - p.z);
    let sky_exp = (e0 * 0.40 + (e1 + e2 + e3 + e4) * 0.15) * smoothstep(0.015, 0.075, floor_luma);
    if (sky_exp <= 0.02) {
        return 0.0;
    }
    let r1 = vec2<f32>(p.x * 0.8746 - p.y * 0.4848, p.x * 0.4848 + p.y * 0.8746);
    let r2 = vec2<f32>(p.x * 0.2924 - p.y * 0.9563, p.x * 0.9563 + p.y * 0.2924);
    let warp = vec2<f32>(ao_noise2(r1 * 0.11 + vec2<f32>(2.3, 6.7)) - 0.5, ao_noise2(r2 * 0.11 + vec2<f32>(9.1, 1.4)) - 0.5) * 2.2;
    let q = p.xy + warp;
    let q1 = vec2<f32>(q.x * 0.8746 - q.y * 0.4848, q.x * 0.4848 + q.y * 0.8746);
    let q2 = vec2<f32>(q.x * 0.2924 - q.y * 0.9563, q.x * 0.9563 + q.y * 0.2924);
    let macro_n = ao_noise2(q1 * 0.135 + vec2<f32>(4.1, 11.7));
    let mid_n = ao_noise2(q2 * 0.34 + vec2<f32>(17.3, 5.2));
    let fine_n = ao_noise2(q1 * 0.82 + vec2<f32>(23.8, 19.4));
    let pfield = macro_n * 0.56 + mid_n * 0.31 + fine_n * 0.13;
    return smoothstep(0.51, 0.60, pfield) * sky_exp * (1.0 - moss_mask) * rain_info.params.y;
}

@fragment
fn fs_ssr(in: VsOut) -> @location(0) vec4<f32> {
    let base_strength = ao.ssr.x;
    if (base_strength <= 0.01 && rain_info.params.y <= 0.01) {
        return vec4<f32>(0.0);
    }
    let hpx = vec2<i32>(in.clip.xy);
    let d = textureLoad(half_depth, hpx, 0).r;
    if (d <= 0.0) {
        return vec4<f32>(0.0);
    }
    let n = load_half_normal(hpx);
    // Early-out walls, ceilings, and characters before computing world pos or puddle noise
    if (n.z < 0.82) {
        return vec4<f32>(0.0);
    }
    let full_px = min(hpx * 2, vec2<i32>(ao.screen.xy) - vec2<i32>(1, 1));
    let offset_eye = world_ray((vec2<f32>(full_px) + 0.5) / ao.screen.xy) / d;
    let dist_eye = length(offset_eye);
    if (dist_eye > 38.0 || dist_eye < 0.4) {
        return vec4<f32>(0.0);
    }
    let p = ao.eye.xyz + offset_eye;
    let view = -offset_eye / dist_eye;
    let ndv = clamp(dot(n, view), 0.0, 1.0);
    let floor_col = decode_half_color(textureSampleLevel(aux_tex, linear_clamp, in.uv, 0.0).rgb);
    let moss_excess = floor_col.g - max(floor_col.r * 0.96, floor_col.b * 0.94);
    let moss_mask = smoothstep(0.015, 0.085, moss_excess) * smoothstep(0.10, 0.28, floor_col.g);
    let floor_luma = dot(floor_col, vec3<f32>(0.299, 0.587, 0.114));
    let puddle = ao_puddle_mask(p, moss_mask, floor_luma);
    if (ndv > 0.88 && puddle < 0.10) {
        return vec4<f32>(0.0);
    }
    var eff_strength = base_strength;
    if (ao.ssr.z > 0.5) {
        let above_w = p.z - ao.ssr.y;
        if (above_w > -0.25 && above_w < 1.15) {
            eff_strength = max(eff_strength, 0.58 * (1.0 - smoothstep(0.05, 1.15, above_w)));
        }
    }
    eff_strength = max(eff_strength * (1.0 - moss_mask), puddle * 0.86);
    if (eff_strength <= 0.01) {
        return vec4<f32>(0.0);
    }
    let refl_n = normalize(mix(n, vec3<f32>(0.0, 0.0, 1.0), puddle * 0.90));
    let refl = reflect(-view, refl_n);
    if (refl.z < -0.05) {
        return vec4<f32>(0.0);
    }

    let jitter = ign(floor(in.clip.xy));
    let max_ray = clamp(12.0 + dist_eye * 0.35, 12.0, 24.0);
    let origin = p + n * 0.06;
    let orig_clip = ao.view_proj * vec4<f32>(origin, 1.0);
    let refl_clip = ao.view_proj * vec4<f32>(refl, 0.0);
    var hit_uv = vec2<f32>(0.0);
    var hit_t = 0.0;
    var found = false;
    var prev_t = 0.0;

    // 12 accelerating raymarch steps + 3 binary refinement steps (zero mat4 multiplies inside loops)
    for (var i = 1u; i <= 12u; i++) {
        let frac = (f32(i) - 0.5 + jitter * 0.5) / 12.0;
        let t = max_ray * frac * frac;
        let clip = orig_clip + refl_clip * t;
        if (clip.w <= 0.0) {
            break;
        }
        let inv_w = 1.0 / clip.w;
        let ndc_z = clip.z * inv_w;
        let suv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if (any(suv < vec2<f32>(0.005)) || any(suv > vec2<f32>(0.995))) {
            break;
        }
        let sd = half_depth_uv(suv);
        if (sd <= 0.0) {
            prev_t = t;
            continue;
        }
        if (sd > ndc_z) {
            let ray_dist = length(offset_eye + n * 0.06 + refl * t);
            let occ_dist = length(world_ray(suv)) / sd;
            let thick = ray_dist - occ_dist;
            if (thick > 0.0 && thick < 1.35 + t * 0.14) {
                var lo = prev_t;
                var hi = t;
                var best_uv = suv;
                for (var b = 0u; b < 3u; b++) {
                    let mid = 0.5 * (lo + hi);
                    let mc = orig_clip + refl_clip * mid;
                    let m_inv_w = 1.0 / max(mc.w, 1e-5);
                    let mndc_z = mc.z * m_inv_w;
                    let muv = vec2<f32>(mc.x * m_inv_w * 0.5 + 0.5, 0.5 - mc.y * m_inv_w * 0.5);
                    let msd = half_depth_uv(muv);
                    if (msd > mndc_z) {
                        hi = mid;
                        best_uv = muv;
                    } else {
                        lo = mid;
                    }
                }
                hit_uv = best_uv;
                hit_t = hi;
                found = true;
                break;
            }
        }
        prev_t = t;
    }
    if (!found) {
        return vec4<f32>(0.0);
    }

    let hit_col = decode_half_color(textureSampleLevel(aux_tex, linear_clamp, hit_uv, 0.0).rgb);
    let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    let edge_fade = smoothstep(0.01, 0.14, edge);
    let ray_fade = 1.0 - smoothstep(max_ray * 0.45, max_ray, hit_t);
    let dist_fade = 1.0 - smoothstep(24.0, 38.0, dist_eye);
    let fresnel = mix(pow(1.0 - ndv, 3.2), 0.14 + 0.86 * pow(1.0 - ndv, 2.8), puddle);
    let floor_mask = smoothstep(0.82, 0.94, n.z);
    let max_alpha = mix(0.44, 0.66, puddle);
    let alpha = clamp(eff_strength * fresnel * edge_fade * ray_fade * dist_fade * floor_mask * mix(0.72, 1.05, puddle), 0.0, max_alpha);
    let safe_col = hit_col / (vec3<f32>(1.0) + max(hit_col - vec3<f32>(1.8), vec3<f32>(0.0)) * 0.5);
    // Linear 2x HDR packing into Rgba8Unorm (matches `gi_view` so bilateral filtering stays exact).
    return vec4<f32>(clamp(safe_col * alpha * 0.5, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

// ---- Pass 4: Unified Full-Res Joint Bilateral Composite (AO + SSGI + SSR) --
// Exact 4-tap bilinear joint bilateral upsample aligned to `fs_half_gbuf`'s
// `full_px = hpx * 2` lattice (zero sub-pixel shift, zero checkerboard bias,
// pixel-exact silhouettes). When glossy/puddle SSR is active, also applies a
// full 3×3 (cardinal + diagonal) depth-aware filter to remove SSR IGN noise.
@fragment
fn fs_combined_composite(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.clip.xy);
    let d0 = depth_at(px);
    if (d0 <= 0.0) {
        return vec4<f32>(0.0);
    }

    let use_ssr = ao.ssr.x > 0.01;
    let h0 = px >> vec2<u32>(1u, 1u);
    let max_hpx = vec2<i32>(ao.screen.zw) - vec2<i32>(1, 1);
    let sub = vec2<f32>(px & vec2<i32>(1, 1));
    let fx = sub.x * 0.5;
    let fy = sub.y * 0.5;

    let h00 = clamp(h0, vec2<i32>(0), max_hpx);
    let h10 = clamp(h0 + vec2<i32>(1, 0), vec2<i32>(0), max_hpx);
    let h01 = clamp(h0 + vec2<i32>(0, 1), vec2<i32>(0), max_hpx);
    let h11 = clamp(h0 + vec2<i32>(1, 1), vec2<i32>(0), max_hpx);

    let coords = array<vec2<i32>, 4>(h00, h10, h01, h11);
    let bws = array<f32, 4>(
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    );

    let inv_d0 = 1.0 / max(d0, 1e-4);
    var ao_sum = 0.0;
    var gi_sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let c = coords[i];
        let sd = textureLoad(comp_half_depth, c, 0).r;
        let dz = abs(sd - d0) * inv_d0;
        let w = (bws[i] + 1e-4) / (1.0 + dz * dz * 600.0);
        ao_sum += textureLoad(aux_tex, c, 0).r * w;
        gi_sum += textureLoad(gi_tex, c, 0).rgb * w;
        wsum += w;
    }
    let inv_w = 1.0 / max(wsum, 1e-5);
    let smooth_ao = ao_sum * inv_w;
    let smooth_gi = gi_sum * (inv_w * 2.0);

    var smooth_ssr = vec4<f32>(0.0);
    if (use_ssr) {
        // Full 3×3 (center + 4 cardinal + 4 diagonal) depth-aware filter removes
        // half-res SSR raymarch jitter cleanly with zero diagonal checkerboarding.
        let ssr_offs = array<vec2<i32>, 9>(
            vec2<i32>( 0,  0),
            vec2<i32>( 1,  0), vec2<i32>(-1,  0), vec2<i32>( 0,  1), vec2<i32>( 0, -1),
            vec2<i32>( 1,  1), vec2<i32>(-1,  1), vec2<i32>( 1, -1), vec2<i32>(-1, -1),
        );
        let ssr_gw = array<f32, 9>(1.0, 0.65, 0.65, 0.65, 0.65, 0.42, 0.42, 0.42, 0.42);
        var ssr_acc = vec4<f32>(0.0);
        var ssr_w = 0.0;
        for (var i = 0; i < 9; i = i + 1) {
            let sc = clamp(h0 + ssr_offs[i], vec2<i32>(0), max_hpx);
            let sd = textureLoad(comp_half_depth, sc, 0).r;
            let dz = abs(sd - d0) * inv_d0;
            let w = ssr_gw[i] / (1.0 + dz * dz * 360.0);
            ssr_acc += textureLoad(ssr_tex, sc, 0) * w;
            ssr_w += w;
        }
        smooth_ssr = ssr_acc / max(ssr_w, 1e-5);
    }

    let dark = clamp((1.0 - smooth_ao) * ao.params.z, 0.0, 0.72);
    let out_a = 1.0 - (1.0 - dark) * (1.0 - clamp(smooth_ssr.a, 0.0, 0.60));
    let out_rgb = smooth_gi + smooth_ssr.rgb * 2.0;
    return vec4<f32>(out_rgb, out_a);
}
