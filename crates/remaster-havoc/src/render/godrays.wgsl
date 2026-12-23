// Half-resolution Volumetric God Rays & Biome Light Shafts (`render/godrays.rs`).
//
// Combines two depth-bounded physical cues in a single half-res pass:
//   1. Screen-space crepuscular sun shafts marching through gaps in trees,
//      stone arches, and cliffs toward the key sun (Henyey-Greenstein phase).
//   2. 3D world-space volumetric dust/mist/stained-glass/furnace shafts aligned
//      with the key light so indoor temples, crypts, and factories also gain
//      tangible atmospheric depth without washing out contrast.
// Upsampled onto the resolved HDR buffer via a 3x3 depth-aware bilateral pass.

struct GodRayUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // xyz = camera eye, w = elapsed time (seconds)
    eye_time: vec4<f32>,
    // xyz = normalized sun to-light dir, w = strength (0 = off)
    sun_strength: vec4<f32>,
    // rgb = biome shaft tint, a = stained-glass polychromatic factor (0..1)
    tint_glass: vec4<f32>,
    // x = full width, y = full height, z = half width, w = half height
    dims: vec4<f32>,
    // x = indoor/world-beam weight (0..1), y = sun-shaft weight (0..1), zw = wind xy
    weights_wind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> gr: GodRayUniform;
@group(0) @binding(1) var scene_depth: texture_depth_multisampled_2d;
@group(0) @binding(2) var half_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var half_depth: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = select(-1.0, 3.0, idx == 1u);
    let y = select(-1.0, 3.0, idx == 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract(d * (q.x + q.y));
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn depth_at_uv(uv: vec2<f32>) -> f32 {
    let full_px = vec2<i32>(clamp(uv * gr.dims.xy, vec2<f32>(0.0), gr.dims.xy - vec2<f32>(1.0)));
    return textureLoad(scene_depth, full_px, 0);
}

fn half_depth_at_uv(uv: vec2<f32>) -> f32 {
    let hd_dims = vec2<f32>(textureDimensions(half_depth));
    let px = vec2<i32>(clamp(uv * hd_dims, vec2<f32>(0.0), hd_dims - vec2<f32>(1.0)));
    return textureLoad(half_depth, px, 0).r;
}

fn world_from_uv_depth(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let h = gr.inv_view_proj * ndc;
    return h.xyz / max(h.w, 1e-5);
}

fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_t, 0.08);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

@fragment
fn fs_godrays(in: VsOut) -> @location(0) vec4<f32> {
    let strength = gr.sun_strength.w;
    if (strength <= 0.001) {
        return vec4<f32>(0.0);
    }

    let d_center = half_depth_at_uv(in.uv);
    let eye = gr.eye_time.xyz;
    let time = gr.eye_time.w;
    let sun_dir = normalize(gr.sun_strength.xyz);
    let is_sky = d_center <= 0.00035;

    // Reconstruct ray direction using a near/mid depth probe so sky rays work identically
    let probe_world = world_from_uv_depth(in.uv, select(d_center, 0.05, is_sky));
    let ray_vec = probe_world - eye;
    let scene_dist = select(length(ray_vec), 85.0, is_sky);
    let ray_dir = normalize(ray_vec);

    let jitter = ign(in.pos.xy);
    var accum = vec3<f32>(0.0);

    // 1. Crepuscular screen-space sun shafts through sky gaps (canopy, arches, cliffs)
    let sun_weight = gr.weights_wind.y;
    let cos_sun = dot(ray_dir, sun_dir);
    if (sun_weight > 0.01 && cos_sun > -0.10) {
        let sun_clip = gr.view_proj * vec4<f32>(eye + sun_dir * 400.0, 1.0);
        if (sun_clip.w > 0.01) {
            let sun_uv = vec2<f32>(sun_clip.x / sun_clip.w * 0.5 + 0.5, 0.5 - sun_clip.y / sun_clip.w * 0.5);
            let to_sun_uv = sun_uv - in.uv;
            let uv_len = length(to_sun_uv);
            // Cap ray travel length so off-screen sun angles stay smooth & band-free
            let travel = min(uv_len, 0.52);
            let step_uv = (to_sun_uv / max(uv_len, 1e-4)) * (travel / 16.0);

            var occ_sum = 0.0;
            var decay = 1.0;
            var sample_uv = in.uv + step_uv * jitter;
            for (var i = 0; i < 16; i = i + 1) {
                let inside = sample_uv.x >= 0.0 && sample_uv.x <= 1.0 && sample_uv.y >= 0.0 && sample_uv.y <= 1.0;
                if (inside) {
                    let sd = half_depth_at_uv(sample_uv);
                    // Reversed-Z: sky / distant background gaps sit near 0.0
                    let open = 1.0 - smoothstep(0.0005, 0.0045, sd);
                    occ_sum += open * decay;
                }
                decay *= 0.915;
                sample_uv += step_uv;
            }
            occ_sum /= 8.5;

            let phase = clamp(hg_phase(cos_sun, 0.66) * 0.95, 0.0, 1.35);
            let radial = 1.0 - smoothstep(0.15, 1.35, uv_len);
            let angle_fade = smoothstep(-0.10, 0.30, cos_sun);
            // Softly suppress the bare sky disc itself so shafts pop off silhouettes instead of washing out the sky
            let silhouette_boost = select(1.0, 0.42, is_sky);
            let shafts = occ_sum * phase * (0.35 + 0.65 * radial) * angle_fade * silhouette_boost;
            accum += gr.tint_glass.rgb * (shafts * sun_weight * 0.58);
        }
    }

    // 2. 3D world-space slanted dust / stained-glass / furnace light beams (works indoors & outdoors)
    let world_weight = gr.weights_wind.x;
    if (world_weight > 0.01 && scene_dist > 3.5) {
        let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(sun_dir.z) > 0.92);
        let sun_right = normalize(cross(up_ref, sun_dir));
        let sun_up = cross(sun_dir, sun_right);
        let max_t = min(scene_dist, 42.0);
        let start_t = 2.5;
        let span_t = max(max_t - start_t, 0.0);
        let dt = span_t / 8.0;

        var beam_rgb = vec3<f32>(0.0);
        let drift = vec2<f32>(gr.weights_wind.z, gr.weights_wind.w) * (time * 0.35) + vec2<f32>(time * 0.08, -time * 0.05);
        let glass_mix = gr.tint_glass.a;

        for (var i = 0; i < 8; i = i + 1) {
            let t = start_t + (f32(i) + jitter) * dt;
            let p = eye + ray_dir * t;
            // Coordinates perpendicular to the sun ray create true diagonal parallel shafts in 3D space
            let bx = dot(p, sun_right) * 0.135;
            let by = dot(p, sun_up) * 0.135;
            let n1 = noise2(vec2<f32>(bx, by) + drift * 0.25);
            let n2 = noise2(vec2<f32>(bx * 2.1 - 7.3, by * 2.1 + 4.1) - drift * 0.18);
            let beam = pow(smoothstep(0.36, 0.90, n1 * 0.65 + n2 * 0.35), 2.3);
            // Gentle distance envelope: fade in away from lens, taper gently in far distance
            let dist_w = smoothstep(2.5, 9.0, t) * (1.0 - smoothstep(28.0, 44.0, t));
            var col = gr.tint_glass.rgb;
            if (glass_mix > 0.05) {
                // Cathedral stained-glass polychromatic jewel bands (gold, azure, emerald, ruby)
                let band = fract(bx * 0.45 + 0.15 * by);
                let jewel = 0.55 + 0.45 * cos(6.28318 * (band + vec3<f32>(0.0, 0.33, 0.67)));
                col = mix(col, jewel * 1.15, glass_mix * 0.72);
            }
            beam_rgb += col * (beam * dist_w * (dt / 18.0));
        }
        let fwd_mod = 0.55 + 0.45 * clamp(cos_sun * 0.5 + 0.5, 0.0, 1.0);
        accum += beam_rgb * (world_weight * fwd_mod * 0.34);
    }

    // Clamp max contribution so shafts enhance atmosphere without ever clipping highlights
    let out_rgb = min(accum * strength, vec3<f32>(0.55));
    return vec4<f32>(out_rgb, d_center);
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let d_center = depth_at_uv(in.uv);
    let texel = vec2<f32>(1.0) / max(gr.dims.zw, vec2<f32>(1.0));

    // 5-tap diamond depth-aware bilateral upsample (45% fewer taps + fast rational kernel)
    let offs = array<vec2<f32>, 5>(
        vec2<f32>( 0.0,  0.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let suv = clamp(in.uv + offs[i] * texel, vec2<f32>(0.0), vec2<f32>(1.0));
        let s = textureSampleLevel(half_tex, lin_samp, suv, 0.0);
        let spatial = select(0.68, 1.0, i == 0);
        let dd = abs(s.a - d_center);
        let depth_w = 1.0 / (1.0 + dd * dd * 32000.0);
        let w = spatial * (0.12 + 0.88 * depth_w);
        sum += s.rgb * w;
        wsum += w;
    }
    let rgb = sum / max(wsum, 1e-4);
    return vec4<f32>(rgb, 1.0);
}
