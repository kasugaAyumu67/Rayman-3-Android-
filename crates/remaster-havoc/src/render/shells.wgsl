// 3D Instanced Shell Grass, Moss, & Plush Velvet (`render/shells.rs`).
//
// Uses 4× MSAA alpha-to-coverage with screen-space derivative (`fwidth`)
// Nyquist anti-aliasing, curved anisotropic grass blades (instead of circular
// floating dots), grazing-angle slice bridging, wind gust waves, per-pixel
// Rayman footstep parting + helicopter-hair downdraft, root-to-tip AO,
// painterly meadow color variation, and backlit blade translucency.

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    time: vec4<f32>,
    fog_color: vec4<f32>,
    fog: vec4<f32>,
    background: vec4<f32>,
    clip: vec4<f32>,
    wind_steady: vec4<f32>,
    wind_extra: vec4<f32>,
    wind_gusts: array<vec4<f32>, 16>,
};

struct Material {
    scroll: vec4<f32>,
    params: vec4<u32>,
    water: vec4<f32>,
    water2: vec4<f32>,
    wind: vec4<f32>,
    offset: vec4<f32>,
};

struct Shadow {
    view_proj: mat4x4<f32>,
    params: vec4<f32>,
    sun: vec4<f32>,
    world_view_proj: mat4x4<f32>,
    world_params: vec4<f32>,
};

struct ShellUniform {
    // x = max height, y = blade density, z = taper, w = active shell count (f32)
    params: vec4<f32>,
    // xyz = sunlit tip tint, w = velvet mode (1.0 = velvet carpet, 0.0 = grass/moss)
    tip_velvet: vec4<f32>,
    // xyz = player world pos, w = helicopter downdraft intensity (0..1)
    player: vec4<f32>,
    // xyz = sun to-light dir, w = sway amplitude
    sun_sway: vec4<f32>,
    // x = player_active (0 or 1), yzw = reserved
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var tex0: texture_2d<f32>;
@group(1) @binding(2) var samp0: sampler;
@group(1) @binding(3) var tex1: texture_2d<f32>;
@group(1) @binding(4) var samp1: sampler;
@group(2) @binding(0) var<uniform> shadow: Shadow;
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_sampler: sampler_comparison;
@group(2) @binding(6) var world_shadow_map: texture_depth_2d;
@group(3) @binding(0) var<uniform> shell_u: ShellUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) uv1: vec2<f32>,
    @location(4) weights: vec2<f32>,
    @location(5) wind: vec4<f32>,
    @location(6) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv0: vec2<f32>,
    @location(2) world: vec3<f32>,
    @location(3) base_xy: vec2<f32>,
    @location(4) normal: vec3<f32>,
    // x = normalized shell height h (0..1), y = unextruded terrain base Z, z = eye distance
    @location(5) shell_info: vec3<f32>,
    @location(6) uv1: vec2<f32>,
    @location(7) weights: vec2<f32>,
};

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract(d * (q.x + q.y));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.xx + p3.yz) * p3.zy);
}

const LEAN16 = array<vec2<f32>, 16>(
    vec2<f32>( 1.000000,  0.000000),
    vec2<f32>( 0.923880,  0.382683),
    vec2<f32>( 0.707107,  0.707107),
    vec2<f32>( 0.382683,  0.923880),
    vec2<f32>( 0.000000,  1.000000),
    vec2<f32>(-0.382683,  0.923880),
    vec2<f32>(-0.707107,  0.707107),
    vec2<f32>(-0.923880,  0.382683),
    vec2<f32>(-1.000000,  0.000000),
    vec2<f32>(-0.923880, -0.382683),
    vec2<f32>(-0.707107, -0.707107),
    vec2<f32>(-0.382683, -0.923880),
    vec2<f32>( 0.000000, -1.000000),
    vec2<f32>( 0.382683, -0.923880),
    vec2<f32>( 0.707107, -0.707107),
    vec2<f32>( 0.923880, -0.382683),
);

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn pcg_w(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn wind_hash2(p: vec2<i32>) -> f32 {
    return f32(pcg_w(u32(p.x) + pcg_w(u32(p.y)))) / 4294967295.0;
}

fn wind_noise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(wind_hash2(i), wind_hash2(i + vec2<i32>(1, 0)), u.x),
        mix(wind_hash2(i + vec2<i32>(0, 1)), wind_hash2(i + vec2<i32>(1, 1)), u.x),
        u.y,
    );
}

// Unified coherent wind push matching `level.wgsl`, `scatter.wgsl`, and `wind.rs`.
fn wind_push(xy: vec2<f32>, time: f32) -> vec2<f32> {
    if (camera.wind_steady.w <= 0.0) {
        return vec2<f32>(
            sin(time * 1.1 + xy.x * 0.14 + xy.y * 0.11),
            cos(time * 0.95 + xy.y * 0.12 - xy.x * 0.10),
        ) * 0.06;
    }
    let dir = camera.wind_steady.xy;
    let side = vec2<f32>(-dir.y, dir.x);
    let steady = camera.wind_steady.z;
    let turbulence = camera.wind_extra.x;
    let travel = camera.wind_extra.yz;
    let mean_angle = camera.wind_extra.w;
    let md = vec2<f32>(cos(mean_angle), sin(mean_angle));
    let ms = vec2<f32>(-md.y, md.x);
    let q = xy - travel;
    let along_q = dot(q, md);
    let across_q = dot(q, ms);
    let breeze = 0.74 + 0.52 * wind_noise2(q * 0.011);
    let swell_a = sin(along_q * 0.085 + across_q * 0.022 - time * 0.65);
    let swell_b = sin(along_q * 0.145 - across_q * 0.045 - time * 1.05 + 1.4);
    let swell = 0.92 + 0.34 * (swell_a * 0.68 + swell_b * 0.32);
    var push = dir * (steady * breeze * swell);
    let cross_wave = sin(across_q * 0.065 + along_q * 0.025 - time * 0.52) * 0.65
        + sin(along_q * 0.045 - time * 0.34 + 2.1) * 0.35;
    push += side * (cross_wave * steady * (0.05 + 0.14 * turbulence));
    for (var i = 0; i < 8; i = i + 1) {
        let a = camera.wind_gusts[i * 2];
        if (a.z <= 0.0) {
            continue;
        }
        let b = camera.wind_gusts[i * 2 + 1];
        let gdir = vec2<f32>(cos(a.w), sin(a.w));
        let gside = vec2<f32>(-gdir.y, gdir.x);
        let d = xy - a.xy;
        let u = -dot(d, gdir) / max(b.x, 0.1);
        if (u <= -0.50 || u >= 6.0) {
            continue;
        }
        let c = dot(d, gside) / max(b.y, 0.1);
        let rag = 0.80 + 0.32 * wind_noise2(vec2<f32>(c * 0.9 + b.z, b.z * 0.7));
        let across_env = exp(-c * c) * rag;
        let s = clamp((u + 0.50) / 0.28, 0.0, 24.0);
        let profile = (s * s * s / 27.0) * exp(3.0 - s);
        push += gdir * (a.z * across_env * profile);
    }
    return push / (1.0 + 0.55 * length(push));
}

fn fog_amount(d: f32) -> f32 {
    if (camera.fog_color.a == 0.0) {
        return 0.0;
    }
    let span = max(camera.fog.y - camera.fog.x, 0.001);
    let t = clamp((d - camera.fog.x) / span, 0.0, 1.0);
    return mix(camera.fog.z, camera.fog.w, t);
}

fn shadow_at(world: vec3<f32>, baked_luma: f32) -> f32 {
    var vis = 1.0;
    let strength = shadow.params.x;
    if (strength > 0.0) {
        let p = shadow.view_proj * vec4<f32>(world, 1.0);
        let ndc = p.xyz / p.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        let depth = ndc.z - shadow.params.z;
        let inside = edge > 0.0 && ndc.z > 0.0 && ndc.z < 1.0;
        let lit = textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), clamp(depth, 0.0, 1.0));
        let fade = smoothstep(0.0, 0.08, edge);
        let cover = select(0.0, (1.0 - lit) * fade * strength, inside);
        vis = min(vis, 1.0 - cover);
    }
    let ws = shadow.world_params.x;
    if (ws > 0.001 && baked_luma > 0.28) {
        let wp = shadow.world_view_proj * vec4<f32>(world + vec3<f32>(0.0, 0.0, 0.20), 1.0);
        let wuv = vec2<f32>(wp.x * 0.5 + 0.5, 0.5 - wp.y * 0.5);
        let wedge = min(min(wuv.x, 1.0 - wuv.x), min(wuv.y, 1.0 - wuv.y));
        if (wedge > 0.0 && wp.z > 0.0 && wp.z < 1.0) {
            let rz = clamp(wp.z - shadow.world_params.z, 0.0, 1.0);
            // Comparison sampler uses hardware 2×2 bilinear PCF per tap
            let lit = textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(wuv, vec2<f32>(0.0), vec2<f32>(1.0)), rz);
            let occl = 1.0 - lit;
            let wfade = smoothstep(0.0, 0.12, wedge) * smoothstep(0.28, 0.72, baked_luma);
            vis = min(vis, 1.0 - ws * occl * wfade);
        }
    }
    return vis;
}

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
    var out: VertexOut;
    let shell_count = max(shell_u.params.w, 1.0);
    // Concentrate lower slices slightly closer to ground (pow 1.15) to hide grazing gaps
    let lin_h = (f32(inst) + 0.85) / (shell_count + 0.15);
    let h = pow(lin_h, 1.12);
    let is_velvet = shell_u.tip_velvet.w > 0.5;
    let max_height = select(min(shell_u.params.x * 0.42, 0.16), shell_u.params.x, is_velvet);
    let sway = shell_u.sun_sway.w;

    let nlen = length(v.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), v.normal / max(nlen, 1e-5), nlen > 1e-4);
    let dist_eye = length(camera.eye.xyz - v.position);
    let dist_lift = 1.0 - smoothstep(18.0, 35.0, dist_eye);
    let slope_w = select(smoothstep(0.50, 0.86, n.z), 1.0, is_velvet);

    var bend = vec2<f32>(0.0);
    let time = camera.time.x;

    if (!is_velvet && dist_lift > 0.001) {
        let wp = wind_push(v.position.xy, time);
        let wp_mag = length(wp);
        let mean_angle = camera.wind_extra.w;
        let md = vec2<f32>(cos(mean_angle), sin(mean_angle));
        let ms = vec2<f32>(-md.y, md.x);
        let q = v.position.xy - camera.wind_extra.yz;
        let flutter = vec2<f32>(
            sin(dot(q, md) * 0.25 - time * 1.15),
            cos(dot(q, ms) * 0.22 - time * 0.95),
        ) * (0.015 * (0.20 + wp_mag));
        bend += (wp + flutter) * (sway * h * h * max_height * 1.65);
    }

    let lift = max_height * h * dist_lift * slope_w;
    let pos = v.position + n * lift + vec3<f32>(bend, 0.0);

    out.clip = camera.view_proj * vec4<f32>(pos, 1.0);
    out.color = v.color;
    out.uv0 = v.uv0 + material.scroll.xy * time + material.offset.xy;
    out.uv1 = v.uv1 + material.scroll.zw * time;
    out.weights = v.weights;
    out.world = pos;
    out.base_xy = v.position.xy;
    out.normal = n;
    out.shell_info = vec3<f32>(h, v.position.z, dist_eye);
    return out;
}

// Evaluates one anti-aliased curved anisotropic blade layer at world-space `xy`
// using a 2×2 Voronoi-style neighborhood so blades sit anywhere in each cell
// without clipping or forming a uniform polka-dot grid.
// Returns `vec2(smooth_coverage, clump_hue_seed)`.
fn blade_layer_aa(xy: vec2<f32>, h: f32, taper: f32, scale: f32, fp: f32, grazing: f32, clump: f32) -> vec2<f32> {
    let cell_fp = fp * scale;
    let nyq = smoothstep(0.32, 1.15, cell_fp);
    let avg_cov = clamp((1.0 - h * 0.88) * 0.68, 0.0, 1.0);
    if (nyq >= 0.99) {
        return vec2<f32>(avg_cov, 0.5);
    }
    let p = xy * scale;
    let base = floor(p - vec2<f32>(0.5));
    let aa = max(cell_fp * 0.72, 0.065);
    let h2 = h * h * 0.24;

    var best_cov = 0.0;
    var best_hue = 0.5;
    // Sparse organic occupancy modulated by macro meadow clump density so tufts
    // cluster naturally instead of dotting every square cell uniformly.
    let occ_cut = clamp(0.30 - (clump - 0.75) * 0.42, 0.10, 0.44);

    for (var oy = 0; oy < 2; oy++) {
        for (var ox = 0; ox < 2; ox++) {
            let cell = base + vec2<f32>(f32(ox), f32(oy));
            let occ = hash21(cell + vec2<f32>(37.1, 11.9));
            if (occ < occ_cut) {
                continue;
            }
            let hue = hash21(cell + vec2<f32>(19.7, 7.3));
            let max_h = 0.36 + 0.64 * hue;
            if (h >= max_h + 0.04) {
                continue;
            }
            let rnd = hash22(cell);

            // Unit-circle LUT replaces cos/sin per cell (eliminates 8 trig ops per layer)
            let ang_idx = u32(fract(rnd.x + hue * 0.302) * 16.0) & 15u;
            let lean = LEAN16[ang_idx];
            let perp = vec2<f32>(-lean.y, lean.x);
            let center = cell + vec2<f32>(0.08, 0.08) + rnd * 0.84 + lean * h2;
            let rel = p - center;

            // Anisotropic ribbon cross-section (slender blade profile)
            let along = dot(rel, lean) * 0.76;
            let across = dot(rel, perp) * 1.46;
            let d2 = along * along + across * across;

            let h_frac = clamp(h / max(max_h, 0.05), 0.0, 1.0);
            let grazing_fill = grazing * (1.0 - h_frac) * 0.14;
            let radius = mix(0.46, 0.035, pow(h_frac, taper)) + grazing_fill;
            let r_hi = radius + aa;
            if (d2 >= r_hi * r_hi) {
                continue;
            }

            let d = sqrt(d2);
            let radial_cov = 1.0 - smoothstep(radius - aa, r_hi, d);
            let tip_cov = 1.0 - smoothstep(max_h - 0.14, max_h + 0.04, h);
            let cov = radial_cov * tip_cov;
            if (cov > best_cov) {
                best_cov = cov;
                best_hue = hue;
            }
        }
    }

    // When individual blades become sub-pixel in the distance, smoothly filter into
    // a soft continuous lush turf cover instead of high-frequency flickering dots.
    return vec2<f32>(mix(best_cov, avg_cov, nyq), best_hue);
}

fn shade_shell(in: VertexOut) -> vec4<f32> {
    // Compute derivatives and texture samples BEFORE any control flow or discard
    let fp = max(length(dpdx(in.base_xy)), length(dpdy(in.base_xy)));
    let t0 = textureSample(tex0, samp0, in.uv0);
    // Match `level.wgsl::shade` multi-layer vertex blending (uniform `material.params.x > 1u`
    // skips tex1 completely on single-layer meadows).
    var tex = t0;
    if (material.params.x > 1u) {
        let t1 = textureSample(tex1, samp1, in.uv1);
        let w = clamp(in.weights.y, 0.0, 1.0);
        switch material.params.y {
            case 1u, 6u, 9u: {}
            case 3u: { tex = vec4<f32>(mix(tex.rgb, t1.rgb, t1.a * w), tex.a); }
            case 4u: { tex = tex * mix(vec4<f32>(1.0), vec4<f32>(t1.rgb, 1.0), t1.a * w); }
            default: { tex = mix(tex, t1, w); }
        }
    }

    let h = in.shell_info.x;
    let base_z = in.shell_info.y;
    let dist_eye = in.shell_info.z;

    let view = normalize(camera.eye.xyz - in.world);
    let n = normalize(in.normal);
    let ndv = clamp(abs(dot(n, view)), 0.0, 1.0);
    let grazing = 1.0 - smoothstep(0.14, 0.56, ndv);

    let is_velvet = shell_u.tip_velvet.w > 0.5;
    let density = shell_u.params.y;
    let taper = shell_u.params.z;
    var flatten = 0.0;
    var alpha = 1.0;
    var blade_hue = 0.5;

    if (is_velvet) {
        let dist_fade = 1.0 - smoothstep(20.0, 34.0, dist_eye);
        if (dist_fade < 0.02) {
            discard;
        }
        let p = in.base_xy * density;
        let cell = floor(p);
        let f = fract(p) - vec2<f32>(0.5);
        let fh = 0.45 + 0.55 * hash21(cell);
        let rad = mix(0.50, 0.12, pow(h, taper));
        let aa = max(fp * density * 0.7, 0.06);
        let cov = (1.0 - smoothstep(rad - aa, rad + aa, length(f))) * (1.0 - smoothstep(fh - 0.12, fh + 0.04, h));
        let nyq = smoothstep(0.35, 1.1, fp * density);
        alpha = mix(cov, 1.0 - h * 0.65, nyq) * dist_fade;
    } else {
        // Cheap exact-bound early discard BEFORE evaluating any `noise2` (saves 2..4
        // noise evals on distant terrain, steep cliffs, mud/stone paths, and upper shells).
        let green_excess = tex.g - max(tex.r * 0.96, tex.b * 0.94);
        if (dist_eye > 40.5 || n.z < 0.42 || tex.g < 0.12 || green_excess < -0.025) {
            discard;
        }

        // Multi-scale rotated organic world-space noise breaks up straight polygon,
        // greenery, slope, and distance borders into ragged natural grass drifts.
        let b_rot1 = vec2<f32>(in.base_xy.x * 0.8746 - in.base_xy.y * 0.4848, in.base_xy.x * 0.4848 + in.base_xy.y * 0.8746);
        let b_rot2 = vec2<f32>(in.base_xy.x * 0.2924 - in.base_xy.y * 0.9563, in.base_xy.x * 0.9563 + in.base_xy.y * 0.2924);
        let edge_lo = noise2(b_rot1 * 0.31 + vec2<f32>(4.7, 9.2));
        let edge_hi = noise2(b_rot2 * 0.89 + vec2<f32>(15.1, 3.8));

        let dist_noise = (edge_lo - 0.5) * 8.5 + (edge_hi - 0.5) * 4.0;
        let dist_fade = 1.0 - smoothstep(18.0, 34.0, dist_eye + dist_noise);
        let slope_noise = (edge_lo - 0.5) * 0.14 + (edge_hi - 0.5) * 0.06;
        let slope_fade = smoothstep(0.54 + slope_noise, 0.86 + slope_noise, n.z);

        // Strict greenery mask on the *blended* surface albedo, perturbed by organic
        // edge noise so grass softens naturally against cobblestones and cliff walls.
        let edge_noise = (edge_lo - 0.5) * 0.048 + (edge_hi - 0.5) * 0.024;
        let turf_keep = smoothstep(0.016 + edge_noise, 0.098 + edge_noise, green_excess)
            * smoothstep(0.12, 0.28, tex.g);
        let edge_fade = turf_keep * slope_fade * dist_fade;
        if (edge_fade < 0.04) {
            discard;
        }

        // Exact per-pixel circular Rayman footstep parting + helicopter-hair downdraft
        var sample_xy = in.base_xy;
        var displaced = false;
        var h_scale = mix(0.26, 1.0, edge_fade);
        if (material.params.x > 1u && material.params.y != 1u && material.params.y != 6u && material.params.y != 9u) {
            h_scale *= mix(1.0, 0.62, clamp(in.weights.y, 0.0, 1.0));
        }
        if (shell_u.flags.x > 0.5) {
            let d_xy = in.base_xy - shell_u.player.xy;
            let r2 = dot(d_xy, d_xy);
            if (r2 < 18.5) {
                let r_xy = sqrt(r2);
                let rad_dir = select(vec2<f32>(1.0, 0.0), d_xy / max(r_xy, 1e-4), r_xy > 1e-3);
                let dz_foot = abs(base_z - shell_u.player.z);
                if (r_xy < 1.55 && dz_foot < 1.65) {
                    let z_w = 1.0 - smoothstep(0.65, 1.65, dz_foot);
                    let core_w = (1.0 - smoothstep(0.20, 0.58, r_xy)) * z_w;
                    let ring_w = (1.0 - smoothstep(0.32, 1.48, r_xy)) * z_w;
                    flatten = max(flatten, ring_w * 0.90);
                    h_scale = min(h_scale, clamp(1.0 - core_w * 0.96 - ring_w * 0.24, 0.02, 1.0));
                    let push = ring_w * (1.0 - core_w * 0.30) * h * shell_u.params.x * 1.75;
                    sample_xy -= rad_dir * push;
                    displaced = true;
                }
                let heli = shell_u.player.w;
                let dz_heli = shell_u.player.z - base_z;
                if (heli > 0.05 && dz_heli > -0.4 && dz_heli < 5.2 && r_xy < 4.2) {
                    let h_fall = 1.0 - smoothstep(1.4, 5.2, max(dz_heli, 0.0));
                    let r_fall = (1.0 - smoothstep(0.4, 4.2, r_xy)) * smoothstep(0.05, 0.45, r_xy);
                    let blast = heli * h_fall * r_fall;
                    let swirl = vec2<f32>(-rad_dir.y, rad_dir.x);
                    let pulse = 0.78 + 0.22 * sin(camera.time.x * 18.0 - r_xy * 3.5);
                    flatten = max(flatten, blast * 0.72 * pulse);
                    h_scale = min(h_scale, clamp(1.0 - blast * 0.45 * pulse, 0.14, 1.0));
                    sample_xy -= (rad_dir * 0.82 + swirl * 0.58) * (blast * pulse * h * shell_u.params.x * 1.95);
                    displaced = true;
                }
            }
        }

        // Modulate grass height naturally by texture greenery & rotated macro meadow clumps.
        // Reuse `b_rot1`/`b_rot2`/`edge_lo`/`edge_hi` directly when Rayman did not displace this pixel (~99%).
        let turf_mask = clamp((tex.g - max(tex.r, tex.b) * 0.68) * 2.8 + 0.58, 0.36, 1.08);
        var c_rot1 = b_rot1;
        var c_rot2 = b_rot2;
        var clump_lo = edge_lo;
        var clump_hi = edge_hi;
        if (displaced) {
            c_rot1 = vec2<f32>(sample_xy.x * 0.8746 - sample_xy.y * 0.4848, sample_xy.x * 0.4848 + sample_xy.y * 0.8746);
            c_rot2 = vec2<f32>(sample_xy.x * 0.2924 - sample_xy.y * 0.9563, sample_xy.x * 0.9563 + sample_xy.y * 0.2924);
            clump_lo = noise2(c_rot1 * 0.31 + vec2<f32>(4.7, 9.2));
            clump_hi = noise2(c_rot2 * 0.77 + vec2<f32>(15.1, 3.8));
        }
        let clump = 0.64 + 0.34 * clump_lo + 0.18 * clump_hi;
        let h_eff = h / clamp(turf_mask * clump * h_scale, 0.03, 1.18);
        // Above `h_eff >= 1.14`, both Voronoi blades (`max_h <= 1.0`) and Nyquist `avg_cov`
        // (`1 - h_eff * 0.88 <= 0`) are strictly zero: skip domain warp & blade eval completely.
        if (h_eff >= 1.14) {
            discard;
        }

        // Smooth rotated organic domain warp + two irrational-angle rotations
        // so grass clumps flow naturally over hillsides with zero square-grid regularity.
        let warp = vec2<f32>(
            noise2(c_rot1 * 0.58 + vec2<f32>(3.1, 7.4)) - 0.5,
            noise2(c_rot2 * 0.58 + vec2<f32>(11.7, 2.3)) - 0.5,
        ) * 0.95;
        let p_org = sample_xy + warp;
        let rot1 = vec2<f32>(p_org.x * 0.8746 - p_org.y * 0.4848, p_org.x * 0.4848 + p_org.y * 0.8746);

        let b1 = blade_layer_aa(rot1, h_eff, taper, density * 0.58, fp, grazing, clump);
        var blades = b1.x;
        blade_hue = b1.y;
        // Second fine sub-blade layer fades smoothly out past 15u where blades are sub-pixel.
        let fine_w = 1.0 - smoothstep(11.0, 16.5, dist_eye);
        if (fine_w > 0.02 && fp * density < 0.62) {
            let rot2 = vec2<f32>(p_org.x * 0.2924 - p_org.y * 0.9563, p_org.x * 0.9563 + p_org.y * 0.2924);
            let b2 = blade_layer_aa(rot2 + vec2<f32>(17.3, 29.1), h_eff, taper, density * 0.91, fp, grazing, clump);
            let b2_cov = b2.x * (0.92 * fine_w);
            if (b2_cov > blades) {
                blades = b2_cov;
                blade_hue = b2.y;
            }
        }
        // Soft moss/turf undercoat on the lowest shell prevents isolated dark spots
        let undercoat = (1.0 - smoothstep(0.10, 0.32, h_eff)) * (0.42 + 0.28 * grazing) * (0.65 + 0.35 * clump_lo);
        alpha = max(blades, undercoat) * edge_fade;
    }

    if (alpha < 0.05) {
        discard;
    }

    let sun_dir = normalize(shell_u.sun_sway.xyz);
    let baked_luma = dot(in.color.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let shadow_vis = shadow_at(in.world, baked_luma);

    // Soft velvety root-to-tip AO (matching dark cave shadows without frosty bright floor clamping)
    let root_ao = mix(0.86, 1.16, pow(h, 0.72));
    let baked = max(in.color.rgb, vec3<f32>(0.05));
    var rgb = tex.rgb * baked * root_ao;

    if (is_velvet) {
        let sheen = pow(1.0 - ndv, 2.3) * 0.36 * (0.4 + 0.6 * h);
        rgb = rgb * mix(vec3<f32>(0.96), vec3<f32>(1.0) + (shell_u.tip_velvet.rgb - vec3<f32>(0.5)) * 0.45, h * 0.55) + tex.rgb * sheen;
    } else {
        // Subtle painterly blade variation (rich emerald shade vs sun-warmed golden tips)
        let hue_shift = mix(vec3<f32>(0.92, 1.02, 0.94), vec3<f32>(1.08, 1.03, 0.88), blade_hue);
        let tip_tint = mix(vec3<f32>(0.94, 0.98, 0.94), shell_u.tip_velvet.rgb, h * 0.72);
        let sun_wrap = clamp((dot(n, sun_dir) + 0.52) / 1.52, 0.0, 1.0);
        // Warm translucent backlit sun glow through curved grass tips
        let back_sun = pow(clamp(dot(-view, sun_dir), 0.0, 1.0), 3.0) * h * 0.42 * shadow_vis;
        let rim = pow(1.0 - ndv, 2.5) * 0.14 * h;
        let trample_shade = mix(1.0, 0.76, flatten * (1.0 - h * 0.4));
        rgb = rgb * hue_shift * tip_tint * trample_shade * (0.82 + 0.24 * sun_wrap)
            + rgb * (back_sun + rim) * vec3<f32>(1.18, 1.14, 0.72);
    }

    rgb *= shadow_vis;
    let fog = fog_amount(dist_eye);
    rgb = mix(rgb, camera.fog_color.rgb, fog);
    // Output smooth anti-aliased coverage in `alpha` for 4× MSAA alpha-to-coverage
    return vec4<f32>(rgb, clamp(alpha, 0.0, 1.0));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade_shell(in);
}

// Single-sample (1× DLSS/DLAA) entry point: spatio-temporal Interleaved Gradient
// Noise stochastic coverage so DLSS temporally resolves smooth sub-pixel grass blades
// without requiring 4× MSAA alpha-to-coverage.
@fragment
fn fs_main_1x(in: VertexOut) -> @location(0) vec4<f32> {
    let c = shade_shell(in);
    let ign = fract(52.9829189 * fract(dot(
        in.clip.xy + vec2<f32>(fract(camera.time.x * 1.73) * 19.0, fract(camera.time.x * 2.41) * 11.0),
        vec2<f32>(0.06711056, 0.00583715),
    )));
    if (c.a < 0.14 + 0.72 * ign) {
        discard;
    }
    return vec4<f32>(c.rgb, 1.0);
}
