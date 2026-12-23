// Modern water: a physically based surface in place of the original water
// texture. Waves come from layered gradient noise that drifts along the
// original's scroll direction, ripples from a simulated height field
// (ripples.wgsl), reflections from a mirrored render of the level, and the
// depth buffer gives how much water lies in front of what is behind, for
// absorption and shore foam. Output is premultiplied alpha, in gamma space
// like the rest of the level.

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    time: vec4<f32>,
    fog_color: vec4<f32>,
    fog: vec4<f32>,
    background: vec4<f32>,
    clip: vec4<f32>,
};

struct Material {
    scroll: vec4<f32>,
    params: vec4<u32>,
    // rgb: the water's colour, a: clarity (units seen into the water)
    water: vec4<f32>,
    // x: wave strength, y: 1.0 acid, z: 1.0 magic mirror portal / 2.0 alpine glacier ice, w: 1.0 glowing molten lava
    water2: vec4<f32>,
    wind: vec4<f32>,
    offset: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

struct Water {
    inv_view_proj: mat4x4<f32>,
    // xyz: normal, w: distance of the plane the reflection was rendered for
    reflect_plane: vec4<f32>,
    // xy: world position of the ripple field's corner, z: its size in
    // units, w: one texel in field coordinates
    ripples: vec4<f32>,
    // xy: viewport size in pixels, z: 1 when there is a reflection texture
    screen: vec4<f32>,
};

struct MoverTransform {
    model: mat4x4<f32>,
    normal: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> movers: array<MoverTransform>;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var tex0: texture_2d<f32>;
@group(1) @binding(2) var samp0: sampler;
@group(2) @binding(0) var<uniform> water: Water;
@group(2) @binding(1) var scene_depth: texture_depth_multisampled_2d;
@group(2) @binding(2) var reflection: texture_2d<f32>;
@group(2) @binding(3) var ripple_field: texture_2d<f32>;
@group(2) @binding(4) var linear_clamp: sampler;
@group(2) @binding(5) var scene_color: texture_2d<f32>;

// Farthest reverse-Z sample at pixel `px` (handles 4x MSAA and 1x DLSS identically).
fn load_scene_depth(px: vec2<i32>) -> f32 {
    let dims = vec2<i32>(water.screen.xy);
    let cpx = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    var d = textureLoad(scene_depth, cpx, 0);
    for (var i = 1; i < 4; i++) {
        d = min(d, textureLoad(scene_depth, cpx, i));
    }
    return d;
}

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
    @location(3) normal: vec3<f32>,
    @location(4) weights: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
    var out: VertexOut;
    var pos = v.position;
    var norm = v.normal;
    if (inst > 0u) {
        let mv = movers[inst];
        pos = (mv.model * vec4<f32>(pos, 1.0)).xyz;
        if (dot(norm, norm) > 1e-8) {
            let wn = (mv.normal * vec4<f32>(norm, 0.0)).xyz;
            let wn2 = dot(wn, wn);
            norm = select(vec3<f32>(0.0), wn * inverseSqrt(wn2), wn2 > 1e-8);
        }
    }
    out.clip = camera.view_proj * vec4<f32>(pos, 1.0);
    out.color = v.color;
    out.uv0 = v.uv0;
    out.world = pos;
    out.normal = norm;
    out.weights = v.weights;
    return out;
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

const GRAD16 = array<vec2<f32>, 16>(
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

// Integer-based 2D gradient hash with 16-entry unit-circle LUT: zero trig per corner
// (eliminates 64 cos/sin per water pixel) and immune to float32 precision collapse.
fn hash2(p: vec2<i32>) -> vec2<f32> {
    let h = pcg(bitcast<u32>(p.x) ^ pcg(bitcast<u32>(p.y) + 0x9e3779b9u));
    return GRAD16[h & 15u];
}

// Gradient noise with its derivatives: (value, d/dx, d/dy).
fn noised(p: vec2<f32>) -> vec3<f32> {
    let fl = floor(p);
    let i = vec2<i32>(fl);
    let f = p - fl;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let ga = hash2(i);
    let gb = hash2(i + vec2<i32>(1, 0));
    let gc = hash2(i + vec2<i32>(0, 1));
    let gd = hash2(i + vec2<i32>(1, 1));
    let va = dot(ga, f);
    let vb = dot(gb, f - vec2<f32>(1.0, 0.0));
    let vc = dot(gc, f - vec2<f32>(0.0, 1.0));
    let vd = dot(gd, f - vec2<f32>(1.0, 1.0));
    let value = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
    let d = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
        + du * (u.yx * (va - vb - vc + vd) + vec2<f32>(vb, vc) - va);
    return vec3<f32>(value, d);
}

// Slope (dh/dx, dh/dy) of the wave height at p, in units per unit.
// Each octave is rotated by a non-axis-aligned angle so swells never align to a grid.
// `footprint` is a pixel's size on the surface: waves smaller than a pixel
// fade out instead of flickering.
fn wave_slope(p: vec2<f32>, t: f32, footprint: f32) -> vec2<f32> {
    var slope = vec2<f32>(0.0);
    // Smooth natural wavelengths from ~6 units down to ~0.65, gently drifting (~3–6 deg surface tilt)
    var freqs = array<f32, 4>(0.16, 0.36, 0.78, 1.55);
    var amps = array<f32, 4>(0.26, 0.13, 0.060, 0.026);
    var drift = array<vec2<f32>, 4>(
        vec2<f32>(0.26, 0.11),
        vec2<f32>(-0.20, 0.29),
        vec2<f32>(0.38, -0.32),
        vec2<f32>(-0.48, -0.40),
    );
    var cos_a = array<f32, 4>(1.0, 0.8, 0.28, -0.352);
    var sin_a = array<f32, 4>(0.0, 0.6, 0.96, 0.936);
    for (var i = 0; i < 4; i++) {
        let visible = 1.0 - smoothstep(0.12, 0.42, freqs[i] * footprint);
        if (visible <= 0.001) {
            break;
        }
        let c = cos_a[i];
        let s = sin_a[i];
        let pr = vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
        let n = noised(pr * freqs[i] + drift[i] * t * freqs[i] * 1.45 + vec2<f32>(f32(i) * 19.7, f32(i) * 7.3));
        // rotate gradient back into world XY
        let g = vec2<f32>(c * n.y + s * n.z, -s * n.y + c * n.z);
        slope += g * amps[i] * freqs[i] * visible;
    }
    return slope;
}

// Waves carried along a flow (units per second) without stretching: two
// copies advected over overlapping cycles, cross-faded (single evaluation on still ponds).
fn flowing_slope(p: vec2<f32>, flow: vec2<f32>, t: f32, footprint: f32) -> vec2<f32> {
    if (dot(flow, flow) < 1e-4) {
        return wave_slope(p, t, footprint);
    }
    let cycle = 2.0;
    let a = fract(t / cycle);
    let b = fract(t / cycle + 0.5);
    let wa = 1.0 - abs(1.0 - 2.0 * a);
    let s0 = wave_slope(p - flow * a * cycle, t, footprint);
    let s1 = wave_slope(p - flow * b * cycle + vec2<f32>(7.1, 3.3), t, footprint);
    return s0 * wa + s1 * (1.0 - wa);
}

fn ripple_height(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(ripple_field, linear_clamp, uv, 0.0).x;
}

// Single Voronoi layer of animated boiling acid bubbles: each cell swells a
// glossy dome, then bursts into a glowing expanding ring.
// Returns (dome_height, ring_glow, dome_grad.x, dome_grad.y).
fn bubble_layer(p: vec2<f32>, t: f32, cell_scale: f32, speed: f32, seed_offset: u32) -> vec4<f32> {
    let q = p * cell_scale;
    let base = vec2<i32>(floor(q));
    var dome = 0.0;
    var ring = 0.0;
    var grad = vec2<f32>(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cell = base + vec2<i32>(dx, dy);
            let h0 = pcg(bitcast<u32>(cell.x) ^ pcg(bitcast<u32>(cell.y) + seed_offset));
            let h1 = pcg(h0 ^ 0x517cc1b7u);
            let h2 = pcg(h1 ^ 0x9e3779b9u);
            let h3 = pcg(h2 ^ 0x85ebca6bu);
            // ~58% of cells actively bubble so clusters feel organic, not grid-like.
            if ((h0 & 0xffu) > 148u) {
                continue;
            }
            let ox = 0.16 + 0.68 * (f32(h1 & 0xffffu) / 65535.0);
            let oy = 0.16 + 0.68 * (f32(h1 >> 16u) / 65535.0);
            let cycle = 1.9 + 1.8 * (f32(h2 & 0xffffu) / 65535.0);
            let phase0 = f32(h2 >> 16u) / 65535.0;
            let phase = fract(t * speed / cycle + phase0);
            let max_r = 0.17 + 0.16 * (f32(h3 & 0xffffu) / 65535.0);
            let center = vec2<f32>(cell) + vec2<f32>(ox, oy);
            let delta = q - center;
            let dist = length(delta);

            if (phase < 0.72) {
                // Swelling glossy bubble dome.
                let grow = phase / 0.72;
                let r = max_r * sin(grow * 1.5707963);
                if (dist < r && r > 0.005) {
                    let u = dist / r;
                    let h = sqrt(max(1.0 - u * u, 0.0)) * smoothstep(0.0, 0.18, grow);
                    if (h > dome) {
                        dome = h;
                        grad = (delta / max(dist, 1e-4)) * (u / max(h, 0.28)) * smoothstep(0.0, 0.18, grow);
                    }
                    // Bright glowing rim just before popping.
                    ring = max(ring, smoothstep(0.62, 0.96, u) * smoothstep(0.35, 0.72, grow) * 0.75);
                }
            } else if (phase < 0.96) {
                // Pop! Expanding toxic foam ring that fades cleanly.
                let pop = (phase - 0.72) / 0.24;
                let r_ring = max_r * (0.95 + 0.65 * pop);
                let width = 0.045 + 0.035 * (1.0 - pop);
                let band = 1.0 - smoothstep(0.0, width, abs(dist - r_ring));
                ring = max(ring, band * (1.0 - pop) * (1.0 - pop) * 1.25);
            }
        }
    }
    return vec4<f32>(dome, ring, grad.x, grad.y);
}

// Translucent glowing 3D witch-potion bubble rising from Bégoniax's boiling cauldron
// (tagged by `in.weights.y > 2.5`). Composites cleanly in the blended pass OVER the
// glowing cauldron waterline so the bubbling brew shines straight through the center.
fn shade_potion_bubble(in: VertexOut, t: f32, n_smooth: vec3<f32>, view: vec3<f32>) -> vec4<f32> {
    let normal = n_smooth;
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let rim = pow(1.0 - ndv, 2.25);

    // Swirling toxic-emerald to golden-chartreuse soap-film shimmer across the bubble skin.
    let swirl = 0.5 + 0.5 * (
        sin(normal.x * 5.2 + normal.z * 3.8 + t * 2.4) * cos(normal.y * 4.6 - t * 1.9)
    );
    let irid = mix(
        vec3<f32>(0.24, 1.15, 0.22),
        vec3<f32>(0.92, 1.55, 0.28),
        smoothstep(0.18, 0.85, swirl),
    );
    let core_tint = vec3<f32>(0.18, 0.72, 0.14);

    // Dual crisp glossy wet specular highlights (overhead key + warm hearth bounce).
    let key_dir = normalize(vec3<f32>(0.26, 0.20, 0.94));
    let fill_dir = normalize(vec3<f32>(-0.48, -0.34, 0.81));
    let spec_key = pow(max(dot(normal, normalize(key_dir + view)), 0.0), 220.0) * 2.6
        + pow(max(dot(normal, normalize(key_dir + view)), 0.0), 36.0) * 0.26;
    let spec_fill = pow(max(dot(normal, normalize(fill_dir + view)), 0.0), 110.0) * 0.95;

    let fade = clamp(in.color.a, 0.0, 1.0);
    let alpha = clamp((0.20 + 0.74 * rim + clamp(spec_key * 0.28, 0.0, 0.35)) * fade, 0.0, 0.96);
    var rgb = mix(core_tint, irid, 0.38 + 0.62 * rim) * (0.72 + 0.55 * rim);
    rgb += vec3<f32>(0.92, 1.48, 0.62) * spec_key + vec3<f32>(1.15, 0.92, 0.42) * spec_fill;
    var out_rgb = rgb * alpha;
    out_rgb = mix(out_rgb, fog_tint(in.world) * alpha, fog_amount(in.world));
    return vec4<f32>(out_rgb, alpha);
}

fn shade_acid(
    in: VertexOut,
    t: f32,
    n_geo: vec3<f32>,
    n_smooth: vec3<f32>,
    view: vec3<f32>,
    flow: vec2<f32>,
    slope: vec2<f32>,
    ripple: f32,
    footprint: f32,
    below: f32,
    thickness: f32,
) -> vec4<f32> {
    if (in.weights.y > 2.5) {
        return shade_potion_bubble(in, t, n_smooth, view);
    }
    let base_col = material.water.rgb;
    let drift = flow * 0.45 + vec2<f32>(0.22, -0.15);
    // 3D animated cauldron meshes encode height crest/trough contrast around 1.0 in `weights.y`
    // (standard flat acid pools carry `weights.y == 1.0` -> `boil_crest == 0.0`).
    let boil_crest = clamp(in.weights.y - 1.0, -0.45, 1.35);

    // Smooth triplanar blend so both horizontal pools (Knaaren acid, cauldron top)
    // and steep 3D curved splashes/thrown potion globs (`Swamp_60` `sfx/bouillasse.gf`)
    // boil cleanly without vertical coordinate stretching.
    let flat_w = smoothstep(0.35, 0.78, abs(n_smooth.z));
    let side_w = 1.0 - flat_w;

    // Domain-warped swirling toxic convection currents (thick viscous magma/acid look).
    let warp_uv = in.world.xy * 0.24 + drift * t * 0.18;
    let w1 = noised(warp_uv).yz;
    let w2 = noised(in.world.xy * 0.48 - drift * t * 0.24 + w1 * 0.85).yz;
    let swirl_p = in.world.xy * 0.34 + w1 * 0.65 + w2 * 0.35 + drift * t * 0.12;
    var swirl = noised(swirl_p).x * 0.5 + 0.5;
    var veins = pow(clamp(1.0 - abs(noised(swirl_p * 1.75 + vec2<f32>(t * 0.14, -t * 0.11)).x) * 2.4, 0.0, 1.0), 2.4);

    // Two rotated Voronoi scales of animated boiling & popping bubbles (distance-faded against aliasing).
    let b_vis_big = 1.0 - smoothstep(0.18, 0.55, footprint);
    let b_vis_small = 1.0 - smoothstep(0.07, 0.26, footprint);
    let p_rot = vec2<f32>(0.8 * in.world.x - 0.6 * in.world.y, 0.6 * in.world.x + 0.8 * in.world.y);
    var b_big = vec4<f32>(0.0);
    if (b_vis_big > 0.01) {
        b_big = bubble_layer(in.world.xy - drift * t * 0.22, t, 0.52, 1.0, 0x13579bdfu) * b_vis_big;
    }
    var b_small = vec4<f32>(0.0);
    if (b_vis_small > 0.01) {
        b_small = bubble_layer(p_rot + drift * t * 0.16, t, 1.15, 1.35, 0x2468ace1u) * b_vis_small;
    }

    var dome = max(b_big.x, b_small.x * 0.85);
    var pop_ring = clamp(b_big.y + b_small.y * 0.85, 0.0, 1.4);
    var bubble_grad = b_big.zw * 0.42 + vec2<f32>(0.8 * b_small.z + 0.6 * b_small.w, -0.6 * b_small.z + 0.8 * b_small.w) * 0.32;

    if (side_w > 0.01) {
        let horiz_n = normalize(vec3<f32>(n_smooth.x, n_smooth.y, 0.0) + vec3<f32>(1e-4, 0.0, 0.0));
        let ax = abs(horiz_n.y);
        let ay = abs(horiz_n.x);
        let w_sum = max(ax * ax + ay * ay, 1e-4);
        let wx = (ax * ax) / w_sum;
        let wy = (ay * ay) / w_sum;
        let sw_warp = fall_noised(in.world, wx, wy, 0.48, 0.42, -t * 0.95, vec2<f32>(0.0));
        let sw_n = fall_noised(in.world, wx, wy, 0.72, 0.62, -t * 1.45, sw_warp.yz * 0.55);
        let sw_vein = fall_noised(in.world, wx, wy, 1.25, 1.10, -t * 1.90 + 7.1, -sw_warp.yz * 0.35);
        let side_swirl = sw_n.x * 0.5 + 0.5;
        let side_veins = pow(clamp(1.0 - abs(sw_vein.x) * 2.2, 0.0, 1.0), 2.3);
        var b_side = vec4<f32>(0.0);
        if (b_vis_small > 0.01) {
            let side_p = vec2<f32>(in.world.x * 0.7071 + in.world.y * 0.7071, in.world.z - t * 0.65);
            b_side = bubble_layer(side_p, t, 1.05, 1.25, 0x369cf258u) * b_vis_small;
        }
        swirl = mix(swirl, side_swirl, side_w);
        veins = mix(veins, side_veins, side_w);
        dome = mix(dome, max(b_side.x, dome * 0.4), side_w);
        pop_ring = mix(pop_ring, clamp(b_side.y * 1.1, 0.0, 1.4), side_w);
        bubble_grad = mix(bubble_grad, b_side.zw * 0.48, side_w);
    }

    // Perturbed viscous acid normal combining smooth 3D animated curvature, GPU ripples, waves, and bubble domes.
    let flat_pert = vec3<f32>(-(slope * 0.85 + bubble_grad), 0.0);
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_smooth.z) > 0.92);
    let t_ax = normalize(cross(up_ref, n_smooth));
    let b_ax = cross(n_smooth, t_ax);
    let curved_pert = t_ax * (-bubble_grad.x) + b_ax * (-bubble_grad.y);
    let normal = normalize(mix(n_geo, n_smooth, 0.88) + mix(flat_pert, curved_pert, side_w));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.08 + 0.72 * pow(1.0 - ndv, 3.2), 0.08, 0.80);

    // Glossy toxic highlights (overhead key + secondary warm bounce so 3D boil domes gleam dynamically).
    let light_dir = normalize(vec3<f32>(0.24, 0.18, 0.95));
    let bounce_dir = normalize(vec3<f32>(-0.46, -0.32, 0.83));
    let ndh = max(dot(normal, normalize(light_dir + view)), 0.0);
    let ndh2 = max(dot(normal, normalize(bounce_dir + view)), 0.0);
    let crest_pos = max(boil_crest, 0.0);
    let spec = pow(ndh, 110.0) * (0.68 + dome * 1.15 + crest_pos * 0.55)
        + pow(ndh, 24.0) * (0.13 + crest_pos * 0.08)
        + pow(ndh2, 64.0) * (0.22 + crest_pos * 0.25);

    // Rich dark-jade depths -> vivid radioactive emerald -> incandescent chartreuse veins.
    let deep_col = base_col * vec3<f32>(0.08, 0.22, 0.10);
    let mid_col = base_col * vec3<f32>(0.52, 0.92, 0.34);
    let glow_col = vec3<f32>(0.58, 1.24, 0.14);
    let foam_col = vec3<f32>(0.78, 1.38, 0.28);

    // Rapid opaque extinction: completely hides canyon floors & submerged platform legs!
    let depth_fade = 1.0 - exp(-thickness / 0.24);
    let shore_edge = (1.0 - smoothstep(0.0, 0.65, below)) * smoothstep(0.0, 0.03, below) * flat_w;
    let shore_froth = shore_edge * smoothstep(0.28, 0.72, swirl + veins * 0.45);

    var rgb = mix(deep_col, mid_col, smoothstep(0.18, 0.82, swirl));
    // Sculpt 3D geometry troughs deeper and illuminate raised 3D boil blisters from within
    // without blowing out the cauldron center into flat white-yellow bloom.
    let trough = clamp(-boil_crest * 1.35, 0.0, 0.66);
    rgb = mix(rgb, deep_col * 0.52, trough);
    // Directional 3D wave slope shading makes heaving domes and craters read crisply in 3D.
    let slope_lit = clamp(0.76 + dot(n_smooth, light_dir) * 0.32 + dot(n_smooth, bounce_dir) * 0.14, 0.56, 1.24);
    rgb *= mix(1.0, slope_lit, clamp(abs(boil_crest) * 1.8 + 0.35 * step(0.01, abs(boil_crest)), 0.0, 1.0));
    rgb = mix(rgb, glow_col, clamp(veins * 0.56 + shore_edge * 0.44 + crest_pos * 0.22, 0.0, 0.86));

    // Subsurface glow inside raised 2D/3D bubble domes + popping acid rings + GPU ripple wakes!
    let dome_glow = dome * (0.48 + 0.40 * (1.0 - ndv)) + crest_pos * (0.28 + 0.34 * (1.0 - ndv));
    let ripple_glow = smoothstep(0.03, 0.22, ripple) * 0.85;
    rgb += glow_col * (dome_glow * 0.44 + ripple_glow * 0.52);
    rgb = mix(rgb, foam_col, clamp(pop_ring * 0.58 + shore_froth * 0.62 + smoothstep(0.68, 1.28, crest_pos) * 0.22, 0.0, 0.86));

    // Subtle green-tinted Fresnel sheen + specular highlights on bubbles and waves.
    let refl_tint = max(camera.fog_color.rgb * 0.42, vec3<f32>(0.06, 0.18, 0.06)) + vec3<f32>(0.06, 0.24, 0.05);
    rgb = mix(rgb, refl_tint, fresnel * 0.34) + vec3<f32>(0.78, 1.22, 0.40) * spec;

    // Fully opaque almost immediately away from the 2cm shoreline feather so nothing
    // underneath (canyon floors, submerged geometry) ever peeks through; curved 3D
    // cauldron mounds and airborne potion globs stay solid even near thin silhouettes.
    let alpha = clamp(max(smoothstep(0.0, 0.05, below), depth_fade), 0.0, 1.0);
    let pool_alpha = select(alpha, 1.0, below > 0.14);
    let solid_alpha = max(pool_alpha, smoothstep(0.05, 0.45, side_w) * 0.98);
    var out_rgb = rgb * solid_alpha;
    out_rgb = mix(out_rgb, fog_tint(in.world) * solid_alpha, fog_amount(in.world));
    return vec4<f32>(out_rgb, solid_alpha);
}

// Enchanted vertical magic mirror portal (`Swamp_60` Bégoniax's mirror): live planar
// reflection of Rayman and the room through gently rippling liquid glass, framed by
// iridescent violet-aqua-silver arcane wisps.
fn shade_mirror_portal(
    in: VertexOut,
    t: f32,
    n_smooth: vec3<f32>,
    view: vec3<f32>,
    screen_uv: vec2<f32>,
) -> vec4<f32> {
    // Solid polished temple mirror surface (`waves == 0.0`, e.g. `Flash_30` obsidian
    // mirror floors & mirror wall): crisp, un-rippled planar reflection blended over
    // the authored polished stone tile so reflection-only platforms read crystal-clear
    // in both Classic and Modern modes.
    if (material.water2.x < 0.01) {
        let base_tex = textureSample(tex0, samp0, in.uv0).rgb * max(in.color.rgb, vec3<f32>(0.38));
        let ndv = clamp(dot(n_smooth, view), 0.0, 1.0);
        let plane = water.reflect_plane;
        var reflected = base_tex * 0.55 + vec3<f32>(0.04, 0.07, 0.13);
        var has_refl = 0.0;
        if (water.screen.z > 0.0) {
            let plane_dist = abs(dot(plane.xyz, in.world) - plane.w);
            if (plane_dist < 2.6) {
                let sampled = textureSampleLevel(reflection, linear_clamp, clamp(screen_uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                let plane_w = 1.0 - smoothstep(0.4, 2.6, plane_dist);
                reflected = mix(reflected, sampled * 1.15, plane_w);
                has_refl = plane_w;
            }
        }
        let refl_w = mix(0.76, 0.94, pow(1.0 - ndv, 1.8)) * max(has_refl, 0.35);
        var rgb = mix(base_tex * 0.78, reflected, refl_w);
        if (camera.time.y > 0.5) {
            let light_dir = normalize(vec3<f32>(0.25, 0.35, 0.90));
            let spec = pow(max(dot(n_smooth, normalize(light_dir + view)), 0.0), 110.0) * 0.32;
            rgb += vec3<f32>(0.82, 0.91, 1.0) * spec;
        }
        rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
        return vec4<f32>(rgb, 1.0);
    }

    let m_right = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), n_smooth) + vec3<f32>(1e-4, 0.0, 0.0));
    let m_up = normalize(cross(n_smooth, m_right));
    let mp = vec2<f32>(dot(in.world, m_right), dot(in.world, m_up));

    // Gentle liquid-mercury swells + slow arcane dimensional ripples.
    let w1 = noised(mp * 0.42 + vec2<f32>(t * 0.18, -t * 0.26));
    let w2 = noised(mp * 0.95 + vec2<f32>(-t * 0.28, t * 0.34) + w1.yz * 0.35);
    let w3 = noised(mp * 1.90 + vec2<f32>(t * 0.42, t * 0.22));
    let grad = w1.yz * 0.48 + w2.yz * 0.34 + w3.yz * 0.18;

    let band = sin(mp.y * 1.15 - t * 2.1 + w1.x * 1.8);
    let band_d = cos(mp.y * 1.15 - t * 2.1 + w1.x * 1.8) * 0.22;
    let rip = vec2<f32>(grad.x, grad.y + band_d);

    let normal = normalize(n_smooth + m_right * (-rip.x * 0.18) + m_up * (-rip.y * 0.18));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.14 + 0.80 * pow(1.0 - ndv, 2.8), 0.14, 0.94);

    // Live planar reflection of Rayman & the candle-lit room with subtle chromatic dispersion.
    let plane = water.reflect_plane;
    var reflected = mix(vec3<f32>(0.10, 0.16, 0.30), vec3<f32>(0.36, 0.56, 0.78), clamp(w1.x * 0.5 + 0.5, 0.0, 1.0));
    if (water.screen.z > 0.0) {
        let plane_dist = abs(dot(plane.xyz, in.world) - plane.w);
        if (plane_dist < 2.6) {
            let offset = clamp(rip * 0.011, vec2<f32>(-0.028), vec2<f32>(0.028));
            let chroma = clamp(rip * 0.0022, vec2<f32>(-0.006), vec2<f32>(0.006));
            let uv_r = clamp(screen_uv + offset + chroma, vec2<f32>(0.002), vec2<f32>(0.998));
            let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
            let uv_b = clamp(screen_uv + offset - chroma, vec2<f32>(0.002), vec2<f32>(0.998));
            let sampled = vec3<f32>(
                textureSampleLevel(reflection, linear_clamp, uv_r, 0.0).r,
                textureSampleLevel(reflection, linear_clamp, uv_g, 0.0).g,
                textureSampleLevel(reflection, linear_clamp, uv_b, 0.0).b,
            );
            let plane_w = 1.0 - smoothstep(0.4, 2.6, plane_dist);
            reflected = mix(reflected, sampled, plane_w);
        }
    }

    // Iridescent silver-aqua-violet arcane wisps & crisp mirror highlights.
    let swirl = clamp(w1.x * 0.45 + w2.x * 0.35 + band * 0.20, -1.0, 1.0) * 0.5 + 0.5;
    let portal_tint = mix(vec3<f32>(0.34, 0.68, 0.94), vec3<f32>(0.76, 0.54, 1.00), swirl);
    let wisp = pow(clamp(1.0 - abs(w2.x) * 2.1, 0.0, 1.0), 2.4) * (0.45 + 0.55 * swirl);

    let light_dir = normalize(vec3<f32>(0.25, 0.35, 0.90));
    let half_v = normalize(light_dir + view);
    let ndh = max(dot(normal, half_v), 0.0);
    let spec = pow(ndh, 140.0) * 1.15 + pow(ndh, 28.0) * 0.22;

    let aura_mix = clamp(0.12 + fresnel * 0.26 + wisp * 0.14, 0.12, 0.46);
    var rgb = mix(reflected * vec3<f32>(0.94, 0.98, 1.05), portal_tint, aura_mix);
    rgb += portal_tint * wisp * 0.22 + vec3<f32>(0.88, 0.94, 1.0) * spec;

    let alpha = 0.96;
    var out_rgb = rgb * alpha;
    out_rgb = mix(out_rgb, fog_tint(in.world) * alpha, fog_amount(in.world));
    return vec4<f32>(out_rgb, alpha);
}

// Molten bubbling volcanic lava for Hoodlum Headquarters / Factory levels
// (`fact_22`, `fact_34`, `fact_40`, `fact_50`, `fact_55`): slow churning obsidian
// crust plates cracking into incandescent HDR magma fissures, swelling & bursting
// molten lava bubbles, sizzling contact shorelines, and interactive ripple wakes.
fn shade_lava(
    in: VertexOut,
    t: f32,
    n_geo: vec3<f32>,
    n_smooth: vec3<f32>,
    view: vec3<f32>,
    flow: vec2<f32>,
    slope: vec2<f32>,
    ripple: f32,
    footprint: f32,
    below: f32,
    thickness: f32,
) -> vec4<f32> {
    let drift = flow * 0.55 + vec2<f32>(0.16, -0.11);
    let flat_w = smoothstep(0.35, 0.78, abs(n_smooth.z));
    let side_w = 1.0 - flat_w;

    // Thick viscous tectonic magma convection: dark volcanic crust plates drifting
    // apart over searing glowing magma fissures.
    let warp_uv = in.world.xy * 0.14 + drift * t * 0.12;
    let w1 = noised(warp_uv).yz;
    let w2 = noised(in.world.xy * 0.28 - drift * t * 0.16 + w1 * 0.95).yz;
    let magma_p = in.world.xy * 0.20 + w1 * 0.75 + w2 * 0.42 + drift * t * 0.08;
    var cells = noised(magma_p).x * 0.5 + 0.5;
    var crack_n = abs(noised(magma_p * 1.65 + vec2<f32>(t * 0.07, -t * 0.06)).x);
    var fissures = pow(clamp(1.0 - crack_n * 2.35, 0.0, 1.0), 2.2);
    var fine_cracks = pow(clamp(1.0 - abs(noised(magma_p * 3.4 - vec2<f32>(t * 0.11, t * 0.09)).x) * 2.6, 0.0, 1.0), 2.8);

    // Two Voronoi scales of swelling & popping molten magma blisters (distance-faded).
    let b_vis_big = 1.0 - smoothstep(0.24, 0.68, footprint);
    let b_vis_small = 1.0 - smoothstep(0.10, 0.34, footprint);
    let p_rot = vec2<f32>(0.8 * in.world.x - 0.6 * in.world.y, 0.6 * in.world.x + 0.8 * in.world.y);
    var b_big = vec4<f32>(0.0);
    if (b_vis_big > 0.01) {
        b_big = bubble_layer(in.world.xy - drift * t * 0.14, t, 0.30, 0.72, 0x7a2b5193u) * b_vis_big;
    }
    var b_small = vec4<f32>(0.0);
    if (b_vis_small > 0.01) {
        b_small = bubble_layer(p_rot + drift * t * 0.11, t, 0.74, 1.08, 0x4c9e2f1bu) * b_vis_small;
    }

    // Smooth pouring-stream blend (`in.weights.y` transitions `2.0 -> 1.02` across
    // the curved impact meniscus) so pouring spouts suppress circular flat-pool bubble
    // disks and transition seamlessly from rushing arc-length filaments into the flat
    // churning lava pool underneath with zero seam or angle break.
    let is_pour_mesh = in.weights.y > 1.005;
    let pour_w = clamp((in.weights.y - 1.02) / 0.98, 0.0, 1.0);
    let bubble_mask = flat_w * flat_w * (1.0 - pour_w);
    var dome = max(b_big.x, b_small.x * 0.85) * bubble_mask;
    var pop_ring = clamp(b_big.y + b_small.y * 0.90, 0.0, 1.5) * bubble_mask;
    var bubble_grad = (b_big.zw * 0.48 + vec2<f32>(0.8 * b_small.z + 0.6 * b_small.w, -0.6 * b_small.z + 0.8 * b_small.w) * 0.34) * bubble_mask;

    let non_pour_side = side_w * (1.0 - pour_w);
    if (non_pour_side > 0.01) {
        let horiz_n = normalize(vec3<f32>(n_smooth.x, n_smooth.y, 0.0) + vec3<f32>(1e-4, 0.0, 0.0));
        let ax = abs(horiz_n.y);
        let ay = abs(horiz_n.x);
        let w_sum = max(ax * ax + ay * ay, 1e-4);
        let wx = (ax * ax) / w_sum;
        let wy = (ay * ay) / w_sum;
        let sw_warp = fall_noised(in.world, wx, wy, 0.60, 0.16, t * 2.6, vec2<f32>(0.0));
        let sw_cell = fall_noised(in.world, wx, wy, 1.35, 0.24, t * 4.4, sw_warp.yz * 0.48);
        let sw_fis = fall_noised(in.world, wx, wy, 2.25, 0.36, t * 6.0 + 5.2, -sw_warp.yz * 0.32);
        let side_cells = sw_cell.x * 0.5 + 0.5;
        let side_fis = pow(clamp(1.0 - abs(sw_fis.x) * 2.0, 0.0, 1.0), 1.65);
        cells = mix(cells, side_cells, non_pour_side);
        fissures = mix(fissures, side_fis, non_pour_side);
        bubble_grad = mix(bubble_grad, sw_cell.yz * 0.22 + sw_fis.yz * 0.14, non_pour_side);
    }

    if (pour_w > 0.005) {
        // Seamless 360-degree cylindrical arc-length flow (`uv0.x` = circumference,
        // `uv0.y` = arc length, `uv1.x` = spout exit speed) running continuously from
        // deep inside the furnace pipe, down the parabolic arc, and radially outward
        // across the curved impact meniscus into the lava lake.
        let ang = in.uv0.x * 6.2831853;
        let ca = cos(ang);
        let sa = sin(ang);
        let c_wx = sa * sa;
        let c_wy = ca * ca;
        let spd = clamp(in.weights.x, 0.85, 2.0);
        let vf = in.uv0.y;
        let pw_a = noised(vec2<f32>(ca * 1.10, vf * 0.48 - t * 2.0 * spd));
        let pw_b = noised(vec2<f32>(sa * 1.10, vf * 0.48 - t * 2.0 * spd + 11.3));
        let p_warp = pw_a.yz * c_wx + pw_b.yz * c_wy;
        let pc_a = noised(vec2<f32>(ca * 1.65, vf * 0.72 - t * 3.4 * spd) + p_warp * 0.42);
        let pc_b = noised(vec2<f32>(sa * 1.65, vf * 0.72 - t * 3.4 * spd + 11.3) + p_warp * 0.42);
        let p_cell = pc_a * c_wx + pc_b * c_wy;
        let pf_a = noised(vec2<f32>(ca * 2.45, vf * 1.05 - t * 4.8 * spd + 3.7) - p_warp * 0.30);
        let pf_b = noised(vec2<f32>(sa * 2.45, vf * 1.05 - t * 4.8 * spd + 15.0) - p_warp * 0.30);
        let p_fis = pf_a * c_wx + pf_b * c_wy;
        let pour_cells = p_cell.x * 0.5 + 0.5;
        let pour_fis = pow(clamp(1.0 - abs(p_fis.x) * 2.0, 0.0, 1.0), 1.65);
        cells = mix(cells, pour_cells, pour_w);
        fissures = mix(fissures, pour_fis, pour_w);
        fine_cracks *= (1.0 - pour_w);
        bubble_grad = mix(bubble_grad, p_cell.yz * 0.22 + p_fis.yz * 0.14, pour_w);
    }

    // Perturbed viscous magma normal combining surface swells, crust ridges, and bubble domes.
    let flat_pert = vec3<f32>(-(slope * 0.65 + bubble_grad + w2 * 0.18), 0.0);
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_smooth.z) > 0.92);
    let t_ax = normalize(cross(up_ref, n_smooth));
    let b_ax = cross(n_smooth, t_ax);
    let curved_pert = t_ax * (-bubble_grad.x) + b_ax * (-bubble_grad.y);
    let normal = normalize(mix(n_geo, n_smooth, mix(0.82, 0.96, pour_w)) + mix(flat_pert, curved_pert, side_w));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.06 + 0.65 * pow(1.0 - ndv, 3.0), 0.06, 0.72);

    // Hot glowing shoreline strictly along pilings, stone trench walls, and pipes + interactive ripple flares.
    let shore_edge = (1.0 - smoothstep(0.0, 0.34, below)) * smoothstep(0.0, 0.03, below) * flat_w;
    let ripple_flare = smoothstep(0.025, 0.20, ripple) * 0.85;
    let breathe = 0.06 * sin(t * 1.65 + cells * 5.0);

    // Temperature field (0.0 = dark cooled volcanic crust, 1.0+ = blazing white-yellow magma core).
    let crust_open = smoothstep(0.32, 0.86, cells);
    let bubble_heat = dome * (0.48 + 0.35 * (1.0 - ndv)) + pop_ring * 0.72;
    let heat = clamp(
        crust_open * 0.44
        + fissures * 0.72
        + fine_cracks * 0.32
        + bubble_heat
        + shore_edge * 0.36
        + ripple_flare
        + max(side_w, pour_w * 0.88) * 0.36
        + breathe,
        0.0,
        1.35,
    );

    // Physical blackbody magma color ramp (HDR > 1.0 feeds bloom for real furnace glow).
    let crust_col = vec3<f32>(0.11, 0.025, 0.02);
    let crimson_col = vec3<f32>(0.88, 0.07, 0.015);
    let orange_col = vec3<f32>(1.72, 0.42, 0.03);
    let yellow_col = vec3<f32>(2.45, 1.48, 0.24);
    let core_col = vec3<f32>(2.95, 2.45, 1.25);

    var rgb = mix(crust_col, crimson_col, smoothstep(0.10, 0.36, heat));
    rgb = mix(rgb, orange_col, smoothstep(0.34, 0.66, heat));
    rgb = mix(rgb, yellow_col, smoothstep(0.64, 0.96, heat));
    rgb = mix(rgb, core_col, smoothstep(0.94, 1.32, heat));

    // Glossy obsidian sheen on cooled crust plates & hot specular highlights on bubble domes.
    let light_dir = normalize(vec3<f32>(0.22, 0.18, 0.96));
    let half_v = normalize(light_dir + view);
    let ndh = max(dot(normal, half_v), 0.0);
    let spec = pow(ndh, 72.0) * (0.35 + dome * 1.15) + pow(ndh, 18.0) * 0.14;
    let crust_mask = 1.0 - smoothstep(0.18, 0.55, heat);
    rgb += vec3<f32>(1.35, 0.55, 0.18) * (spec + fresnel * 0.22 * crust_mask);

    // Molten volcanic lava lakes stay completely opaque rock/magma (`water2.w == 1.0`) —
    // never fade translucent near submerged crates or pillars. Synthetic pouring-stream
    // outer meniscus aprons (`is_pour_mesh`) feather `in.color.a`, while per-vertex
    // weighted lava channels (`water2.w > 1.5`, e.g. `Tower_10` `tow_waterfx.gf`
    // `layer0_op == 1`) smoothly fade along their authored `blend_weights[0]` border strip.
    let weighted_lava_alpha = select(1.0, smoothstep(0.0, 0.35, clamp(in.weights.x, 0.0, 1.0)), material.water2.w > 1.5);
    let lava_alpha = select(weighted_lava_alpha, clamp(in.color.a, 0.0, 1.0), is_pour_mesh);
    let out_rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world) * 0.72);
    return vec4<f32>(out_rgb * lava_alpha, lava_alpha);
}

// Triplanar vertical-falling gradient noise sampled purely from continuous world
// coordinates (X,Z) and (Y,Z) blended by the smooth normal so curved waterfall
// quads NEVER exhibit diagonal triangle seams.
fn fall_noised(world: vec3<f32>, wx: f32, wy: f32, fx: f32, fz: f32, z_off: f32, warp: vec2<f32>) -> vec3<f32> {
    let a = noised(vec2<f32>(world.x * fx + warp.x, world.z * fz + z_off + warp.y));
    let b = noised(vec2<f32>(world.y * fx + warp.x + 17.3, world.z * fz + z_off + warp.y));
    return a * wx + b * wy;
}

// Swirling, richly textured rushing waterfall curtain for steep/vertical water
// surfaces (`abs(n_smooth.z) < 0.68`): combines dual-scrolled original water
// texture grain with multi-scale fine vertical falling filaments, glassy
// depth-graded cerulean translucency, crisp specular glints, and soft contact
// foam where the curtain meets rock rims or splash pools.
fn shade_waterfall(
    in: VertexOut,
    t: f32,
    n_smooth: vec3<f32>,
    view: vec3<f32>,
    original: vec3<f32>,
    footprint: f32,
    below: f32,
    thickness: f32,
) -> vec4<f32> {
    // Smooth horizontal normal & tangent from interpolated vertex normal (zero
    // per-triangle discontinuity across non-planar waterfall quads).
    let horiz_n = normalize(vec3<f32>(n_smooth.x, n_smooth.y, 0.0) + vec3<f32>(1e-4, 0.0, 0.0));
    let across = vec3<f32>(-horiz_n.y, horiz_n.x, 0.0);
    let ax = abs(horiz_n.y);
    let ay = abs(horiz_n.x);
    let w_sum = max(ax * ax + ay * ay, 1e-4);
    let wx = (ax * ax) / w_sum;
    let wy = (ay * ay) / w_sum;
    let fall_speed = 7.4;

    // Gentle large-scale curl warp + 3 fine-to-medium vertical falling stream octaves
    // so the water curtain reads as crisp rushing liquid sheets rather than broad flat bands.
    let warp_n = fall_noised(in.world, wx, wy, 0.48, 0.16, t * 2.1, vec2<f32>(0.0));
    let vis2 = 1.0 - smoothstep(0.14, 0.45, footprint);
    let vis3 = 1.0 - smoothstep(0.05, 0.22, footprint);
    let n1 = fall_noised(in.world, wx, wy, 1.45, 0.28, t * fall_speed * 0.26, vec2<f32>(warp_n.x * 0.42, 0.0));
    let n2 = fall_noised(in.world, wx, wy, 3.10, 0.56, t * fall_speed * 0.44 + 13.7, vec2<f32>(-warp_n.y * 0.28, 0.0)) * vis2;
    let n3 = fall_noised(in.world, wx, wy, 6.20, 1.08, t * fall_speed * 0.68 - 5.3, vec2<f32>(warp_n.z * 0.18, 0.0)) * vis3;

    // Dual counter-scrolled samples of the level's flowing water texture (`tex0`, e.g.
    // `wood_water02.gf`) warped by the stream turbulence so crisp rushing water texture
    // detail travels continuously down the waterfall curtain.
    let uv_base = in.uv0;
    let uv_a = uv_base * vec2<f32>(1.65, 1.45) + vec2<f32>(warp_n.x * 0.065, -t * 0.68);
    let uv_b = uv_base * vec2<f32>(2.95, 2.35) + vec2<f32>(-warp_n.y * 0.045 + 0.37, -t * 1.08);
    let tex_a = textureSample(tex0, samp0, uv_a).rgb;
    let tex_b = textureSample(tex0, samp0, uv_b).rgb;
    let tex_flow = mix(tex_a, tex_b, 0.46);
    let tex_luma = clamp(dot(tex_flow, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    let orig_lum = clamp(dot(original, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    // High-contrast flowing caustic/strand pattern derived from the scrolling water texture
    let tex_strands = smoothstep(0.32, 0.78, tex_luma * 0.72 + orig_lum * 0.28);

    // Fine slender falling water ribbons & aerated whitewater threads (no chunky sine bands).
    let stream_base = n1.x * 0.5 + 0.5;
    let fine_streaks = (n2.x * 0.58 + n3.x * 0.42) * 0.5 + 0.5;
    let filament1 = pow(clamp(1.0 - abs(n1.x) * 2.4, 0.0, 1.0), 3.4);
    let filament2 = pow(clamp(1.0 - abs(n2.x) * 2.6, 0.0, 1.0), 3.2) * vis2;
    let filament3 = pow(clamp(1.0 - abs(n3.x) * 2.4, 0.0, 1.0), 2.8) * vis3;
    let froth = smoothstep(0.62, 0.90, stream_base * 0.45 + fine_streaks * 0.35 + tex_strands * 0.32);
    let streak_foam = clamp(filament1 * 0.28 + filament2 * 0.42 + filament3 * 0.34 + froth * 0.50 + tex_strands * 0.22, 0.0, 1.0);

    // Extra billowing churn & frothy edge blend where the water curtain meets stone rims or pools.
    let impact_foam = (1.0 - smoothstep(0.0, 1.35, below)) * smoothstep(0.0, 0.03, below);
    let splash_churn = impact_foam * (0.52 + 0.48 * fine_streaks);
    let foam = clamp(streak_foam * 0.62 + splash_churn * 0.88, 0.0, 0.96);

    // Crisp multi-scale liquid normal perturbation along the curtain tangent & vertical fall.
    let du = n1.y * 0.26 + n2.y * 0.24 + n3.y * 0.18 + (tex_luma - 0.5) * 0.35;
    let dv = n1.z * 0.16 + n2.z * 0.14 + n3.z * 0.10;
    let normal = normalize(horiz_n + across * (-du * 0.68) + vec3<f32>(0.0, 0.0, -dv * 0.46));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.12 + 0.74 * pow(1.0 - ndv, 3.0), 0.12, 0.86);

    // Sparkling sunlit specular glints dancing down the rushing water filaments.
    let light_dir = normalize(vec3<f32>(0.32, 0.24, 0.91));
    let half_v = normalize(light_dir + view);
    let ndh = max(dot(normal, half_v), 0.0);
    let sparkle = (pow(ndh, 140.0) * 1.15 + pow(ndh, 28.0) * 0.28) * (0.35 + 0.65 * streak_foam);

    // Deep glassy emerald-cerulean water body tinted by the scrolling water texture + sunlit foam.
    let light = max(in.color.rgb, vec3<f32>(0.38, 0.48, 0.60));
    let deep_aqua = mix(material.water.rgb * 0.52, vec3<f32>(0.06, 0.34, 0.56), 0.50);
    let bright_aqua = mix(material.water.rgb * 1.18, vec3<f32>(0.26, 0.72, 0.90), 0.50);
    let tex_color_hint = mix(vec3<f32>(0.76, 0.90, 0.98), clamp(tex_flow * 1.45, vec3<f32>(0.28), vec3<f32>(1.25)), 0.48);
    let water_body = mix(deep_aqua, bright_aqua, clamp(stream_base * 0.45 + fine_streaks * 0.35 + tex_strands * 0.35, 0.0, 1.0)) * light * tex_color_hint;

    let sky_tint = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.34, 0.54, 0.74));
    let foam_col = mix(vec3<f32>(0.76, 0.92, 0.98), vec3<f32>(0.97, 0.99, 1.0), clamp(streak_foam * 0.8 + filament2 * 0.35, 0.0, 1.0)) * (0.58 + 0.54 * light);

    let depth_body = clamp(1.0 - exp(-thickness / 2.6), 0.34, 0.82);
    let body_rgb = mix(water_body, sky_tint * 0.95, fresnel * 0.46);
    var rgb = mix(body_rgb, foam_col, foam) + vec3<f32>(0.90, 0.98, 1.0) * sparkle;

    // Translucent in clear rushing troughs so rocks/cave behind peek through, opaque on whitewater streaks.
    let edge_soft = smoothstep(0.0, 0.10, below);
    let alpha = clamp((mix(depth_body, 0.95, foam) + fresnel * 0.14) * mix(0.65, 1.0, edge_soft), 0.36, 0.96);
    var out_rgb = rgb * alpha;
    out_rgb = mix(out_rgb, fog_tint(in.world) * alpha, fog_amount(in.world));
    return vec4<f32>(out_rgb, alpha);
}

fn fog_amount(world: vec3<f32>) -> f32 {
    if (material.fog_color.a < -0.5) {
        return 0.0;
    }
    let use_mat = material.fog_color.a > 0.5;
    if (!use_mat && camera.fog_color.a == 0.0) {
        return 0.0;
    }
    let to_pt = world - camera.eye.xyz;
    let d = length(to_pt);
    let f = select(camera.fog, material.fog_params, use_mat);
    var t = select(0.0, 1.0, d >= f.x);
    if (f.y > f.x) {
        t = clamp((d - f.x) / (f.y - f.x), 0.0, 1.0);
    }
    var amount = mix(f.z, f.w, t);
    if (camera.time.y > 0.5 && f.w > 0.01) {
        let ray_up = to_pt.z / max(d, 0.001);
        let sky_clear = 1.0 - smoothstep(0.08, 0.36, ray_up);
        let far_ref = max(f.y, 120.0);
        let dist_mist = smoothstep(max(f.x, 24.0), far_ref, d);
        let below_eye = clamp((camera.eye.z - world.z + 4.0) / 36.0, 0.0, 1.0);
        let valley_mist = dist_mist * below_eye * sky_clear * (0.18 * f.w);
        amount = min(amount + valley_mist * (1.0 - amount), max(f.w, 0.85));
    }
    return amount;
}

fn fog_tint(world: vec3<f32>) -> vec3<f32> {
    let use_mat = material.fog_color.a > 0.5;
    let base_rgb = select(camera.fog_color.rgb, material.fog_color.rgb, use_mat);
    let same_zone = !use_mat || length(material.fog_color.rgb - camera.fog_color.rgb) < 0.04;
    if (camera.time.y > 0.5 && same_zone && camera.background.a > 0.5) {
        let bg_luma = dot(camera.background.rgb, vec3<f32>(0.299, 0.587, 0.114));
        if (bg_luma > 0.04) {
            let d = distance(world, camera.eye.xyz);
            let f = select(camera.fog, material.fog_params, use_mat);
            let far_ref = max(f.y, 120.0);
            return mix(base_rgb, camera.background.rgb, smoothstep(far_ref * 0.55, far_ref * 1.15, d) * 0.65);
        }
    }
    return base_rgb;
}

// Opaque depth-writing fragment entry point for solid polished planar mirrors
// (`Flash_30` mirror floors & walls: `portal && waves == 0.0`). Does not read
// `scene_depth` or `ripples`, allowing `depth_write_enabled = true` so DLSS
// motion vectors, Bokeh DoF auto-focus, godrays, and particles receive true
// floor/wall depth, and never multiplies by `edge_mask` (CPA's `blend_weights = 0.3`
// on `Ipo2` mirrors means 30% stone tile over 70% reflection, not 70% void!).
@fragment
fn fs_solid_mirror(in: VertexOut) -> @location(0) vec4<f32> {
    let t = camera.time.x;
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    var n_geo = normalize(cross(dpx, dpy));
    let view = normalize(camera.eye.xyz - in.world);
    if (dot(n_geo, view) < 0.0) {
        n_geo = -n_geo;
    }
    var n_smooth = n_geo;
    if (dot(in.normal, in.normal) > 0.001) {
        n_smooth = normalize(in.normal);
        if (dot(n_smooth, view) < 0.0) {
            n_smooth = -n_smooth;
        }
    }
    let screen_uv = in.clip.xy / water.screen.xy;
    return shade_mirror_portal(in, t, n_smooth, view, screen_uv);
}

// Voronoi cell edge-distance fracture helper for alpine glacier ice (`F2 - F1`, cell hash).
fn glacier_cracks(p: vec2<f32>) -> vec2<f32> {
    let fl = floor(p);
    let ip = vec2<i32>(fl);
    let f = p - fl;
    var f1 = 8.0;
    var f2 = 8.0;
    var id = 0.0;
    for (var j: i32 = -1; j <= 1; j = j + 1) {
        for (var i: i32 = -1; i <= 1; i = i + 1) {
            let cell = ip + vec2<i32>(i, j);
            let h = pcg(bitcast<u32>(cell.x) * 374761393u ^ pcg(bitcast<u32>(cell.y) * 668265263u + 0x9e3779b9u));
            let ox = f32(h & 0xffffu) / 65535.0;
            let oy = f32((h >> 16u) & 0xffffu) / 65535.0;
            let jitter = vec2<f32>(0.12 + ox * 0.76, 0.12 + oy * 0.76);
            let dvec = vec2<f32>(f32(i), f32(j)) + jitter - f;
            let d = length(dvec);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                id = ox;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return vec2<f32>(f2 - f1, id);
}

// Procedural 3D parallax-refracted inclusions embedded inside flat glacier ice sheets
// (`mount_50` frozen river & `mount_4x` glacier tunnel):
// - Sparse, organic frozen alpine fish (trout, golden perch, sapphire ice-fish, Arctic char)
// - Lake Baikal-style stacked frozen air-bubble columns suspended at multiple depths
// Returns `(rgb, alpha)`.
fn glacier_frozen_fish(ice_p: vec2<f32>, parallax_dir: vec2<f32>) -> vec4<f32> {
    let cell_s = 4.6;
    // Base parallax shift places inclusions ~0.44u underneath the ice surface
    // (below surface fractures so cracks visibly pass over them as the camera moves).
    let base_p = ice_p + parallax_dir * 0.44;
    let cell_f = base_p / cell_s;
    let cid = vec2<i32>(floor(cell_f));
    let h0 = pcg(bitcast<u32>(cid.x) * 374761393u ^ pcg(bitcast<u32>(cid.y) * 668265263u + 0x27d4eb2du));
    let roll = h0 & 255u;
    let h1 = pcg(h0 ^ 0x9e3779b9u);
    let h2 = pcg(h1 ^ 0x85ebca6bu);

    // ~24% of cells hold a stacked Lake Baikal-style frozen trapped-air bubble column at 3 depths.
    if (roll >= 104u && roll < 166u) {
        let jitter = vec2<f32>(
            f32((h0 >> 8u) & 255u) / 255.0,
            f32((h0 >> 16u) & 255u) / 255.0,
        ) * 0.44 + vec2<f32>(0.28);
        let center = (vec2<f32>(cid) + jitter) * cell_s;
        var b_alpha = 0.0;
        var b_col = vec3<f32>(0.0);
        // Three vertically stacked frozen gas pockets at increasing depth inside the slab
        for (var k = 0; k < 3; k = k + 1) {
            let kf = f32(k);
            let kh = pcg(h1 + u32(k) * 0x45d9f3bu);
            let wob = vec2<f32>(
                f32(kh & 255u) / 255.0 - 0.5,
                f32((kh >> 8u) & 255u) / 255.0 - 0.5,
            ) * 0.34;
            let depth_k = 0.22 + kf * 0.26;
            let bp = (ice_p + parallax_dir * depth_k) - (center + wob);
            let rad = (0.14 + 0.14 * (f32((kh >> 16u) & 255u) / 255.0)) * (1.0 - kf * 0.18);
            let dist = length(bp);
            let disc = 1.0 - smoothstep(rad * 0.55, rad, dist);
            let rim = smoothstep(rad * 0.45, rad * 0.85, dist) * (1.0 - smoothstep(rad * 0.85, rad * 1.12, dist));
            let layer_a = (disc * 0.48 + rim * 0.52) * (0.78 - kf * 0.18);
            let tint_k = mix(vec3<f32>(0.90, 0.97, 1.00), vec3<f32>(0.42, 0.82, 0.96), kf * 0.42);
            b_col += tint_k * layer_a;
            b_alpha = max(b_alpha, layer_a);
        }
        return vec4<f32>(b_col / max(b_alpha, 0.001), clamp(b_alpha, 0.0, 0.72));
    }

    // ~40% of cells hold a frozen alpine fish; the rest stay clear crystal glacier ice.
    if (roll >= 104u) {
        return vec4<f32>(0.0);
    }

    // Keep fish center well inside cell [0.33..0.67] so fish silhouettes never touch cell borders.
    let jitter = vec2<f32>(
        f32((h0 >> 8u) & 255u) / 255.0,
        f32((h0 >> 16u) & 255u) / 255.0,
    ) * 0.34 + vec2<f32>(0.33);
    let center = (vec2<f32>(cid) + jitter) * cell_s;
    // Slight per-fish extra depth variation (±0.14u) for multi-depth frozen layering.
    let depth_var = (f32((h0 >> 24u) & 255u) / 255.0 - 0.5) * 0.28;
    let q = (base_p + parallax_dir * depth_var) - center;

    // Random 360° swim direction + varied length (0.88..1.46u) + natural S-curve swim posture.
    let ang = f32(h1 & 1023u) / 1023.0 * 6.283185;
    let ca = cos(ang);
    let sa = sin(ang);
    let sc = 0.88 + f32((h1 >> 10u) & 255u) / 255.0 * 0.58;
    let rot = vec2<f32>(q.x * ca + q.y * sa, -q.x * sa + q.y * ca) / sc;
    if (dot(rot, rot) > 0.74) {
        return vec4<f32>(0.0);
    }
    let bend = (f32((h1 >> 18u) & 255u) / 255.0 - 0.5) * 0.34;
    let lx = rot.x;
    let ly = rot.y - bend * lx * (lx + 0.16);
    let aly = abs(ly);

    // 1. Sleek fusiform alpine trout body (`lx in [-0.46..+0.50]`, streamlined shoulders & narrow peduncle).
    let u = clamp((lx + 0.46) / 0.96, 0.0, 1.0);
    let body_w = 0.175 * pow(max(sin(u * 3.14159265), 0.0), 0.72) * (0.56 + 0.70 * smoothstep(0.0, 0.72, u));
    let in_x = smoothstep(-0.48, -0.43, lx) * (1.0 - smoothstep(0.48, 0.52, lx));
    let body_mask = (1.0 - smoothstep(body_w - 0.018, body_w + 0.018, aly)) * in_x;

    // 2. Classic forked V-notch caudal (tail) fin (`lx in [-0.78..-0.42]`).
    let tv = clamp((-0.42 - lx) / 0.35, 0.0, 1.0);
    let tail_outer = 0.036 + tv * 0.215;
    let tail_notch = max(0.0, (tv - 0.34) * 0.28);
    let tail_x = smoothstep(-0.78, -0.72, lx) * (1.0 - smoothstep(-0.44, -0.39, lx));
    let tail_mask = tail_x
        * (1.0 - smoothstep(tail_outer - 0.018, tail_outer + 0.018, aly))
        * smoothstep(tail_notch - 0.022, tail_notch + 0.022, aly);

    // 3. Swept-back pectoral side fins (`lx in [-0.08..+0.20]`) for crisp natural silhouette.
    let pv = clamp((0.20 - lx) / 0.28, 0.0, 1.0);
    let pec_outer = body_w + sin(pv * 3.14159265) * 0.165 * (0.45 + 0.55 * pv);
    let pec_inner = max(body_w - 0.025, 0.05);
    let pec_x = smoothstep(-0.09, -0.04, lx) * (1.0 - smoothstep(0.17, 0.22, lx));
    let pec_mask = pec_x
        * (1.0 - smoothstep(pec_outer - 0.018, pec_outer + 0.018, aly))
        * smoothstep(pec_inner - 0.022, pec_inner + 0.022, aly);

    let fin_mask = clamp(max(tail_mask, pec_mask) * (1.0 - body_mask * 0.85), 0.0, 1.0);
    let sil = clamp(max(body_mask, fin_mask), 0.0, 1.0);

    // Delicate frosty trapped-air halo hugging the frozen fish outline.
    let halo_w = body_w + 0.048;
    let halo_body = (1.0 - smoothstep(halo_w - 0.025, halo_w + 0.035, aly)) * smoothstep(-0.52, -0.43, lx) * (1.0 - smoothstep(0.50, 0.57, lx));
    let frost_rim = clamp(halo_body - body_mask, 0.0, 1.0) * 0.30;
    if (sil <= 0.004 && frost_rim <= 0.004) {
        return vec4<f32>(0.0);
    }

    // 3D cylindrical dorsal rounding + subtle diamond scales + dorsal spine highlight.
    let r_norm = clamp(aly / max(body_w, 0.04), 0.0, 1.0);
    let dome = sqrt(max(1.0 - r_norm * r_norm, 0.0));
    let spine = exp(-r_norm * r_norm * 7.5);
    let scales = 0.94 + 0.06 * sin(lx * 44.0 + sin(ly * 38.0));

    // Alpine species palettes so frozen fish feel varied and natural.
    let species = (h2 & 3u);
    var back_col = vec3<f32>(0.11, 0.42, 0.52);
    var flank_col = vec3<f32>(0.64, 0.84, 0.90);
    var fin_col = vec3<f32>(0.92, 0.46, 0.30);
    var stripe = 0.0;
    if (species == 1u) {
        // Golden alpine perch with subtle tiger bars & warm amber fins
        back_col = vec3<f32>(0.14, 0.46, 0.38);
        flank_col = vec3<f32>(0.88, 0.74, 0.36);
        fin_col = vec3<f32>(0.90, 0.52, 0.22);
        stripe = smoothstep(0.35, 0.85, sin(lx * 30.0)) * smoothstep(0.15, 0.80, u) * (1.0 - smoothstep(0.75, 0.92, u)) * 0.28;
    } else if (species == 2u) {
        // Sapphire glacier ice-fish: cobalt dorsal ridge & silvery-cyan flanks
        back_col = vec3<f32>(0.15, 0.34, 0.78);
        flank_col = vec3<f32>(0.76, 0.92, 1.00);
        fin_col = vec3<f32>(0.46, 0.84, 0.98);
    } else if (species == 3u) {
        // Ruby-fin Arctic char: slate-teal back & vivid coral-orange belly/fins
        back_col = vec3<f32>(0.10, 0.36, 0.48);
        flank_col = vec3<f32>(0.84, 0.56, 0.42);
        fin_col = vec3<f32>(0.96, 0.40, 0.24);
    }

    var col = mix(flank_col, back_col, clamp(spine * 0.78 + stripe, 0.0, 1.0)) * scales;
    // Lateral iridescent sheen along mid-flank + gentle gill arc + glossy dark eyes.
    let lateral = exp(-pow((r_norm - 0.42) * 5.0, 2.0)) * smoothstep(0.15, 0.75, u);
    col += mix(fin_col, vec3<f32>(0.85, 0.96, 1.0), 0.45) * lateral * 0.22;
    let gill_d = abs(lx - 0.21 + aly * aly * 0.55);
    let gill = (1.0 - smoothstep(0.007, 0.019, gill_d)) * (1.0 - smoothstep(0.11, 0.16, aly));
    col *= (1.0 - gill * 0.42);
    // Curved 3D lighting across the rounded frozen body
    col *= (0.58 + 0.52 * dome);

    // Pair of refined dark eyes near head (`lx = 0.35, |ly| = 0.068`) with tiny crisp specular dot.
    let eye_d = length(vec2<f32>(lx - 0.35, aly - 0.068));
    let eye = 1.0 - smoothstep(0.017, 0.028, eye_d);
    let eye_glint = 1.0 - smoothstep(0.005, 0.012, length(vec2<f32>(lx - 0.358, aly - 0.072)));
    col = mix(col, vec3<f32>(0.03, 0.05, 0.08), eye * 0.92);
    col += vec3<f32>(0.92, 0.98, 1.0) * eye_glint * 0.85;

    // Translucent tinted fins with faint radial fin rays.
    let fin_rays = 0.82 + 0.18 * sin(aly * 55.0 + lx * 14.0);
    let fin_shaded = fin_col * fin_rays * 0.88;
    let fish_rgb = mix(fin_shaded, col, smoothstep(0.15, 0.65, body_mask));
    let fish_a = clamp(body_mask * 0.90 + fin_mask * 0.66, 0.0, 0.92);

    // Composite delicate frost halo around the silhouette.
    let halo_col = vec3<f32>(0.82, 0.95, 1.0);
    let out_a = clamp(max(fish_a, frost_rim), 0.0, 0.94);
    let out_rgb = mix(halo_col, fish_rgb, smoothstep(0.05, 0.45, fish_a));
    return vec4<f32>(out_rgb, out_a);
}

// Solid translucent alpine glacier ice (`mount_50` frozen river & cascade, `mount_4x` ice tunnel):
// - Real IOR 1.31 screen-space optical scene refraction with chromatic RGB dispersion & depth guard
// - 3-layer parallax-refracted internal stress fractures & deep Arctic rifts
// - Embedded 3D parallax-refracted frozen alpine fish suspended beneath surface cracks
// - Suspended trapped air micro-bubbles & milky glacial frost pockets at depth
// - Depth-accurate Arctic cyan-sapphire Beer-Lambert absorption over the rocky riverbed
// - Smooth glassy Fresnel reflections, dual-lobe specular, and ice-crystal micro-glints
fn shade_glacier(
    in: VertexOut,
    n_geo: vec3<f32>,
    n_smooth: vec3<f32>,
    view: vec3<f32>,
    screen_uv: vec2<f32>,
    original: vec3<f32>,
    below: f32,
    thickness: f32,
    edge_mask: f32,
) -> vec4<f32> {
    // Seamless world-space tangent frame for both flat frozen rivers and sloped icefalls.
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_smooth.z) > 0.92);
    let tan_u = normalize(cross(up_ref, n_smooth));
    let tan_v = normalize(cross(n_smooth, tan_u));
    let slope_factor = 1.0 - smoothstep(0.55, 0.90, abs(n_smooth.z));

    // Seamless planar UV coordinate (triplanar blend between XY and slope projection so
    // horizontal lakes AND steep cascades stay 100% free of triangle crease seams).
    let flat_p = in.world.xy;
    let slope_p = vec2<f32>(dot(in.world, tan_u), dot(in.world, tan_v) * 0.52);
    let ice_p = mix(flat_p, slope_p, slope_factor);

    // Subtle hand-polished glacial melt undulation + fine crystalline micro-bump.
    let n1 = noised(ice_p * 0.24);
    let n2 = noised(ice_p * 0.85 + vec2<f32>(13.7, -7.3));
    let n3 = noised(ice_p * 2.9 + vec2<f32>(-4.2, 19.1));
    let relief_u = (n1.y * 0.045 + n2.y * 0.028 + n3.y * 0.012);
    let relief_v = (n1.z * 0.045 + n2.z * 0.028 + n3.z * 0.012);
    let normal = normalize(n_smooth - tan_u * relief_u - tan_v * relief_v);

    // Real ice optical refraction vector (`IOR = 1.31`) projected onto the ice tangent plane
    // for genuine multi-layer parallax depth inside the glacier sheet.
    let refr = refract(-view, normal, 1.0 / 1.31);
    let refr_n = max(-dot(refr, n_smooth), 0.28);
    let parallax_dir = vec2<f32>(dot(refr, tan_u), dot(refr, tan_v)) / refr_n;

    // Organic glacial stress field so crystal-clear solid ice windows alternate naturally
    // with dramatic branching fracture bands instead of a uniform Voronoi web everywhere.
    let stress_a = noised(ice_p * 0.16 + vec2<f32>(3.1, -6.4)).x * 0.5 + 0.5;
    let stress_b = noised(ice_p * 0.34 + vec2<f32>(-8.2, 4.7)).x * 0.5 + 0.5;
    let stress_mask = smoothstep(0.28, 0.74, stress_a * 0.65 + stress_b * 0.35);

    // Layer 1 (shallow surface stress fractures, depth = 0.09u)
    let p1 = ice_p * 0.36 + parallax_dir * 0.09;
    let c1 = glacier_cracks(p1 + vec2<f32>(n2.x * 0.14, n3.x * 0.10));
    let crack1 = (1.0 - smoothstep(0.0, 0.042, c1.x)) * (0.35 + 0.65 * c1.y) * (0.18 + 0.82 * stress_mask);

    // Layer 2 (mid-depth refracted glacial shear planes, depth = 0.36u)
    let p2 = ice_p * 0.22 + parallax_dir * 0.36 + vec2<f32>(5.3, -9.1);
    let c2 = glacier_cracks(p2 + vec2<f32>(n1.x * 0.22, -n2.x * 0.16));
    let crack2 = (1.0 - smoothstep(0.0, 0.072, c2.x)) * (0.35 + 0.65 * smoothstep(0.20, 0.85, c2.y)) * (0.25 + 0.75 * stress_mask);

    // Layer 3 (deep blue internal rifts & suspended trapped air-bubble clouds, depth = 0.78u)
    let p3 = ice_p * 0.15 + parallax_dir * 0.78 + vec2<f32>(-11.4, 3.8);
    let c3 = glacier_cracks(p3);
    let crack3 = (1.0 - smoothstep(0.0, 0.10, c3.x)) * 0.55;
    let bubble_cloud = smoothstep(0.20, 0.72, noised(ice_p * 0.46 + parallax_dir * 0.48).x * 0.5 + 0.5);
    let bubbles_hi = pow(clamp(noised(ice_p * 3.6 + parallax_dir * 0.22).x * 0.5 + 0.5, 0.0, 1.0), 5.0);
    let bubbles_mid = pow(clamp(noised(ice_p * 2.1 + parallax_dir * 0.55 + vec2<f32>(7.1, 2.9)).x * 0.5 + 0.5, 0.0, 1.0), 4.2);
    let trapped_air = clamp(bubble_cloud * 0.38 + bubbles_hi * 0.55 + bubbles_mid * 0.45, 0.0, 1.0);

    // Steep frozen waterfall cascade striations (vertical frozen icicle ribs & milky frost veins).
    let cascade_ribs = (0.5 + 0.5 * noised(vec2<f32>(dot(in.world, tan_u) * 1.9, dot(in.world, tan_v) * 0.22)).x) * slope_factor;
    let cascade_frost = smoothstep(0.32, 0.80, cascade_ribs) * slope_factor * 0.58;

    // Depth-accurate Arctic glacial absorption over the submerged rocky riverbed.
    let clarity = max(material.water.a, 1.2);
    let eff_depth = min(thickness, 12.0);
    let transmit = exp(-eff_depth / clarity);
    let deep_factor = clamp(1.0 - transmit, 0.0, 1.0);
    // Contact frost collar where submerged boulders & snow edges emerge through the ice.
    let contact_frost = (1.0 - smoothstep(0.02, 0.44, below)) * smoothstep(0.0, 0.03, below + 0.02);
    let rim_noise = noised(ice_p * 1.15).x * 0.5 + 0.5;
    let shore_frost = contact_frost * smoothstep(0.22, 0.78, rim_noise) * 0.72;

    // Preserve a gentle hint of the original frosty white glaze streaks (`mo_icewater3` / `mo_waterbis`)
    // without hard polygon borders.
    let orig_lum = dot(original, vec3<f32>(0.333));
    let orig_frost = smoothstep(0.45, 0.92, orig_lum) * 0.16;

    // Real 3D-projected screen-space optical scene refraction through the glacier sheet:
    // bends submerged rocks, riverbed, and tunnel walls according to the local melt-undulation
    // normal + fracture bevels, with subtle RGB dispersion and a reverse-Z depth guard so
    // foreground objects (Rayman, snowboard, overhanging cliffs) never bleed into the ice.
    let refr_strength = clamp(0.18 + 0.82 * smoothstep(0.10, 2.2, thickness), 0.18, 1.0);
    let facet_tilt = (normal - n_smooth) * 2.25
        + (tan_u * n2.y + tan_v * n2.z) * (0.46 + 1.35 * (crack1 + crack2 * 0.65));
    let refr_world = in.world + facet_tilt * (0.62 * refr_strength);
    let refr_clip = camera.view_proj * vec4<f32>(refr_world, 1.0);
    let refr_ndc = refr_clip.xy / max(abs(refr_clip.w), 1e-4);
    let refr_uv_raw = vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5);
    let refr_off = clamp(refr_uv_raw - screen_uv, vec2<f32>(-0.034), vec2<f32>(0.034));
    let disp = refr_off * (0.18 + 0.16 * crack1);
    let uv_r = clamp(screen_uv + refr_off + disp, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + refr_off, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + refr_off - disp, vec2<f32>(0.002), vec2<f32>(0.998));
    let px_r = vec2<i32>(uv_r * water.screen.xy);
    let px_g = vec2<i32>(uv_g * water.screen.xy);
    let px_b = vec2<i32>(uv_b * water.screen.xy);
    let z_guard = in.clip.z - 0.00015;
    let safe_r = select(screen_uv, uv_r, load_scene_depth(px_r) < z_guard);
    let safe_g = select(screen_uv, uv_g, load_scene_depth(px_g) < z_guard);
    let safe_b = select(screen_uv, uv_b, load_scene_depth(px_b) < z_guard);
    let refracted_bg = vec3<f32>(
        textureSampleLevel(scene_color, linear_clamp, safe_r, 0.0).r,
        textureSampleLevel(scene_color, linear_clamp, safe_g, 0.0).g,
        textureSampleLevel(scene_color, linear_clamp, safe_b, 0.0).b,
    );
    let absorb_tint = mix(vec3<f32>(0.88, 0.96, 1.00), vec3<f32>(0.34, 0.76, 0.94), deep_factor * 0.72);

    // Glacial palette: translucent crystalline cyan over shallow rocks -> deep Arctic sapphire
    // over deep pockets, illuminated by cool alpine skylight & warm level vertex lighting.
    let light = max(in.color.rgb, vec3<f32>(0.42, 0.54, 0.68));
    let shallow_ice = material.water.rgb * vec3<f32>(0.92, 1.08, 1.14) + vec3<f32>(0.08, 0.18, 0.24);
    let deep_ice = vec3<f32>(0.05, 0.28, 0.48) * (0.7 + 0.5 * material.water.rgb);
    let crack_col_shallow = vec3<f32>(0.84, 0.96, 1.00);
    let crack_col_deep = vec3<f32>(0.24, 0.78, 0.96);

    // Embedded frozen alpine fish suspended inside thick flat glacier ice, veiled subtly
    // by ice clarity and layered *under* shallow surface cracks so fractures pass over them!
    let fish_mask_env = (1.0 - slope_factor) * smoothstep(0.16, 0.55, below);
    var fish_sample = vec4<f32>(0.0);
    if (fish_mask_env > 0.02) {
        fish_sample = glacier_frozen_fish(ice_p, parallax_dir);
        fish_sample.a *= fish_mask_env * (1.0 - shore_frost * 0.85);
    }

    var under_ice = refracted_bg * absorb_tint;
    if (fish_sample.a > 0.004) {
        let fish_lit = fish_sample.rgb * max(light, vec3<f32>(0.68, 0.78, 0.88));
        let fish_veiled = mix(fish_lit, shallow_ice * light, 0.12);
        under_ice = mix(under_ice, fish_veiled, fish_sample.a * 0.94);
    }

    var ice_body = mix(shallow_ice, deep_ice, deep_factor) * light;
    // Layer in internal fractures (deep blue-cyan rifts + crisp frost-white surface stress lines).
    ice_body += crack_col_deep * (crack3 * 0.55 + crack2 * 0.45) * light;
    ice_body = mix(ice_body, crack_col_shallow * max(light, vec3<f32>(0.78, 0.88, 0.96)), clamp(crack1 * 0.82 + crack2 * 0.34, 0.0, 0.92));
    // Layer in trapped air-bubble clouds, frozen cascade veins, and rock-contact frost rim.
    let frost_col = vec3<f32>(0.82, 0.94, 1.0) * max(light, vec3<f32>(0.72, 0.82, 0.92));
    let frost_amt = clamp(trapped_air * 0.34 + shore_frost + cascade_frost + orig_frost, 0.0, 0.88);
    ice_body = mix(ice_body, frost_col, frost_amt * 0.70);

    // Physical ice Fresnel (`IOR = 1.31`, `F0 = 0.025..0.85`) + live planar cavern reflection.
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.032 + 0.818 * pow(1.0 - ndv, 4.0), 0.032, 0.85);
    let refl_dir = reflect(-view, normal);
    let sky_low = vec3<f32>(0.36, 0.58, 0.78);
    let sky_high = vec3<f32>(0.68, 0.86, 1.00);
    var reflected = mix(sky_low, sky_high, clamp(refl_dir.z * 0.75 + 0.25, 0.0, 1.0)) * max(light, vec3<f32>(0.55));
    let plane = water.reflect_plane;
    if (water.screen.z > 0.0 && slope_factor < 0.65) {
        let plane_dist = abs(dot(plane.xyz, in.world) - plane.w);
        if (plane_dist < 2.8) {
            let distortion = (normal.xy - n_geo.xy) * 0.045;
            let ruv = clamp(screen_uv + distortion, vec2<f32>(0.001), vec2<f32>(0.999));
            let sampled = textureSampleLevel(reflection, linear_clamp, ruv, 0.0).rgb;
            let plane_w = (1.0 - smoothstep(0.35, 2.8, plane_dist)) * (1.0 - slope_factor);
            reflected = mix(reflected, sampled, plane_w * 0.78);
        }
    }

    // Crisp dual-lobe glassy specular + fine pinpoint circular ice-crystal micro-glints
    // (radial Gaussian dots inside jittered sub-cells — zero square grid artifacts).
    let light_dir = normalize(vec3<f32>(0.26, 0.24, 0.93));
    let half_v = normalize(light_dir + view);
    let ndh = max(dot(normal, half_v), 0.0);
    let spec_sharp = pow(ndh, 240.0) * 1.15;
    let spec_satin = pow(ndh, 28.0) * 0.20;
    let gp = ice_p * 6.0;
    let glint_cell = vec2<i32>(floor(gp));
    let glint_f = fract(gp);
    let gh = pcg(bitcast<u32>(glint_cell.x) * 2654435761u ^ pcg(bitcast<u32>(glint_cell.y) * 2246822519u));
    let g_off = vec2<f32>(f32(gh & 0xffu) / 255.0, f32((gh >> 8u) & 0xffu) / 255.0) * 0.64 + vec2<f32>(0.18);
    let g_phase = f32((gh >> 16u) & 0xffu) / 255.0 * 6.283185;
    let g_shimmer = pow(0.5 + 0.5 * cos(dot(view.xy, vec2<f32>(cos(g_phase), sin(g_phase))) * 7.5 + g_phase), 16.0);
    let g_dist2 = dot(glint_f - g_off, glint_f - g_off);
    let g_dot = exp(-g_dist2 * 220.0);
    let crystal_glint = g_dot * g_shimmer * (0.45 + 0.55 * pow(ndh, 4.0)) * 1.35;
    let spec_col = vec3<f32>(0.88, 0.97, 1.00);

    // Combine genuinely refracted background (+ embedded frozen fish) with glacial ice body,
    // Fresnel reflections, and specular highlights; return premultiplied alpha = edge_mask so
    // the refracted backdrop cleanly replaces the unrefracted pixels underneath.
    let crack_opacity = clamp(crack1 * 0.68 + crack2 * 0.38 + crack3 * 0.22, 0.0, 0.84);
    let base_opacity = clamp(0.16 + deep_factor * 0.48 + frost_amt * 0.45 + crack_opacity * 0.48 + slope_factor * 0.24, 0.16, 0.92);
    let through = (1.0 - base_opacity) * (1.0 - fresnel * 0.72);
    var rgb = under_ice * through
        + ice_body * base_opacity * (1.0 - fresnel * 0.65)
        + reflected * fresnel * (1.0 - frost_amt * 0.45)
        + spec_col * (spec_sharp + spec_satin + crystal_glint);
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    // Feather cleanly over the final 8cm where the glacier sheet intersects snowbanks
    // so polygon edges dissolve into frost without hard sawtooth cuts.
    let shore_feather = smoothstep(0.0, 0.08, below);
    return vec4<f32>(rgb, 1.0) * (edge_mask * shore_feather);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let t = camera.time.x;
    // the original texture, for a hint of its pattern in the colour
    let original = textureSample(tex0, samp0, in.uv0 + material.scroll.xy * t).rgb;

    // the surface's frame and the original's scroll direction in world space
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let duvx = dpdx(in.uv0);
    let duvy = dpdy(in.uv0);
    var n_geo = normalize(cross(dpx, dpy));
    let view = normalize(camera.eye.xyz - in.world);
    if (dot(n_geo, view) < 0.0) {
        n_geo = -n_geo;
    }
    let det = duvx.x * duvy.y - duvx.y * duvy.x;
    var flow = vec2<f32>(0.0);
    if (abs(det) > 1e-12) {
        let dp_du = (dpx * duvy.y - dpy * duvx.y) / det;
        let dp_dv = (dpy * duvx.x - dpx * duvy.x) / det;
        // the texture slides opposite to its coordinates' scroll
        let f3 = -(dp_du * material.scroll.x + dp_dv * material.scroll.y);
        flow = f3.xy;
        let speed = length(flow);
        if (speed > 6.0) {
            flow = flow / speed * 6.0;
        }
    }

    // Gate solid polished planar mirrors, vertical mirrors & waterfalls BEFORE
    // `flowing_slope` + `ripple_field` so they never waste 8× `noised` + 5 ripple fetches.
    let screen_uv = in.clip.xy / water.screen.xy;
    var n_smooth = n_geo;
    if (dot(in.normal, in.normal) > 0.001) {
        n_smooth = normalize(in.normal);
        if (dot(n_smooth, view) < 0.0) {
            n_smooth = -n_smooth;
        }
    }
    // Solid polished temple mirrors (`Flash_30` mirror floors & walls: `portal && waves == 0.0`):
    // always 100% opaque regardless of horizontal vs vertical orientation or `in.weights.x`.
    if (material.water2.w <= 0.5 && material.water2.y <= 0.5 && material.water2.z < 1.5 && material.water2.z > 0.5 && material.water2.x < 0.01) {
        return shade_mirror_portal(in, t, n_smooth, view, screen_uv);
    }
    let is_lava = material.water2.w > 0.5;
    let edge_mask = smoothstep(0.01, 0.96, in.weights.x);
    if (!is_lava && edge_mask <= 0.002) {
        discard;
    }
    // Vertical magic mirror portal (`Swamp_60` Bégoniax's mirror): live planar reflection
    // + liquid-glass ripples instead of falling waterfall streaks.
    if (material.water2.w <= 0.5 && material.water2.y <= 0.5 && material.water2.z > 0.5 && material.water2.z < 1.5 && abs(n_smooth.z) < 0.45) {
        return shade_mirror_portal(in, t, n_smooth, view, screen_uv) * edge_mask;
    }

    // what lies behind the surface, from the depth buffer
    // the farthest of the pixel's samples: at the edge of something in front
    // of the water, the samples it covers would read as no depth at all
    let px = vec2<i32>(in.clip.xy);
    let depth = load_scene_depth(px);
    var thickness = 1.0e4;
    var below = 1.0e4;
    if (depth > 0.0) {
        let ndc = vec4<f32>(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0, depth, 1.0);
        let h = water.inv_view_proj * ndc;
        let behind = h.xyz / h.w;
        if (distance(behind, camera.eye.xyz) > distance(in.world, camera.eye.xyz)) {
            thickness = distance(behind, in.world);
            below = max(dot(n_geo, in.world - behind), 0.0);
        }
    }
    // Translucent alpine glacier ice (`mount_50` frozen river & cascade: `glacier = true` -> `water2.z = 2.0`).
    if (material.water2.z > 1.5) {
        return shade_glacier(in, n_geo, n_smooth, view, screen_uv, original, below, thickness, edge_mask);
    }
    let footprint = max(length(dpx), length(dpy));
    let fall_blend = 1.0 - smoothstep(0.32, 0.68, abs(n_smooth.z));
    if (material.water2.w <= 0.5 && material.water2.y <= 0.5 && fall_blend > 0.98) {
        return shade_waterfall(in, t, n_smooth, view, original, footprint, below, thickness) * edge_mask;
    }

    // waves and ripples gently tilt the surface normal (kept smooth so water looks liquid, not foil)
    let strength = material.water2.x;
    var slope = flowing_slope(in.world.xy, flow, t, footprint) * strength * 0.90;
    let field_uv = (in.world.xy - water.ripples.xy) / water.ripples.z;
    var ripple = 0.0;
    if (all(field_uv > vec2<f32>(0.0)) && all(field_uv < vec2<f32>(1.0))) {
        let e = water.ripples.w * 1.5;
        let texel_units = water.ripples.z * e;
        let edge = min(min(field_uv.x, 1.0 - field_uv.x), min(field_uv.y, 1.0 - field_uv.y));
        let fade = smoothstep(0.0, 0.22, edge);
        let hx = ripple_height(field_uv + vec2<f32>(e, 0.0)) - ripple_height(field_uv - vec2<f32>(e, 0.0));
        let hy = ripple_height(field_uv + vec2<f32>(0.0, e)) - ripple_height(field_uv - vec2<f32>(0.0, e));
        slope += vec2<f32>(hx, hy) / (2.0 * texel_units) * fade * 0.65;
        ripple = abs(ripple_height(field_uv)) * fade;
    }
    let normal = normalize(n_geo + vec3<f32>(-slope, 0.0));
    let clarity = material.water.a;
    if (is_lava) {
        return shade_lava(in, t, n_geo, n_smooth, view, flow, slope, ripple, footprint, below, thickness);
    }
    if (material.water2.y > 0.5) {
        return shade_acid(in, t, n_geo, n_smooth, view, flow, slope, ripple, footprint, below, thickness) * edge_mask;
    }
    let transmit = exp(-thickness / clarity);
    let edge_soft = smoothstep(0.0, 0.06, below);

    // Physical water Fresnel (F0 = 0.055 so steep-angle pools stay visibly liquid) and smooth reflection fallback
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = clamp(0.055 + 0.865 * pow(1.0 - ndv, 4.0), 0.055, 0.92) * edge_soft;
    let refl_dir = reflect(-view, normal);
    let use_mat_fog = material.fog_color.a > 0.5;
    let has_fog = use_mat_fog || camera.fog_color.a > 0.5;
    let eff_fog_rgb = select(camera.fog_color.rgb, material.fog_color.rgb, use_mat_fog);
    let env_dark = select(
        mix(camera.background.rgb, eff_fog_rgb, camera.fog_color.a * 0.5),
        eff_fog_rgb,
        use_mat_fog,
    ) * 0.65;
    let ambient_sky = select(
        vec3<f32>(0.06, 0.11, 0.18),
        eff_fog_rgb * 0.55 + vec3<f32>(0.02, 0.025, 0.02),
        has_fog,
    );
    let sky_base = max(env_dark, material.water.rgb * 0.40 + ambient_sky * 0.42);
    let sky_zenith = select(
        sky_base * 0.92 + ambient_sky * 0.65,
        sky_base * 0.96 + ambient_sky * 0.12,
        has_fog,
    );
    var reflected = mix(sky_base, sky_zenith, clamp(refl_dir.z * 0.75 + 0.25, 0.0, 1.0));
    let plane = water.reflect_plane;
    if (water.screen.z > 0.0) {
        let plane_dist = abs(dot(plane.xyz, in.world) - plane.w);
        if (plane_dist < 2.6) {
            let distortion = (normal.xy - n_geo.xy) * 0.075;
            let ruv = clamp(screen_uv + distortion, vec2<f32>(0.001), vec2<f32>(0.999));
            let sampled = textureSampleLevel(reflection, linear_clamp, ruv, 0.0).rgb;
            let plane_w = 1.0 - smoothstep(0.35, 2.6, plane_dist);
            reflected = mix(reflected, sampled, plane_w);
        }
    }

    // Tight, crisp sun/moon specular sparkle on wave crests + subtle wave-slope sheen
    let light_dir = normalize(vec3<f32>(0.28, 0.22, 0.93));
    let half_v = normalize(light_dir + view);
    let ndh = max(dot(normal, half_v), 0.0);
    let spec = (pow(ndh, 180.0) * 0.85 + pow(ndh, 32.0) * 0.14) * edge_soft;
    let spec_color = mix(vec3<f32>(0.72, 0.88, 1.0), vec3<f32>(1.0, 0.96, 0.86), clamp(dot(in.color.rgb, vec3<f32>(0.333)), 0.0, 1.0));

    // Depth-graded translucent water body + wave-crest shading + fine dual-layer caustics
    let light = max(in.color.rgb, vec3<f32>(0.26, 0.32, 0.44));
    let orig_lum = dot(original, vec3<f32>(0.333));
    let avg = max(dot(material.water.rgb, vec3<f32>(0.333)), 0.02);
    // Only borrow subtle texture variation when the source texture isn't a near-black additive streak
    let pattern_w = select(0.0, 0.06, orig_lum > 0.15);
    let pattern = mix(1.0, clamp(orig_lum / avg, 0.85, 1.15), pattern_w);
    let wave_shade = clamp(0.84 + dot(normal, light_dir) * 0.32 + dot(normal - n_geo, vec3<f32>(0.65, 0.50, 0.0)) * 1.15, 0.74, 1.30);
    let shallow_tint = mix(material.water.rgb * 1.25 + vec3<f32>(0.05, 0.14, 0.17), material.water.rgb * 0.56, 1.0 - transmit);
    let cp1 = in.world.xy * 1.25 + flow * t * 0.55 + vec2<f32>(t * 0.18, -t * 0.14);
    let cp2 = vec2<f32>(0.8 * in.world.x - 0.6 * in.world.y, 0.6 * in.world.x + 0.8 * in.world.y) * 1.85 - flow * t * 0.35 + vec2<f32>(-t * 0.16, t * 0.21);
    let c1 = pow(clamp(1.0 - abs(noised(cp1).x) * 3.0, 0.0, 1.0), 3.2);
    let c2 = pow(clamp(1.0 - abs(noised(cp2).x) * 3.0, 0.0, 1.0), 3.2);
    let caustic = (c1 * 0.58 + c2 * 0.42) * smoothstep(0.0, 0.25, below) * (0.35 + 0.65 * transmit) * (1.0 - fresnel) * 0.30;
    let body = shallow_tint * light * pattern * wave_shade + (material.water.rgb * 0.65 + vec3<f32>(0.24, 0.42, 0.50)) * light * caustic;

    // Soft organic foam along true shallow shorelines and strong splashes only
    let shore = (1.0 - smoothstep(0.0, 0.14, below)) * smoothstep(0.0, 0.02, below);
    let fp = vec2<f32>(0.8 * in.world.x - 0.6 * in.world.y, 0.6 * in.world.x + 0.8 * in.world.y) * 1.6;
    let foam_noise = noised(fp + flow * t * 0.7 + vec2<f32>(t * 0.12, -t * 0.09)).x * 0.5 + 0.5;
    var foam = shore * smoothstep(0.42, 0.74, foam_noise);
    foam = max(foam, smoothstep(0.12, 0.26, ripple) * 0.42);
    foam = clamp(foam, 0.0, 1.0) * 0.52;
    let foam_color = light * 0.82 + vec3<f32>(0.12, 0.16, 0.22);

    let body_opacity = clamp((1.0 - transmit) * edge_soft, 0.0, 1.0);
    let through = (1.0 - body_opacity) * (1.0 - fresnel) * (1.0 - foam);
    var rgb = (body * body_opacity * (1.0 - fresnel) + reflected * fresnel) * (1.0 - foam) + foam_color * foam + spec_color * spec * (1.0 - foam);
    let alpha = clamp(1.0 - through, 0.0, 1.0);
    rgb = mix(rgb, fog_tint(in.world) * alpha, fog_amount(in.world));
    let flat_out = vec4<f32>(rgb, alpha);
    if (fall_blend > 0.01) {
        let fall_out = shade_waterfall(in, t, n_smooth, view, original, footprint, below, thickness);
        return mix(flat_out, fall_out, fall_blend) * edge_mask;
    }
    return flat_out * edge_mask;
}
