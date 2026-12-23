// Sky-occluded GPU Compute Atmospheric Rain & Impact Splashes (`render/rain.rs`).
//
// - Indices `0 .. 2048`: wind-slanted falling raindrop streaks occluded strictly
//   against the level's CPU-baked `R32Float` sky-exposure ceiling heightmap so
//   rain never falls inside caves, under archways, bridges, scaffolds, or roofs.
// - Indices `2048 .. 2560`: delicate horizontal splash rings + micro-droplet
//   popping strictly on open-sky flat ground, cobblestones, and roof tops.

struct RainParticle {
    // xyz = world position, w = individual phase/seed (0..TAU)
    pos_phase: vec4<f32>,
    // xyz = velocity, w = size/speed seed
    vel_size: vec4<f32>,
};

struct RainPassUniform {
    view_proj: mat4x4<f32>,
    eye_dt: vec4<f32>,
    right_time: vec4<f32>,
    up_strength: vec4<f32>,
    wind_box: vec4<f32>,
    tint_reset: vec4<f32>,
};

struct RainInfo {
    rect: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> rp: RainPassUniform;
@group(0) @binding(1) var<storage, read_write> rain_rw: array<RainParticle>;
@group(0) @binding(2) var<storage, read> rain_ro: array<RainParticle>;
@group(0) @binding(3) var<uniform> rain_info: RainInfo;
@group(0) @binding(4) var rain_map: texture_2d<f32>;

const STREAK_COUNT: u32 = 2048u;
const SKY_EMPTY_Z: f32 = -1.0e5;

fn hash_u32(x: u32) -> f32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    v = (v >> 22u) ^ v;
    return f32(v) * (1.0 / 4294967296.0);
}

fn rain_hash2(p: vec2<i32>) -> f32 {
    let s1 = u32(p.y) * 747796405u + 2891336453u;
    let w1 = ((s1 >> ((s1 >> 28u) + 4u)) ^ s1) * 277803737u;
    let s2 = (u32(p.x) + ((w1 >> 22u) ^ w1)) * 747796405u + 2891336453u;
    let w2 = ((s2 >> ((s2 >> 28u) + 4u)) ^ s2) * 277803737u;
    return f32((w2 >> 22u) ^ w2) * (1.0 / 4294967296.0);
}

fn rain_noise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(rain_hash2(i), rain_hash2(i + vec2<i32>(1, 0)), u.x),
        mix(rain_hash2(i + vec2<i32>(0, 1)), rain_hash2(i + vec2<i32>(1, 1)), u.x),
        u.y,
    );
}

// Matches `level.wgsl::rain_puddle_field` so impact splash rings appear strictly on puddles/wet pools.
fn rain_puddle_field(xy: vec2<f32>) -> f32 {
    let r1 = vec2<f32>(xy.x * 0.8746 - xy.y * 0.4848, xy.x * 0.4848 + xy.y * 0.8746);
    let r2 = vec2<f32>(xy.x * 0.2924 - xy.y * 0.9563, xy.x * 0.9563 + xy.y * 0.2924);
    let warp = vec2<f32>(rain_noise2(r1 * 0.11 + vec2<f32>(2.3, 6.7)) - 0.5, rain_noise2(r2 * 0.11 + vec2<f32>(9.1, 1.4)) - 0.5) * 2.2;
    let p = xy + warp;
    let q1 = vec2<f32>(p.x * 0.8746 - p.y * 0.4848, p.x * 0.4848 + p.y * 0.8746);
    let q2 = vec2<f32>(p.x * 0.2924 - p.y * 0.9563, p.x * 0.9563 + p.y * 0.2924);
    let macro_n = rain_noise2(q1 * 0.135 + vec2<f32>(4.1, 11.7));
    let mid_n = rain_noise2(q2 * 0.34 + vec2<f32>(17.3, 5.2));
    let fine_n = rain_noise2(q1 * 0.82 + vec2<f32>(23.8, 19.4));
    return macro_n * 0.56 + mid_n * 0.31 + fine_n * 0.13;
}

fn wrap_coord(val: f32, center: f32, half_ext: f32) -> f32 {
    let span = half_ext * 2.0;
    let rel = val - (center - half_ext);
    let m = rel - floor(rel / span) * span;
    return (center - half_ext) + m;
}

fn load_sky_z(xy: vec2<f32>) -> f32 {
    let u = (xy.x - rain_info.rect.x) * rain_info.rect.z;
    let v = (xy.y - rain_info.rect.y) * rain_info.rect.w;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        return -1.0e6;
    }
    let sz = i32(round(rain_info.params.z));
    let px = clamp(vec2<i32>(i32(u * rain_info.params.z), i32(v * rain_info.params.z)), vec2<i32>(0), vec2<i32>(sz - 1));
    return textureLoad(rain_map, px, 0).r;
}

// Conservative 2x2 max sample prevents slanted raindrops from leaking through
// 1-texel seams at cave mouths, roof eaves, or scaffold deck edges.
fn load_sky_max2x2(xy: vec2<f32>) -> f32 {
    let u = (xy.x - rain_info.rect.x) * rain_info.rect.z;
    let v = (xy.y - rain_info.rect.y) * rain_info.rect.w;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        return -1.0e6;
    }
    let sz = i32(round(rain_info.params.z));
    let f = vec2<f32>(u, v) * rain_info.params.z - vec2<f32>(0.5);
    let p0 = clamp(vec2<i32>(floor(f)), vec2<i32>(0), vec2<i32>(sz - 1));
    let p1 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), vec2<i32>(sz - 1));
    let z00 = textureLoad(rain_map, vec2<i32>(p0.x, p0.y), 0).r;
    let z10 = textureLoad(rain_map, vec2<i32>(p1.x, p0.y), 0).r;
    let z01 = textureLoad(rain_map, vec2<i32>(p0.x, p1.y), 0).r;
    let z11 = textureLoad(rain_map, vec2<i32>(p1.x, p1.y), 0).r;
    return max(max(z00, z10), max(z01, z11));
}

@compute @workgroup_size(64, 1, 1)
fn cs_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx >= arrayLength(&rain_rw)) {
        return;
    }

    let eye = rp.eye_dt.xyz;
    let dt = clamp(rp.eye_dt.w, 0.0, 0.05);
    let time = rp.right_time.w;
    let half_xy = rp.wind_box.z;
    let half_z = rp.wind_box.w;

    var p = rain_rw[idx];
    if (rp.tint_reset.a > 0.5) {
        let rx = hash_u32(idx * 4u + 11u) * 2.0 - 1.0;
        let ry = hash_u32(idx * 4u + 23u) * 2.0 - 1.0;
        let rz = hash_u32(idx * 4u + 37u) * 2.0 - 1.0;
        let rp_seed = hash_u32(idx * 4u + 53u);
        let span = select(half_xy * 0.85, half_xy, idx < STREAK_COUNT);
        p.pos_phase = vec4<f32>(
            eye.x + rx * span,
            eye.y + ry * span,
            eye.z + rz * half_z,
            rp_seed * 6.2831853,
        );
        p.vel_size = vec4<f32>(0.0, 0.0, -20.0, 0.65 + 0.70 * hash_u32(idx * 7u + 71u));
        rain_rw[idx] = p;
        return;
    }

    var pos = p.pos_phase.xyz;
    let phase = p.pos_phase.w;
    let seed = p.vel_size.w;

    if (idx < STREAK_COUNT) {
        // Wind-slanted raindrop falling briskly with mild per-drop speed variance
        let wind = rp.wind_box.xy;
        let fall = -(17.5 + 8.5 * fract(phase * 1.91));
        let gust_s = 2.6 + 1.4 * fract(phase * 3.17);
        let drift = vec2<f32>(sin(time * 1.2 + phase), cos(time * 1.1 - phase)) * 0.28;
        let vel = vec3<f32>(wind * gust_s + drift, fall);

        pos += vel * dt;
        pos.x = wrap_coord(pos.x, eye.x, half_xy);
        pos.y = wrap_coord(pos.y, eye.y, half_xy);
        pos.z = wrap_coord(pos.z, eye.z, half_z);

        p.pos_phase = vec4<f32>(pos, phase);
        p.vel_size = vec4<f32>(vel, seed);
    } else {
        // Ground-impact splash anchors recycle every ~0.34s to fresh random XY spots around the camera
        let splash_period = 0.30 + 0.16 * fract(phase * 2.31);
        let cycle = u32(floor((time + phase * 0.25) / splash_period));
        let splash_span = half_xy * 0.82;
        let hx = hash_u32(idx * 17u + cycle * 977u + 13u) * 2.0 - 1.0;
        let hy = hash_u32(idx * 29u + cycle * 613u + 41u) * 2.0 - 1.0;
        let age = fract((time + phase * 0.25) / splash_period);
        p.pos_phase = vec4<f32>(eye.x + hx * splash_span, eye.y + hy * splash_span, eye.z, phase);
        p.vel_size = vec4<f32>(age, 0.0, 0.0, seed);
    }
    rain_rw[idx] = p;
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    // x = alpha, y = mode (0 = falling raindrop streak, 1 = ground impact splash ring), z = splash age (0..1)
    @location(2) info: vec4<f32>,
};

@vertex
fn vs_render(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var out: VsOut;
    let offscreen = VsOut(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec2<f32>(0.0), vec3<f32>(0.0), vec4<f32>(0.0));

    let strength = rp.up_strength.w;
    if (strength <= 0.005) {
        return offscreen;
    }

    let p = rain_ro[iid];
    let eye = rp.eye_dt.xyz;
    let half_xy = rp.wind_box.z;
    let half_z = rp.wind_box.w;
    let seed = p.vel_size.w;

    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];

    if (iid < STREAK_COUNT) {
        // Density throttle matching rain intensity (gentle drizzle vs heavy downpour)
        if (f32(iid) > f32(STREAK_COUNT) * clamp(strength * 1.10, 0.20, 1.0)) {
            return offscreen;
        }
        let pos = p.pos_phase.xyz;
        let vel = p.vel_size.xyz;
        let rel = pos - eye;
        let dist = length(rel);
        let near_fade = smoothstep(2.4, 5.2, dist);
        let edge_x = 1.0 - smoothstep(half_xy * 0.68, half_xy * 0.98, abs(rel.x));
        let edge_y = 1.0 - smoothstep(half_xy * 0.68, half_xy * 0.98, abs(rel.y));
        let edge_z = 1.0 - smoothstep(half_z * 0.65, half_z * 0.98, abs(rel.z));
        let box_fade = near_fade * edge_x * edge_y * edge_z;
        if (box_fade <= 0.005) {
            return offscreen;
        }

        // Strict sky-exposure ceiling occlusion: check both drop position and slightly
        // upwind along the raindrop's path so overhangs & cave mouths never leak.
        let upwind = pos.xy - vel.xy * 0.045;
        let sky_z = max(load_sky_max2x2(pos.xy), load_sky_max2x2(upwind));
        let above_roof = pos.z - sky_z;
        if (above_roof <= 0.08) {
            return offscreen;
        }
        let ground_fade = smoothstep(0.08, 0.75, above_roof);

        // Velocity-aligned fine silky rain streak billboard
        let dir = normalize(vel);
        let to_eye = normalize(eye - pos);
        let side_raw = cross(to_eye, dir);
        let side = select(rp.right_time.xyz, normalize(side_raw), dot(side_raw, side_raw) > 1e-4);

        let streak_len = (0.36 + 0.30 * seed) * clamp(dist * 0.048 + 0.68, 0.68, 1.30);
        let streak_w = (0.008 + 0.005 * seed) * clamp(dist * 0.055 + 0.72, 0.72, 1.55);
        let world = pos + side * (corner.x * streak_w) + dir * (corner.y * streak_len);

        let alpha = clamp((0.12 + 0.12 * seed) * strength * box_fade * ground_fade, 0.0, 0.28);
        out.clip = rp.view_proj * vec4<f32>(world, 1.0);
        out.uv = corner;
        out.color = rp.tint_reset.rgb * (0.95 + 0.25 * seed);
        out.info = vec4<f32>(alpha, 0.0, 0.0, 0.0);
        return out;
    }

    // Ground-impact splash rings strictly on open-sky flat surfaces (`sky_z` at XY)
    let splash_idx = iid - STREAK_COUNT;
    let max_splashes = f32(arrayLength(&rain_ro) - STREAK_COUNT) * clamp(strength, 0.20, 1.0);
    if (f32(splash_idx) > max_splashes) {
        return offscreen;
    }
    let xy = p.pos_phase.xy;
    let age = p.vel_size.x;
    let sky_z = load_sky_z(xy);
    if (sky_z <= SKY_EMPTY_Z) {
        return offscreen;
    }
    // Reject steep vertical cliffs / sharp roof drops, and keep splash rings inside puddle basins
    let puddle_here = smoothstep(0.49, 0.58, rain_puddle_field(xy)) * rain_info.params.y;
    if (puddle_here <= 0.08) {
        return offscreen;
    }
    let s_e = load_sky_z(xy + vec2<f32>(0.45, 0.0));
    let s_w = load_sky_z(xy - vec2<f32>(0.45, 0.0));
    let s_n = load_sky_z(xy + vec2<f32>(0.0, 0.45));
    let s_s = load_sky_z(xy - vec2<f32>(0.0, 0.45));
    let z_hi = max(max(s_e, s_w), max(s_n, s_s));
    let z_lo = min(min(s_e, s_w), min(s_n, s_s));
    if (z_hi - z_lo > 0.45 || z_hi - sky_z > 0.25) {
        return offscreen;
    }

    let pos = vec3<f32>(xy.x, xy.y, sky_z + 0.03);
    let dist = length(pos - eye);
    if (dist < 1.5 || dist > half_xy * 0.82) {
        return offscreen;
    }
    let dist_fade = smoothstep(1.5, 3.2, dist) * (1.0 - smoothstep(half_xy * 0.45, half_xy * 0.82, dist));
    let life_fade = smoothstep(0.0, 0.14, age) * (1.0 - smoothstep(0.42, 1.0, age));
    let alpha = clamp(0.22 * strength * puddle_here * dist_fade * life_fade, 0.0, 0.26);
    if (alpha <= 0.005) {
        return offscreen;
    }

    // Delicate compact water ripple ring on open-sky puddles
    let radius = mix(0.04, 0.16 + 0.06 * seed, age);
    let world = pos + vec3<f32>(corner.x * radius, corner.y * radius, 0.0);
    out.clip = rp.view_proj * vec4<f32>(world, 1.0);
    out.uv = corner;
    out.color = rp.tint_reset.rgb * 1.10;
    out.info = vec4<f32>(alpha, 1.0, age, 0.0);
    return out;
}

@fragment
fn fs_render(in: VsOut) -> @location(0) vec4<f32> {
    let alpha = in.info.x;
    if (alpha <= 0.002) {
        discard;
    }
    let mode = in.info.y;
    if (mode < 0.5) {
        // Soft glistening raindrop streak: crisp thin core, tapered head & tail
        let ax = abs(in.uv.x);
        let ay = abs(in.uv.y);
        let across = exp(-ax * ax * 6.5);
        // Slightly brighter leading tip (bottom of streak, uv.y > 0 along velocity)
        let along = smoothstep(1.0, 0.05, ay) * (0.72 + 0.38 * clamp(in.uv.y * 0.5 + 0.5, 0.0, 1.0));
        let shape = across * along;
        if (shape < 0.015) {
            discard;
        }
        let a = alpha * shape;
        return vec4<f32>(in.color * a, a);
    }

    // Delicate expanding horizontal raindrop impact ring + center crown glint
    let r = length(in.uv);
    let age = in.info.z;
    let ring_r = mix(0.28, 0.88, age);
    let ring = exp(-pow((r - ring_r) / 0.11, 2.0));
    let crown = exp(-r * r * 14.0) * (1.0 - smoothstep(0.0, 0.45, age));
    let shape = clamp(ring * 0.85 + crown * 0.75, 0.0, 1.0) * smoothstep(1.0, 0.82, r);
    if (shape < 0.015) {
        discard;
    }
    let a = alpha * shape;
    return vec4<f32>(in.color * a, a);
}
