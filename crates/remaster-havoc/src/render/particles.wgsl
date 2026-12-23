// 100% GPU Compute Biome-Varied Atmospheric Particles (`render/particles.rs`).
//
// Biome archetypes (pu.up_kind.w):
//   0 = Swamp wisps & drifting bog spores (Swamp outdoors)
//   1 = Indoor / crypt / manor dust motes (Knaaren tunnels, Razoff manor, interiors)
//   2 = Streaking molten furnace embers + tumbling dark soot ash (Factory, Sniper)
//   3 = Tumbling 6-point alpine snowflakes & ice glints (Mountain, Leptys)
//   4 = Underwater hollow specular micro-bubbles & drifting plankton (submerged)
//   5 = 4-point fairy / crystal star glints & warm sunlit pollen (Intro, Flash, Tower)
//   6 = Fluttering woodland leaves & sunlit dandelion fluff (Wood / Clearleaf Forest)
//   7 = Wind-swept desert sand streaks & warm arena dust (Knaaren desert, Wood_50)
//   8 = Spectral willow wisps & drifting moorland mist (Moor / Land of the Livid Dead)
//   9 = Coastal sea spray & breezy mist droplets (Sea, Ship)

struct Particle {
    // xyz = world position, w = individual seed/phase (0..TAU)
    pos_phase: vec4<f32>,
    // xyz = velocity, w = base billboard size seed
    vel_size: vec4<f32>,
};

struct ParticleUniform {
    view_proj: mat4x4<f32>,
    // xyz = camera eye, w = dt seconds
    eye_dt: vec4<f32>,
    // xyz = camera right, w = elapsed time
    right_time: vec4<f32>,
    // xyz = camera up, w = archetype id (0..9)
    up_kind: vec4<f32>,
    // xy = wind push xy, z = box half-extent XY, w = box half-extent Z
    wind_box: vec4<f32>,
    // rgb = primary HDR color, a = overall intensity
    color_a: vec4<f32>,
    // rgb = secondary HDR accent color, a = 1.0 on level init/reset
    color_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pu: ParticleUniform;
@group(0) @binding(1) var<storage, read_write> particles_rw: array<Particle>;
@group(0) @binding(2) var<storage, read> particles_ro: array<Particle>;

fn hash_u32(x: u32) -> f32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    v = (v >> 22u) ^ v;
    return f32(v) * (1.0 / 4294967296.0);
}

fn wrap_coord(val: f32, center: f32, half_ext: f32) -> f32 {
    let span = half_ext * 2.0;
    let rel = val - (center - half_ext);
    let m = rel - floor(rel / span) * span;
    return (center - half_ext) + m;
}

@compute @workgroup_size(64, 1, 1)
fn cs_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx >= arrayLength(&particles_rw)) {
        return;
    }

    let eye = pu.eye_dt.xyz;
    let dt = clamp(pu.eye_dt.w, 0.0, 0.06);
    let time = pu.right_time.w;
    let kind = i32(round(pu.up_kind.w));
    let half_xy = pu.wind_box.z;
    let half_z = pu.wind_box.w;

    var p = particles_rw[idx];
    if (pu.color_b.a > 0.5) {
        let rx = hash_u32(idx * 4u + 1u) * 2.0 - 1.0;
        let ry = hash_u32(idx * 4u + 2u) * 2.0 - 1.0;
        let rz = hash_u32(idx * 4u + 3u) * 2.0 - 1.0;
        let rp = hash_u32(idx * 4u + 4u);
        p.pos_phase = vec4<f32>(
            eye.x + rx * half_xy,
            eye.y + ry * half_xy,
            eye.z + rz * half_z,
            rp * 6.2831853,
        );
        p.vel_size = vec4<f32>(0.0, 0.0, 0.0, 0.55 + 0.90 * hash_u32(idx * 7u + 19u));
        particles_rw[idx] = p;
        return;
    }

    var pos = p.pos_phase.xyz;
    let phase = p.pos_phase.w;
    let size_seed = p.vel_size.w;
    let sub = fract(phase * 3.719);

    // Smooth divergence-free curl-like 3D turbulence
    let freq = 0.22;
    let t = time * 0.55 + phase;
    let curl = vec3<f32>(
        sin(pos.y * freq + t) + cos(pos.z * freq * 1.3 - t * 0.8),
        cos(pos.x * freq - t * 0.9) + sin(pos.z * freq * 1.1 + t * 0.7),
        sin(pos.x * freq * 0.8 + pos.y * freq * 0.9 + t * 1.1),
    ) * 0.5;

    let wind = pu.wind_box.xy;
    var vel = vec3<f32>(0.0);
    if (kind == 0) {
        // Swamp: 28% meandering bog wisps + 72% slow rising misty spores
        if (sub < 0.28) {
            vel = vec3<f32>(wind * 0.40, 0.0) + curl * 0.95 + vec3<f32>(0.0, 0.0, sin(time * 1.5 + phase * 3.0) * 0.35);
        } else {
            vel = vec3<f32>(wind * 0.35, 0.14 + 0.12 * sub) + curl * 0.35;
        }
    } else if (kind == 1) {
        // Indoor / crypt / manor dust motes: near-weightless slow drift
        vel = vec3<f32>(wind * 0.18, -0.07) + curl * 0.28;
    } else if (kind == 2) {
        // Molten furnace: 45% brisk rising embers + 55% lazy swirling soot ash flakes
        if (sub < 0.45) {
            let rise = 1.65 + 1.85 * fract(phase * 1.73);
            vel = vec3<f32>(wind * 0.80, rise) + curl * 1.65;
        } else {
            let drift_z = 0.28 + 0.45 * sin(time * 1.3 + phase * 2.5);
            vel = vec3<f32>(wind * 0.95, drift_z) + curl * 0.95;
        }
    } else if (kind == 3) {
        // Alpine snow flurries: wind-driven diagonal fall + soft flutter
        let fall = -(1.95 + 1.45 * fract(phase * 2.17));
        let flutter = vec2<f32>(sin(time * 2.1 + phase * 5.0), cos(time * 1.8 + phase * 4.0)) * 0.58;
        vel = vec3<f32>(wind * 2.7 + flutter, fall) + curl * 0.65;
    } else if (kind == 4) {
        // Underwater: 38% buoyant rising micro-bubbles + 62% lazy drifting plankton
        let is_bubble = sub > 0.62;
        let vz = select(sin(time * 0.8 + phase) * 0.12, 0.85 + 0.75 * fract(phase * 1.9), is_bubble);
        vel = vec3<f32>(curl.xy * 0.32, vz);
    } else if (kind == 5) {
        // Enchanted fairy / crystal glints & sunlit pollen: slow upward helical float
        let helix = vec2<f32>(cos(time * 1.1 + phase * 3.0), sin(time * 1.1 + phase * 3.0)) * 0.28;
        vel = vec3<f32>(wind * 0.22 + helix, 0.08 + 0.16 * sin(time * 0.9 + phase)) + curl * 0.34;
    } else if (kind == 6) {
        // Clearleaf woodland: 38% fluttering falling leaves + 62% warm floating dandelion fluff
        if (sub < 0.38) {
            let fall = -(0.72 + 0.62 * fract(phase * 2.31));
            let glide = vec2<f32>(sin(time * 1.85 + phase * 3.0), cos(time * 1.45 + phase * 2.4)) * 0.85;
            let breeze = select(vec2<f32>(0.55, 0.25), wind * 2.2, length(wind) > 0.05);
            vel = vec3<f32>(breeze + glide, fall) + curl * 0.45;
        } else {
            let breeze = select(vec2<f32>(0.22, 0.12), wind * 1.05, length(wind) > 0.05);
            vel = vec3<f32>(breeze, sin(time * 1.1 + phase * 2.0) * 0.18 - 0.06) + curl * 0.42;
        }
    } else if (kind == 7) {
        // Wind-swept desert sand streaks & arena dust: brisk horizontal shear
        let gust = select(vec2<f32>(1.4, 0.45), wind * 3.4, length(wind) > 0.08);
        let speed_mul = select(0.55, 1.35, sub < 0.55);
        vel = vec3<f32>(gust * speed_mul, -0.22 - 0.25 * sub) + curl * 0.55;
    } else if (kind == 8) {
        // Haunted moorland: 24% slow rising spectral wisps + 76% cool mist drift
        if (sub < 0.24) {
            vel = vec3<f32>(wind * 0.35, 0.32 + 0.24 * sin(time * 1.2 + phase)) + curl * 0.68;
        } else {
            vel = vec3<f32>(wind * 0.85, -0.10) + curl * 0.45;
        }
    } else {
        // Coastal sea spray & breezy mist
        let gust = select(vec2<f32>(0.9, 0.3), wind * 2.4, length(wind) > 0.05);
        vel = vec3<f32>(gust, -0.35 + 0.25 * sin(time * 1.6 + phase)) + curl * 0.50;
    }

    pos += vel * dt;
    pos.x = wrap_coord(pos.x, eye.x, half_xy);
    pos.y = wrap_coord(pos.y, eye.y, half_xy);
    pos.z = wrap_coord(pos.z, eye.z, half_z);

    p.pos_phase = vec4<f32>(pos, phase);
    p.vel_size = vec4<f32>(vel, size_seed);
    particles_rw[idx] = p;
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    // x = alpha (0 = pure additive glow, >0 = premultiplied physical particle)
    // y = procedural shape id:
    //     0 = soft glowing orb/firefly, 1 = soft bokeh dust/spore, 2 = 4-point star glint,
    //     3 = pointed fluttering leaf, 4 = 6-point snowflake, 5 = hollow specular bubble,
    //     6 = elongated streak (ember/sand/wisp), 7 = dark tumbling ash flake
    // z = spin/tumble seed, w = species accent
    @location(2) info: vec4<f32>,
};

@vertex
fn vs_render(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var out: VsOut;
    let p = particles_ro[iid];
    let pos = p.pos_phase.xyz;
    let phase = p.pos_phase.w;
    let vel = p.vel_size.xyz;
    let size_seed = p.vel_size.w;
    let sub = fract(phase * 3.719);

    let eye = pu.eye_dt.xyz;
    let time = pu.right_time.w;
    let kind = i32(round(pu.up_kind.w));
    let half_xy = pu.wind_box.z;
    let half_z = pu.wind_box.w;

    let rel = pos - eye;
    let dist = length(rel);
    let near_fade = smoothstep(1.3, 3.6, dist);
    let edge_x = 1.0 - smoothstep(half_xy * 0.72, half_xy * 0.98, abs(rel.x));
    let edge_y = 1.0 - smoothstep(half_xy * 0.72, half_xy * 0.98, abs(rel.y));
    let edge_z = 1.0 - smoothstep(half_z * 0.68, half_z * 0.98, abs(rel.z));
    let box_fade = near_fade * edge_x * edge_y * edge_z;

    if (box_fade <= 0.005 || pu.color_a.a <= 0.005) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec3<f32>(0.0);
        out.info = vec4<f32>(0.0);
        return out;
    }

    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vid];

    var base_r = 0.060 * size_seed;
    var aspect = vec2<f32>(1.0, 1.0);
    var pulse = 1.0;
    var alpha_mode = 0.0; // 0 = pure additive HDR glow, >0 = premultiplied physical flake/leaf/snow
    var shape_id = 1.0;
    var spin = phase + time * 0.4;
    let tint_mix = fract(phase * 5.13);
    var col_base = mix(pu.color_a.rgb, pu.color_b.rgb, tint_mix);

    if (kind == 0) {
        // Swamp: sparse bioluminescent wisps (28%) + misty pale spores (72%)
        if (sub < 0.28) {
            base_r = 0.088 * size_seed;
            pulse = 0.18 + 1.05 * pow(0.5 + 0.5 * sin(time * 2.0 + phase * 4.0), 2.5);
            shape_id = 0.0;
        } else {
            base_r = 0.056 * size_seed;
            pulse = 0.38 + 0.32 * sin(time * 1.1 + phase * 3.0);
            col_base = mix(pu.color_b.rgb, vec3<f32>(0.72, 0.86, 0.78), 0.55) * 0.52;
            alpha_mode = 0.30;
            shape_id = 1.0;
        }
    } else if (kind == 1) {
        // Crypt / manor / indoor dust motes
        base_r = 0.044 * size_seed;
        pulse = 0.42 + 0.52 * sin(time * 1.05 + phase * 3.0);
        alpha_mode = 0.24;
        shape_id = 1.0;
    } else if (kind == 2) {
        // Foundry: glowing stretched embers (45%) + dark charred fluttering ash (55%)
        if (sub < 0.45) {
            base_r = 0.068 * size_seed;
            aspect = vec2<f32>(0.55, 1.85);
            pulse = 0.55 + 0.80 * pow(0.5 + 0.5 * sin(time * 7.8 + phase * 6.0), 1.6);
            shape_id = 6.0;
        } else {
            base_r = 0.072 * size_seed;
            aspect = vec2<f32>(1.25, 0.65);
            spin = phase + time * (1.8 + fract(phase * 2.1) * 2.2);
            col_base = mix(vec3<f32>(0.08, 0.06, 0.05), vec3<f32>(0.22, 0.14, 0.09), tint_mix);
            pulse = 0.85;
            alpha_mode = 0.78;
            shape_id = 7.0;
        }
    } else if (kind == 3) {
        // Alpine snow: 75% crisp 6-point snowflakes + 25% tiny sparkling ice glints
        if (sub < 0.75) {
            base_r = 0.082 * size_seed;
            spin = phase + time * (0.9 + fract(phase * 1.7) * 1.4);
            pulse = 0.80 + 0.20 * sin(time * 3.0 + phase * 5.0);
            alpha_mode = 0.84;
            shape_id = 4.0;
        } else {
            base_r = 0.055 * size_seed;
            pulse = 0.25 + 1.15 * pow(0.5 + 0.5 * sin(time * 4.5 + phase * 7.0), 3.0);
            shape_id = 2.0;
        }
    } else if (kind == 4) {
        // Underwater: hollow specular micro-bubbles (38%) + drifting plankton (62%)
        if (sub > 0.62) {
            base_r = 0.062 * size_seed;
            pulse = 0.78 + 0.22 * sin(time * 2.2 + phase * 3.0);
            alpha_mode = 0.45;
            shape_id = 5.0;
        } else {
            base_r = 0.044 * size_seed;
            pulse = 0.35 + 0.45 * sin(time * 1.5 + phase * 4.0);
            alpha_mode = 0.22;
            shape_id = 1.0;
        }
    } else if (kind == 5) {
        // Fairy Council & Crystal Sanctuaries: 35% 4-point star glints + 65% sunlit pollen motes
        if (sub < 0.35) {
            base_r = 0.088 * size_seed;
            spin = phase * 0.5 + sin(time * 0.8 + phase) * 0.35;
            pulse = 0.22 + 1.05 * pow(0.5 + 0.5 * sin(time * 2.4 + phase * 5.0), 2.6);
            shape_id = 2.0;
        } else {
            base_r = 0.045 * size_seed;
            pulse = 0.40 + 0.45 * sin(time * 1.2 + phase * 3.0);
            col_base *= 0.62;
            alpha_mode = 0.22;
            shape_id = 1.0;
        }
    } else if (kind == 6) {
        // Clearleaf Woodland: 38% tumbling painted leaves + 62% warm sunlit dandelion fluff
        if (sub < 0.38) {
            base_r = 0.135 * size_seed;
            // Leaf tumbles & foreshortens naturally as it flutters
            let flutter_w = 0.48 + 0.52 * abs(cos(time * 2.3 + phase * 3.0));
            aspect = vec2<f32>(1.15, 0.72 * flutter_w);
            spin = phase + sin(time * 1.9 + phase * 2.0) * 1.35;
            // Warm sunlit autumn gold, russet amber, and soft forest olive leaf palette
            let leaf_a = vec3<f32>(0.76, 0.54, 0.16);
            let leaf_b = vec3<f32>(0.52, 0.62, 0.18);
            let leaf_c = vec3<f32>(0.80, 0.38, 0.14);
            col_base = select(mix(leaf_a, leaf_b, tint_mix * 2.0), mix(leaf_b, leaf_c, (tint_mix - 0.5) * 2.0), tint_mix > 0.5);
            pulse = 0.92;
            alpha_mode = 0.92;
            shape_id = 3.0;
        } else {
            base_r = 0.052 * size_seed;
            pulse = 0.42 + 0.48 * sin(time * 1.3 + phase * 3.0);
            alpha_mode = 0.28;
            shape_id = 1.0;
        }
    } else if (kind == 7) {
        // Desert sand streaks & dusty arenas: blowing fine grains + warm drifting dust
        if (sub < 0.55) {
            base_r = 0.055 * size_seed;
            aspect = vec2<f32>(0.42, 2.20);
            pulse = 0.65 + 0.30 * sin(time * 4.0 + phase * 5.0);
            alpha_mode = 0.52;
            shape_id = 6.0;
        } else {
            base_r = 0.068 * size_seed;
            pulse = 0.45 + 0.35 * sin(time * 1.4 + phase * 2.5);
            col_base *= 0.72;
            alpha_mode = 0.36;
            shape_id = 1.0;
        }
    } else if (kind == 8) {
        // Haunted Moor: 24% elongated rising spirit wisps + 76% cool mist specks
        if (sub < 0.24) {
            base_r = 0.095 * size_seed;
            aspect = vec2<f32>(0.68, 1.55);
            pulse = 0.25 + 0.95 * pow(0.5 + 0.5 * sin(time * 1.7 + phase * 4.0), 2.0);
            shape_id = 6.0;
        } else {
            base_r = 0.060 * size_seed;
            pulse = 0.38 + 0.35 * sin(time * 1.1 + phase * 3.0);
            col_base = pu.color_b.rgb * 0.55;
            alpha_mode = 0.28;
            shape_id = 1.0;
        }
    } else {
        // Coastal sea spray & mist
        base_r = 0.058 * size_seed;
        pulse = 0.55 + 0.35 * sin(time * 2.2 + phase * 4.0);
        alpha_mode = 0.44;
        shape_id = 1.0;
    }

    let col = col_base * (pulse * box_fade * pu.color_a.a);

    let cam_right = pu.right_time.xyz;
    let cam_up = pu.up_kind.xyz;

    // Velocity-align elongated streaks (embers, desert sand, rising spirit wisps),
    // otherwise rotate billboard in screen plane by `spin` (leaves, snowflakes, stars).
    var axis_x = cam_right;
    var axis_y = cam_up;
    if (shape_id > 5.5 && shape_id < 6.5) {
        let vx = dot(vel, cam_right);
        let vy = dot(vel, cam_up);
        let vlen = length(vec2<f32>(vx, vy));
        if (vlen > 0.05) {
            let dir_y = vec2<f32>(vx, vy) / vlen;
            let dir_x = vec2<f32>(dir_y.y, -dir_y.x);
            axis_x = cam_right * dir_x.x + cam_up * dir_x.y;
            axis_y = cam_right * dir_y.x + cam_up * dir_y.y;
        }
    } else {
        let cs = cos(spin);
        let sn = sin(spin);
        axis_x = cam_right * cs + cam_up * sn;
        axis_y = -cam_right * sn + cam_up * cs;
    }

    let world_p = pos + axis_x * (corner.x * base_r * aspect.x) + axis_y * (corner.y * base_r * aspect.y);

    out.clip = pu.view_proj * vec4<f32>(world_p, 1.0);
    out.uv = corner;
    out.color = col;
    out.info = vec4<f32>(alpha_mode * box_fade, shape_id, sub, tint_mix);
    return out;
}

@fragment
fn fs_render(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0) {
        discard;
    }
    let shape_id = i32(round(in.info.y));
    var shape = 0.0;
    var shade_mul = 1.0;

    if (shape_id == 0) {
        // Hot glowing pinpoint core + soft halo (rare swamp fireflies / wisps)
        let core = exp(-r2 * 11.0);
        let halo = pow(1.0 - r2, 2.2) * 0.40;
        shape = core + halo;
    } else if (shape_id == 2) {
        // 4-point shimmering fairy / crystal star glint
        let ax = abs(in.uv.x);
        let ay = abs(in.uv.y);
        let cross_arm = exp(-ax * 11.0) * (1.0 - ay) + exp(-ay * 11.0) * (1.0 - ax);
        let core = exp(-r2 * 14.0);
        shape = clamp(core + cross_arm * 0.62, 0.0, 1.35);
    } else if (shape_id == 3) {
        // Pointed painted woodland leaf silhouette with subtle central midrib shading
        let x = in.uv.x;
        let y = in.uv.y;
        let half_w = 0.72 * max(1.0 - x * x, 0.0);
        let leaf_d = abs(y) - half_w;
        shape = 1.0 - smoothstep(-0.08, 0.08, leaf_d);
        if (shape < 0.04) {
            discard;
        }
        // Gentle lighting variation across leaf halves + crisp center vein
        let vein = 1.0 - 0.22 * exp(-abs(y) * 18.0);
        let side_shade = select(0.86, 1.08, y >= 0.0);
        shade_mul = vein * side_shade * (0.85 + 0.15 * (1.0 - abs(x)));
    } else if (shape_id == 4) {
        // Soft 6-fold crystalline snowflake
        let r = sqrt(r2);
        let ang = atan2(in.uv.y, in.uv.x);
        let arm = 0.68 + 0.32 * cos(ang * 6.0);
        shape = smoothstep(arm, 0.10, r);
    } else if (shape_id == 5) {
        // Hollow underwater bubble: translucent center, bright Fresnel rim, tiny top-left glint
        let r = sqrt(r2);
        let rim = smoothstep(0.42, 0.84, r) * (1.0 - smoothstep(0.84, 1.0, r));
        let spec_d = length(in.uv - vec2<f32>(-0.32, 0.32));
        let spec = exp(-spec_d * spec_d * 24.0) * 1.4;
        shape = clamp(0.14 * (1.0 - r2) + rim * 0.90 + spec, 0.0, 1.4);
    } else if (shape_id == 6) {
        // Velocity-aligned streak (molten embers, blowing desert sand, rising spirit wisps)
        let core = exp(-r2 * 5.5);
        let tail = pow(1.0 - r2, 1.6) * 0.45;
        shape = core + tail;
    } else if (shape_id == 7) {
        // Irregular jagged dark soot / ash flake
        let ang = atan2(in.uv.y, in.uv.x);
        let edge = 0.62 + 0.24 * sin(ang * 3.0 + in.info.z * 12.0) + 0.14 * cos(ang * 5.0);
        shape = smoothstep(edge, edge * 0.45, sqrt(r2));
    } else {
        // Soft atmospheric bokeh dust mote / dandelion fluff / swamp spore
        shape = pow(1.0 - r2, 1.9);
    }

    let rgb = in.color * (shape * shade_mul);
    let a = clamp(in.info.x * shape, 0.0, 0.94);
    return vec4<f32>(rgb, a);
}
