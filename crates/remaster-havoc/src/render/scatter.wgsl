// Material-driven procedural 3D surface scatter (tufts, pebbles/rocks, forest
// mushrooms, crystal/ice shards). Renders inside the existing opaque MSAA pass
// so SSAO, directional character shadows, point lights, wind sway, and fog all
// integrate seamlessly with zero extra render-pass overhead.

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
    water_boxes: array<vec4<f32>, 4>,
    water_zs: vec4<f32>,
};

struct Shadow {
    view_proj: mat4x4<f32>,
    params: vec4<f32>,
    sun: vec4<f32>,
    world_view_proj: mat4x4<f32>,
    world_params: vec4<f32>,
};

struct LightGrid {
    origin_cell: vec4<f32>,
    dims: vec4<u32>,
    look: vec4<f32>,
};

struct PointLight {
    position_near: vec4<f32>,
    color_far: vec4<f32>,
    lo_intensity: vec4<f32>,
    hi: vec4<f32>,
};

struct ScatterUniform {
    // xyz = Rayman world position, w = helicopter downdraft intensity (0..1)
    player: vec4<f32>,
    // xyz = Rayman velocity (u/s), w = player_active (0 or 1)
    player_vel: vec4<f32>,
    // Up to 4 secondary grass pushers (flying fist, Globox, Hoodlums, plums):
    // xyz = world pos, w = influence radius (<= 0 inactive)
    movers: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

@group(1) @binding(0) var<uniform> shadow: Shadow;
@group(1) @binding(1) var shadow_map: texture_depth_2d;
@group(1) @binding(2) var shadow_sampler: sampler_comparison;
@group(1) @binding(6) var world_shadow_map: texture_depth_2d;

@group(2) @binding(0) var<uniform> light_grid: LightGrid;
@group(2) @binding(1) var<storage, read> point_lights: array<PointLight>;
@group(2) @binding(2) var<storage, read> light_cells: array<vec2<u32>>;
@group(2) @binding(3) var<storage, read> light_indices: array<u32>;

@group(3) @binding(0) var<uniform> scatter_u: ScatterUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // x: tip/cap tint blend (0..1), y: root AO (0.45..1.0), z: wind flex (0..1), w: crystal sheen (0..1)
    @location(2) props: vec4<f32>,
};

struct InstanceIn {
    // xyz: world anchor, w: uniform scale
    @location(3) pos_scale: vec4<f32>,
    // xyz: local up axis (unit), w: yaw angle (radians)
    @location(4) up_yaw: vec4<f32>,
    // rgb: host baked light * surface albedo, a: per-instance phase seed
    @location(5) base_color: vec4<f32>,
    // rgb: tip / mushroom cap / crystal highlight color, a: emissive hint (0..1)
    @location(6) tip_color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    // x: root AO, y: crystal sheen, z: emissive hint, w: precomputed fog amount
    @location(3) params: vec4<f32>,
    // rgb: precomputed dynamic point light, a: precomputed directional shadow visibility
    @location(4) light_sh: vec4<f32>,
};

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

// Unified coherent wind field matching `level.wgsl`, `shells.wgsl`, and `wind.rs`.
fn wind_at(p: vec2<f32>, time: f32) -> vec3<f32> {
    let dir = camera.wind_steady.xy;
    let side = vec2<f32>(-dir.y, dir.x);
    let steady = camera.wind_steady.z;
    let turbulence = camera.wind_extra.x;
    let travel = camera.wind_extra.yz;
    let mean_angle = camera.wind_extra.w;
    let md = vec2<f32>(cos(mean_angle), sin(mean_angle));
    let ms = vec2<f32>(-md.y, md.x);
    let q = p - travel;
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
    var blow = steady * breeze * swell;
    for (var gi = 0u; gi < 8u; gi++) {
        let a = camera.wind_gusts[gi * 2u];
        if (a.z <= 0.0) {
            continue;
        }
        let b = camera.wind_gusts[gi * 2u + 1u];
        let d = p - a.xy;
        let gdir = vec2<f32>(cos(a.w), sin(a.w));
        let gside = vec2<f32>(-gdir.y, gdir.x);
        let u = -dot(d, gdir) / max(b.x, 0.1);
        if (u <= -0.50 || u >= 6.0) {
            continue;
        }
        let c = dot(d, gside) / max(b.y, 0.1);
        let rag = 0.80 + 0.32 * wind_noise2(vec2<f32>(c * 0.9 + b.z, b.z * 0.7));
        let across_env = exp(-c * c) * rag;
        let s = clamp((u + 0.50) / 0.28, 0.0, 24.0);
        let profile = (s * s * s / 27.0) * exp(3.0 - s);
        let g = a.z * across_env * profile;
        push += gdir * g;
        blow += g;
    }
    let soft = push / (1.0 + 0.55 * length(push));
    return vec3<f32>(soft, clamp(blow, 0.0, 1.5));
}

fn build_basis(up_in: vec3<f32>, yaw: f32) -> mat3x3<f32> {
    let up = normalize(up_in);
    let ref_v = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.94);
    let t0 = normalize(cross(ref_v, up));
    let b0 = cross(up, t0);
    let c = cos(yaw);
    let s = sin(yaw);
    let right = t0 * c + b0 * s;
    let fwd = b0 * c - t0 * s;
    return mat3x3<f32>(right, fwd, up);
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VertexOut {
    var out: VertexOut;
    let anchor = inst.pos_scale.xyz;
    let dist = distance(anchor, camera.eye.xyz);
    // Smooth scale-in from 52u -> 36u; early-cull invisible tufts before basis/wind/light work.
    let fade = 1.0 - smoothstep(36.0, 52.0, dist);
    if (fade < 0.02) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let scale = inst.pos_scale.w * fade;

    let basis = build_basis(inst.up_yaw.xyz, inst.up_yaw.w);
    var local_p = basis * (v.position * scale);
    var wn = normalize(basis * v.normal);

    // Interactive grass physics + wind/gust sway on flexible grass tufts (`props.z > 0`).
    // Rocks, mushrooms, and crystals have `props.z == 0` so they remain firmly planted.
    let flex = v.props.z;
    if (flex > 0.01 && fade > 0.01) {
        let t = camera.time.x;
        let phase = inst.base_color.a * 6.283185;
        var push_xy = vec2<f32>(0.0);
        if (camera.wind_steady.w > 0.5) {
            // Exact same wind wave & rolling gusts as level plants (`level.wgsl`)
            // and shell turf (`shells.wgsl`), plus subtle per-tuft organic breath.
            let w = wind_at(anchor.xy, t);
            let dir = camera.wind_steady.xy;
            let side = vec2<f32>(-dir.y, dir.x);
            let mean_angle = camera.wind_extra.w;
            let md = vec2<f32>(cos(mean_angle), sin(mean_angle));
            let ms = vec2<f32>(-md.y, md.x);
            let q = anchor.xy - camera.wind_extra.yz;
            let micro = sin(dot(q, md) * 0.12 - t * 0.95 + phase * 0.35) * 0.024;
            let micro_side = cos(dot(q, ms) * 0.10 - t * 0.78 + phase * 0.45) * 0.015;
            push_xy = w.xy * 0.82 + (dir * micro + side * micro_side) * (0.14 + w.z * 0.55);
        } else {
            let calm_sway = sin(t * 1.15 + phase + anchor.x * 0.14 + anchor.y * 0.11) * 0.06;
            push_xy = vec2<f32>(0.85, 0.52) * calm_sway;
        }

        // Blend anchor + vertex XY so individual blades of a 9-blade tuft split
        // cleanly left/right right around Rayman's feet and body.
        let sample_xy = anchor.xy + local_p.xy * 0.55;
        var react_xy = vec2<f32>(0.0);

        // 1. Rayman footstep/body parting + running wake + helicopter vortex downdraft
        if (scatter_u.player_vel.w > 0.5) {
            let d_xy = sample_xy - scatter_u.player.xy;
            let r2 = dot(d_xy, d_xy);
            if (r2 < 26.0) {
                let r_xy = sqrt(r2);
                // If dead-center under Rayman, fall back to blade's own radial direction
                let blade_dir = select(vec2<f32>(cos(phase), sin(phase)), normalize(local_p.xy), length(local_p.xy) > 0.01);
                let rad_dir = select(blade_dir, d_xy / r_xy, r_xy > 0.04);
                let dz_foot = abs(anchor.z - scatter_u.player.z);
                if (r_xy < 2.25 && dz_foot < 2.1) {
                    let z_w = 1.0 - smoothstep(0.75, 2.1, dz_foot);
                    let r_w = 1.0 - smoothstep(0.30, 2.25, r_xy);
                    let core_w = 1.0 - smoothstep(0.15, 0.95, r_xy);
                    // Strong radial parting + gentle forward running wake push
                    let vel_xy = scatter_u.player_vel.xy;
                    let spd = length(vel_xy);
                    let wake = select(vec2<f32>(0.0), (vel_xy / max(spd, 0.1)) * min(spd * 0.035, 0.35), spd > 0.5);
                    let flutter = 1.0 + 0.08 * sin(t * 14.0 + phase * 3.0);
                    react_xy += (rad_dir * (0.95 + core_w * 0.65) + wake * 0.45) * (r_w * z_w * 1.45 * flutter);
                }

                // Helicopter hair radial vortex downdraft
                let heli = scatter_u.player.w;
                let dz_heli = scatter_u.player.z - anchor.z;
                if (heli > 0.05 && dz_heli > -0.5 && dz_heli < 5.6 && r_xy < 5.0) {
                    let h_fall = 1.0 - smoothstep(1.5, 5.6, max(dz_heli, 0.0));
                    let r_fall = (1.0 - smoothstep(0.45, 5.0, r_xy)) * smoothstep(0.05, 0.42, r_xy);
                    let swirl = vec2<f32>(-rad_dir.y, rad_dir.x);
                    let pulse = 0.76 + 0.24 * sin(t * 21.0 - r_xy * 3.6 + phase);
                    let blast = heli * h_fall * r_fall * pulse;
                    react_xy += (rad_dir * 0.80 + swirl * 0.60) * (blast * 1.65);
                }
            }
        }

        // 2. Nearby secondary movers (flying fist `YAM_Poing`, Globox, Hoodlums, plums)
        for (var mi = 0u; mi < 4u; mi++) {
            let m = scatter_u.movers[mi];
            if (m.w <= 0.05) {
                continue;
            }
            let d_xy = sample_xy - m.xy;
            let r2 = dot(d_xy, d_xy);
            if (r2 < m.w * m.w) {
                let dz = abs(anchor.z - m.z);
                if (dz < 2.2) {
                    let r_xy = sqrt(r2);
                    let blade_dir = select(vec2<f32>(cos(phase), sin(phase)), normalize(local_p.xy), length(local_p.xy) > 0.01);
                    let rad_dir = select(blade_dir, d_xy / r_xy, r_xy > 0.04);
                    let z_w = 1.0 - smoothstep(0.85, 2.2, dz);
                    let r_w = 1.0 - smoothstep(m.w * 0.18, m.w, r_xy);
                    react_xy += rad_dir * (r_w * z_w * 1.25);
                }
            }
        }

        // Arc-length preserving 3D bend: roots stay anchored while upper blades pivot
        // downward cleanly without stretching or clipping underground.
        let total_xy = push_xy + react_xy;
        let bend_mag = length(total_xy);
        if (bend_mag > 1e-4) {
            let bend_dir = total_xy / bend_mag;
            // Non-linear saturation caps bend at ~78 degrees (1.36 rad) so blades flatten
            // naturally under Rayman's boots without inverting through the floor.
            let flex_curve = pow(flex, 1.15);
            let angle = (1.36 * bend_mag) / (1.0 + bend_mag * 0.72) * flex_curve;
            let h_blade = max(local_p.z, 0.05 * scale);
            let horiz = sin(angle) * h_blade * 1.18;
            let drop = (1.0 - cos(angle)) * h_blade * 0.90;
            local_p += vec3<f32>(bend_dir.x * horiz, bend_dir.y * horiz, -drop);
            // Tilt blade normal smoothly with the bend so parted grass catches sunlit highlights
            wn = normalize(wn + vec3<f32>(bend_dir.x, bend_dir.y, 0.0) * (sin(angle) * 0.72));
        }
    }

    let world = anchor + local_p;

    // Evaluate directional shadow, tiled point lights, and fog per vertex (scatter props
    // are < 0.65u tall, cutting 4× MSAA fragment texture/storage reads by ~3×).
    let sh = directional_shadow(world, wn);
    let pt_light = select(vec3<f32>(0.0), eval_point_lights(world, wn), dist < 38.0);
    let fog = fog_amount(dist);

    out.clip = camera.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.normal = wn;
    out.albedo = mix(inst.base_color.rgb, inst.tip_color.rgb, v.props.x);
    out.params = vec4<f32>(v.props.y, v.props.w, inst.tip_color.a, fog);
    out.light_sh = vec4<f32>(pt_light, sh);
    return out;
}

fn directional_shadow(world: vec3<f32>, n: vec3<f32>) -> f32 {
    var vis = 1.0;
    if (shadow.params.x > 0.0) {
        let clip = shadow.view_proj * vec4<f32>(world + n * 0.05, 1.0);
        let ndc = clip.xyz / max(clip.w, 1e-5);
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x >= 0.01 && uv.x <= 0.99 && uv.y >= 0.01 && uv.y <= 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
            let d = clamp(ndc.z - shadow.params.z, 0.0, 1.0);
            let lit = textureSampleCompareLevel(shadow_map, shadow_sampler, uv, d);
            vis = min(vis, mix(1.0 - shadow.params.x, 1.0, lit));
        }
    }
    let ws = shadow.world_params.x;
    if (ws > 0.001) {
        let wp = shadow.world_view_proj * vec4<f32>(world + n * 0.22, 1.0);
        let wuv = vec2<f32>(wp.x * 0.5 + 0.5, 0.5 - wp.y * 0.5);
        let wedge = min(min(wuv.x, 1.0 - wuv.x), min(wuv.y, 1.0 - wuv.y));
        if (wedge > 0.0 && wp.z > 0.0 && wp.z < 1.0) {
            let rz = clamp(wp.z - shadow.world_params.z, 0.0, 1.0);
            let lit = textureSampleCompareLevel(world_shadow_map, shadow_sampler, wuv, rz);
            vis = min(vis, 1.0 - ws * (1.0 - lit) * smoothstep(0.0, 0.12, wedge));
        }
    }
    return vis;
}

fn eval_point_lights(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (light_grid.look.x <= 0.001 || light_grid.dims.x == 0u) {
        return vec3<f32>(0.0);
    }
    let cell_f = (world - light_grid.origin_cell.xyz) / max(light_grid.origin_cell.w, 1e-3);
    let ci = vec3<i32>(floor(cell_f));
    if (ci.x < 0 || ci.y < 0 || ci.z < 0 ||
        u32(ci.x) >= light_grid.dims.x || u32(ci.y) >= light_grid.dims.y || u32(ci.z) >= light_grid.dims.z) {
        return vec3<f32>(0.0);
    }
    let flat = (u32(ci.z) * light_grid.dims.y + u32(ci.y)) * light_grid.dims.x + u32(ci.x);
    let span = light_cells[flat];
    var acc = vec3<f32>(0.0);
    let n_lights = min(span.y, 8u);
    for (var i = 0u; i < n_lights; i++) {
        let li = light_indices[span.x + i];
        let l = point_lights[li];
        if (l.lo_intensity.w <= 0.0) {
            continue;
        }
        let to_l = l.position_near.xyz - world;
        let d2 = dot(to_l, to_l);
        let far = l.color_far.w;
        if (d2 >= far * far) {
            continue;
        }
        let dist = sqrt(d2);
        let ldir = to_l / max(dist, 1e-4);
        let ndl = max(dot(n, ldir), 0.15);
        let att = 1.0 - smoothstep(l.position_near.w, far, dist);
        acc += l.color_far.rgb * (att * att * l.lo_intensity.w * ndl * 0.45);
    }
    return acc * light_grid.look.x;
}

fn fog_amount(d: f32) -> f32 {
    if (camera.fog_color.a == 0.0) {
        return 0.0;
    }
    let f = camera.fog;
    var t = select(0.0, 1.0, d >= f.x);
    if (f.y > f.x) {
        t = clamp((d - f.x) / (f.y - f.x), 0.0, 1.0);
    }
    return mix(f.z, f.w, t);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    let view = normalize(camera.eye.xyz - in.world);
    let sun_dir = normalize(select(vec3<f32>(0.35, 0.25, 0.90), -shadow.sun.xyz, length(shadow.sun.xyz) > 0.01));

    // Stylized wrap-Lambert directional + hemisphere shading matching Rayman 3's warm/cool balance.
    let ndl = dot(n, sun_dir);
    let wrap = clamp((ndl + 0.42) * (1.0 / 1.42), 0.0, 1.0);
    let hemi = mix(0.76, 1.12, n.z * 0.5 + 0.5);
    let sh = in.light_sh.a;

    var lit = in.albedo * in.params.x * (hemi * (0.72 + 0.36 * wrap * sh) + in.light_sh.rgb);

    // Specular / fresnel glaze on crystal & ice shards (`params.y > 0.5`) or subtle organic rim.
    let ndv = clamp(dot(n, view), 0.0, 1.0);
    let om = 1.0 - ndv;
    let fres = om * om * om;
    let crystal = in.params.y;
    if (crystal > 0.1) {
        let half_v = normalize(sun_dir + view);
        let spec = pow(max(dot(n, half_v), 0.0), 42.0) * 0.85 * sh;
        let rim = fres * 0.55;
        lit += (in.albedo * 0.35 + vec3<f32>(0.65, 0.82, 1.0) * 0.65) * (spec + rim) * crystal;
        lit += in.albedo * (in.params.z * 0.22 * crystal);
    } else {
        // Subtle organic rim / backlit grass translucency
        let rim = fres * 0.12 * (0.4 + 0.6 * wrap);
        lit += in.albedo * rim;
    }

    let rgb = mix(lit, camera.fog_color.rgb, in.params.w);
    return vec4<f32>(rgb, 1.0);
}
