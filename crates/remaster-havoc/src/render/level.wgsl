// Static level geometry: up to two texture layers, baked per-vertex light.
// Colours are combined in gamma space, as the original renderer did.

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    // x: seconds since the level was shown
    time: vec4<f32>,
    // rgb: fog colour, a: 1 with fog
    fog_color: vec4<f32>,
    // near, far, amount at near, amount from far on
    fog: vec4<f32>,
    background: vec4<f32>,
    // xyz: normal, w: distance; points with dot(normal, p) < distance are
    // cut away (reflection pass); a zero normal keeps everything
    clip: vec4<f32>,
    // The wind (wind.rs). steady: xy direction, z strength, w 1 when blowing.
    // extra: x turbulence. gusts: per gust two vectors; xy centre of the
    // front, z amplitude, w direction (radians); x length, y width, z seed
    wind_steady: vec4<f32>,
    wind_extra: vec4<f32>,
    wind_gusts: array<vec4<f32>, 16>,
    // Up to 4 nearby visible non-lava/non-acid water XY bounds [lo.x, lo.y, hi.x, hi.y]
    // and their surface heights `water_zs` (< -1e8 means unused).
    water_boxes: array<vec4<f32>, 4>,
    water_zs: vec4<f32>,
};

struct Material {
    // xy: layer 0 scroll per second (u, v), zw: layer 1
    scroll: vec4<f32>,
    // x: layer count, y: layer 1 operation,
    // z: blending (0 none or cut-out, 1 additive, 2 alpha), w: 1 when the
    // surface takes no shadows (characters)
    params: vec4<u32>,
    // modern water (see water.wgsl)
    water: vec4<f32>,
    water2: vec4<f32>,
    // plants: x how far they bend, y how much the leaves shake; 0 = still
    wind: vec4<f32>,
    // xy: where a script put layer 0's texture (FixeDecalageTexture),
    // z: snow sparkle, w: Modern reflection-mask scale (`1.0` default, `< 1.0` rough stone)
    offset: vec4<f32>,
    // Per-sector fog override: rgb = sector fog colour,
    // a = 0.0 inherit camera fog, > 0.5 use this sector's fog, < -0.5 disable fog (virtual skybox).
    fog_color: vec4<f32>,
    // near, far, blend_near, blend_far when fog_color.a > 0.5
    fog_params: vec4<f32>,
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
@group(1) @binding(3) var tex1: texture_2d<f32>;
@group(1) @binding(4) var samp1: sampler;

// Shadows of characters & static world/foliage (shadow.rs)
struct Shadow {
    view_proj: mat4x4<f32>,
    // x: how much light a character shadow takes away (0: none), y: one texel, z: bias
    params: vec4<f32>,
    // xyz: sun travel direction, w: depth span (far - near) in world units
    sun: vec4<f32>,
    // Static world + wind-swaying foliage sun shadow cascade
    world_view_proj: mat4x4<f32>,
    // x: world shadow strength (0: off), y: 1 / WORLD_MAP_SIZE, z: depth bias, w: depth span
    world_params: vec4<f32>,
};
@group(2) @binding(0) var<uniform> shadow: Shadow;
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_sampler: sampler_comparison;
// Interactive snow / sand / mud deformation heightfield (deform.rs)
struct DeformInfo {
    // xy = field world min corner, z = world span, w = 1 when active else 0
    rect: vec4<f32>,
};
@group(2) @binding(3) var<uniform> deform_info: DeformInfo;
@group(2) @binding(4) var deform_tex: texture_2d<f32>;
@group(2) @binding(5) var deform_samp: sampler;
@group(2) @binding(6) var world_shadow_map: texture_depth_2d;
// World-space CPU-baked sky-exposure heightmap for sky-occluded rain puddles & wet stone (rain.rs)
struct RainInfo {
    rect: vec4<f32>,
    params: vec4<f32>,
};
@group(2) @binding(7) var<uniform> rain_info: RainInfo;
@group(2) @binding(8) var rain_map: texture_2d<f32>;

// The levels' point lights (lights.rs): a grid of cells that list the lights
// reaching them, and the shadow maps of the nearest few (light_pass.rs)
struct LightGrid {
    // xyz: the grid's low corner, w: a cell's width
    origin_cell: vec4<f32>,
    // xyz: cells in each direction
    dims: vec4<u32>,
    // x: how strongly the lights shine (0: off), y: the share of baked light that stays
    look: vec4<f32>,
};
struct PointLight {
    // xyz: where, w: radius of full strength
    position_near: vec4<f32>,
    // rgb: colour, w: reach
    color_far: vec4<f32>,
    // xyz: low corner of its sector's box, w: intensity
    lo_intensity: vec4<f32>,
    hi: vec4<f32>,
};
struct PointShadows {
    // per slot: x the light's index, y 1 when its map is ready
    slots: array<vec4<f32>, 6>,
    // per slot six faces: +x -x +y -y +z -z
    faces: array<mat4x4<f32>, 36>,
    // Up to 4 transient real-time dynamic lights (explosions, shockwaves, shield flares):
    // xyz = world position, w = reach radius (<= 0 off)
    dyn_pos_radius: array<vec4<f32>, 4>,
    // rgb = HDR colour, w = intensity
    dyn_color_intensity: array<vec4<f32>, 4>,
};
@group(3) @binding(0) var<uniform> light_grid: LightGrid;
@group(3) @binding(1) var<storage, read> point_lights: array<PointLight>;
@group(3) @binding(2) var<storage, read> light_cells: array<vec2<u32>>;
@group(3) @binding(3) var<storage, read> light_indices: array<u32>;
@group(3) @binding(4) var<uniform> point_shadows: PointShadows;
@group(3) @binding(5) var point_shadow_maps: texture_depth_2d_array;
@group(3) @binding(6) var point_shadow_sampler: sampler_comparison;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) uv1: vec2<f32>,
    // how much of layer 0 and layer 1 shows at this vertex
    @location(4) weights: vec2<f32>,
    // plants in the wind (foliage.rs): height 0..1, height in units, piece
    // seed, distance from the piece's centre
    @location(5) wind: vec4<f32>,
    // smooth world-space vertex normal (zero falls back to geometric face normal)
    @location(6) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv0: vec2<f32>,
    @location(2) uv1: vec2<f32>,
    @location(3) weights: vec2<f32>,
    @location(4) world: vec3<f32>,
    @location(5) normal: vec3<f32>,
    // characters: x = dynamic wetness (0..1), y = skin/fabric SSS hint
    @location(6) extra: vec2<f32>,
};

// ---- wind -----------------------------------------------------------------
// No sine waves: gusts that roll over the land, steady wind that drifts in
// patches, and noise. Nothing is stored per plant; where a gust is decides how
// a point moves.

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn hash2(p: vec2<i32>) -> f32 {
    return f32(pcg(u32(p.x) + pcg(u32(p.y)))) / 4294967295.0;
}

// Smooth random numbers (value noise), 0..1.
fn noise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<i32>(1, 0)), u.x), mix(hash2(i + vec2<i32>(0, 1)), hash2(i + vec2<i32>(1, 1)), u.x), u.y);
}

// How the wind pushes plants & grass at `p` (shared identically with `scatter.wgsl`,
// `shells.wgsl`, and `wind.rs` so foliage, grass tufts, shell turf, and cloth move in unison):
// xy is the horizontal push, z is local wind speed for gentle leaf rustle.
// All spatial wave coordinates use the constant per-level mean axes (`wind_extra.w`)
// and CPU-integrated smooth advection (`wind_extra.yz`) so plants far from the world
// origin never suffer phase-whip jitter when the wind gently turns.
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
    let breeze = 0.74 + 0.52 * noise2(q * 0.011);
    let swell_a = sin(along_q * 0.085 + across_q * 0.022 - time * 0.65);
    let swell_b = sin(along_q * 0.145 - across_q * 0.045 - time * 1.05 + 1.4);
    let swell = 0.92 + 0.34 * (swell_a * 0.68 + swell_b * 0.32);
    var push = dir * (steady * breeze * swell);
    let cross_wave = sin(across_q * 0.065 + along_q * 0.025 - time * 0.52) * 0.65
        + sin(along_q * 0.045 - time * 0.34 + 2.1) * 0.35;
    push += side * (cross_wave * steady * (0.05 + 0.14 * turbulence));
    var blow = steady * breeze * swell;
    for (var i = 0u; i < 8u; i++) {
        let a = camera.wind_gusts[i * 2u];
        if (a.z <= 0.0) {
            continue;
        }
        let b = camera.wind_gusts[i * 2u + 1u];
        let d = p - a.xy;
        let gdir = vec2<f32>(cos(a.w), sin(a.w));
        let gside = vec2<f32>(-gdir.y, gdir.x);
        let u = -dot(d, gdir) / max(b.x, 0.1);
        if (u <= -0.50 || u >= 6.0) {
            continue;
        }
        let c = dot(d, gside) / max(b.y, 0.1);
        let rag = 0.80 + 0.32 * noise2(vec2<f32>(c * 0.9 + b.z, b.z * 0.7));
        let across_env = exp(-c * c) * rag;
        // C^2-continuous asymmetric Erlang-3 gust pulse (zero discontinuity at leading edge).
        let s = clamp((u + 0.50) / 0.28, 0.0, 24.0);
        let profile = (s * s * s / 27.0) * exp(3.0 - s);
        let g = a.z * across_env * profile;
        push += gdir * g;
        blow += g;
    }
    let soft = push / (1.0 + 0.55 * length(push));
    return vec3<f32>(soft, clamp(blow, 0.0, 1.5));
}

fn wind_offset(pos: vec3<f32>, wind: vec4<f32>) -> vec3<f32> {
    let time = camera.time.x;
    let w = wind_at(pos.xy, time);
    let push = w.xy;
    let strength = length(push);
    let dir = camera.wind_steady.xy;
    let dir_side = vec2<f32>(-dir.y, dir.x);
    let lean = select(dir, push / strength, strength > 1e-4);
    // Constant per-level axes so spatial phases never whip when the wind gently turns.
    let mean_angle = camera.wind_extra.w;
    let md = vec2<f32>(cos(mean_angle), sin(mean_angle));
    let ms = vec2<f32>(-md.y, md.x);
    let q = pos.xy - camera.wind_extra.yz;
    let t = pow(clamp(wind.x, 0.0, 1.0), 1.65);
    // Smooth, arc-length-preserving bend rooted strictly at the base (`wind.x == 0 -> offset == 0`),
    // unified with 3D grass tufts (`scatter.wgsl`) and shell turf (`shells.wgsl`).
    let lever = min(abs(wind.y), 5.8);
    let theta = min(strength * material.wind.x * 0.44 * t, 0.70);
    let along = lever * sin(theta);
    // Gentle figure-8 lateral sway proportional to wind strength (zero when calm,
    // no per-card random phase that would shear overlapping fronds apart).
    let across = lever * t * material.wind.x * 0.042 * strength
        * sin(dot(q, ms) * 0.075 + dot(q, md) * 0.025 - time * 0.68);
    var offset = vec3<f32>(
        lean * along + dir_side * across,
        select(lever, -lever, wind.y < 0.0) * (cos(theta) - 1.0),
    );
    // Subtle, spatially coherent leaf-tip breath (slow organic drift, zero buzzing
    // and zero per-piece seed splitting between touching leaf cards).
    let phase = dot(q, md) * 0.14 + dot(q, ms) * 0.09 + pos.z * 0.18;
    let breath_a = sin(phase - time * 1.15);
    let breath_b = sin(phase * 1.43 - time * 1.75 + 1.1);
    let breath_amp = material.wind.y * clamp(w.z, 0.0, 1.2) * min(wind.w, 1.6) * t * 0.012;
    offset += vec3<f32>(
        dir * (breath_a * 0.65 + breath_b * 0.35) + dir_side * (breath_b * 0.40),
        breath_a * 0.18,
    ) * breath_amp;
    return offset;
}

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
    var out: VertexOut;
    var position = v.position;
    var normal = v.normal;
    if (inst > 0u) {
        let mv = movers[inst];
        position = (mv.model * vec4<f32>(position, 1.0)).xyz;
        if (dot(normal, normal) > 1e-8) {
            let wn = (mv.normal * vec4<f32>(normal, 0.0)).xyz;
            let wn2 = dot(wn, wn);
            normal = select(vec3<f32>(0.0), wn * inverseSqrt(wn2), wn2 > 1e-8);
        }
    }
    if (material.wind.x > 0.0 && camera.wind_steady.w > 0.0) {
        position += wind_offset(position, v.wind);
    } else if (material.params.z != 1u && material.params.z != 3u && material.water2.x > 3.5 && material.water.y > 0.0) {
        // Gentle cave-draft billow on hanging cobweb curtains: top edge (uv0.y == 0)
        // stays anchored to the rock vault while lower tattered drapes drift softly.
        let t = camera.time.x;
        let hang = clamp(v.uv0.y, 0.0, 1.0);
        let sway_w = hang * hang * material.water.y;
        let gust = sin(t * 0.95 + position.x * 0.19 + position.y * 0.13) * 0.65
            + sin(t * 1.75 + position.y * 0.27 - position.x * 0.11) * 0.35;
        let cross_w = cos(t * 0.72 + position.x * 0.15 - position.z * 0.18);
        position += vec3<f32>(gust * 0.18 * sway_w, cross_w * 0.14 * sway_w, sin(t * 1.3 + position.x * 0.2) * 0.05 * sway_w);
    } else if (camera.time.y > 0.5 && material.water.w > 0.01 && deform_info.rect.w > 0.5 && normal.z > 0.48 && v.wind.w > 0.01) {
        // Physical snow / sand / mud vertex depression into carved footprint tracks + raised displaced rim.
        // `v.wind.w` is pinned to 0.0 along non-deformable material/sector/wall boundaries so snow
        // footprints never tear open seams next to ice floors or cliffs.
        let duv = (position.xy - deform_info.rect.xy) / max(deform_info.rect.z, 1.0);
        if (duv.x > 0.02 && duv.x < 0.98 && duv.y > 0.02 && duv.y < 0.98) {
            let def = textureSampleLevel(deform_tex, deform_samp, duv, 0.0);
            let edge = smoothstep(0.02, 0.10, min(min(duv.x, 1.0 - duv.x), min(duv.y, 1.0 - duv.y)));
            let dz = (-def.r * 0.24 + def.g * 0.08) * material.water.w * edge * v.wind.w;
            position.z += dz;
        }
    }
    out.clip = camera.view_proj * vec4<f32>(position, 1.0);
    out.color = v.color;
    let t = camera.time.x;
    out.uv0 = v.uv0 + material.scroll.xy * t + material.offset.xy;
    out.uv1 = v.uv1 + material.scroll.zw * t;
    out.weights = v.weights;
    out.world = position;
    out.normal = normal;
    // Characters pack `(wetness, sss_hint)` in `v.wind.xy`.
    out.extra = select(vec2<f32>(0.0), v.wind.xy, (material.params.w & 1u) != 0u);
    return out;
}

struct Shaded {
    color: vec4<f32>,
    // Reflective surfaces: rgb is what the surface turns towards, a how
    // much of what lies behind it (the mirrored copy of the scene that the
    // levels build under such surfaces) shows through.
    reflection: vec4<f32>,
};

fn shade(in: VertexOut, t0: vec4<f32>, t1: vec4<f32>, color: vec4<f32>) -> Shaded {
    let base = color * t0;
    // Avoid squaring `in.weights.x` (`w²`) on blended/additive draws:
    // - additive (`params.z == 1`): premultiply layer 0 once (`rgb * a * w0`) so
    //   additive layer 1 (`t1.rgb * t1.a * w1`) contributes independently even
    //   where `w0 == 0` (e.g. `sk8_00` `node 241` warp/galaxy nebula).
    // - single-layer alpha (`params.z == 2, params.x <= 1`): scale only alpha by
    //   `w0` because the final premultiply (`rgb * c.a`) applies alpha once.
    // - opaque / multi-layer blended: preserve original `mix(0, base, w0)`.
    var c: vec4<f32>;
    if (material.params.z == 1u) {
        c = vec4<f32>(base.rgb * (base.a * in.weights.x), 1.0);
    } else if (material.params.z == 2u && material.params.x <= 1u) {
        c = vec4<f32>(base.rgb, base.a * in.weights.x);
    } else {
        c = mix(vec4<f32>(0.0), base, in.weights.x);
    }
    var reflection = vec4<f32>(0.0);
    if (material.params.x > 1u) {
        let w = in.weights.y;
        switch material.params.y {
            // additive
            case 1u: { c = c + vec4<f32>(t1.rgb * t1.a * w, 0.0); }
            // alpha-blended over layer 0 (e.g. crevice/detail overlays like `charact/pickup.gf`
            // over `sfx/gold02_txy_reflect.gf` crowns or chrome armor trim)
            case 3u: { c = vec4<f32>(mix(c.rgb, (color * t1).rgb, t1.a * w), c.a); }
            // multiply
            case 4u: { c = c * mix(vec4<f32>(1.0), vec4<f32>(t1.rgb, 1.0), t1.a * w); }
            // lightmap
            case 6u: { c = c + vec4<f32>(t1.rgb * w, 0.0); }
            // reflection mask: the texture's alpha is the reflection strength
            case 9u: { reflection = vec4<f32>(t1.rgb, t1.a * w); }
            // blended over the layer below
            default: { c = mix(c, color * t1, w); }
        }
    }
    return Shaded(c, reflection);
}

// How much of the sector's fog + subtle low-altitude valley mist covers this point (0..1).
fn fog_amount(world: vec3<f32>, d: f32) -> f32 {
    if (material.fog_color.a < -0.5) {
        return 0.0;
    }
    let use_mat = material.fog_color.a > 0.5;
    if (!use_mat && camera.fog_color.a == 0.0) {
        return 0.0;
    }
    let f = select(camera.fog, material.fog_params, use_mat);
    var t = select(0.0, 1.0, d >= f.x);
    if (f.y > f.x) {
        t = clamp((d - f.x) / (f.y - f.x), 0.0, 1.0);
    }
    var amount = mix(f.z, f.w, t);
    // Subtle modern aerial depth: gently enriches low-altitude valley mist while
    // strictly respecting the sector's authored far distance and maximum fog
    // density (`f.w`) so distant landmarks (e.g. `moor_19` Céloche & hills) and
    // skybox domes never wash out into flat solid silhouettes.
    if (camera.time.y > 0.5 && f.w > 0.01) {
        let ray_up = (world.z - camera.eye.z) / max(d, 0.001);
        let sky_clear = 1.0 - smoothstep(0.08, 0.36, ray_up);
        let far_ref = max(f.y, 120.0);
        let dist_mist = smoothstep(max(f.x, 24.0), far_ref, d);
        let below_eye = clamp((camera.eye.z - world.z + 4.0) / 36.0, 0.0, 1.0);
        let valley_mist = dist_mist * below_eye * sky_clear * (0.18 * f.w);
        amount = min(amount + valley_mist * (1.0 - amount), max(f.w, 0.85));
    }
    return amount;
}

// Blend fog colour smoothly toward non-black sky clear colours near the sector's
// authored far distance (never darkening black-background outdoor skybox domes
// or leaking an indoor camera sector's background onto distant outdoor sectors).
fn fog_tint(d: f32) -> vec3<f32> {
    let use_mat = material.fog_color.a > 0.5;
    let base_rgb = select(camera.fog_color.rgb, material.fog_color.rgb, use_mat);
    let same_zone = !use_mat || length(material.fog_color.rgb - camera.fog_color.rgb) < 0.04;
    if (camera.time.y > 0.5 && same_zone && camera.background.a > 0.5) {
        let bg_luma = dot(camera.background.rgb, vec3<f32>(0.299, 0.587, 0.114));
        if (bg_luma > 0.04) {
            let f = select(camera.fog, material.fog_params, use_mat);
            let far_ref = max(f.y, 120.0);
            return mix(base_rgb, camera.background.rgb, smoothstep(far_ref * 0.55, far_ref * 1.15, d) * 0.65);
        }
    }
    return base_rgb;
}

// How much light reaches a point after the characters' shadows (0..1). Edges
// are soft (nine taps), fade out towards the map's border, and attenuate by
// caster-to-receiver distance and surface facing so character shadows never
// punch through solid floors onto lower walls or double up on undersides.
// Static world + wind-swaying foliage dappled sun shadows (Modern mode only).
// Uses normal-offset bias (zero shadow acne on sculpted/curved meshes), 9-tap
// rotated soft PCF, and baked-luminance gating so indoor caves and already-dark
// artist shadows never double-darken to black.
fn world_shadow_light(world: vec3<f32>, n_geo: vec3<f32>, baked_luma: f32, dynamic_luma: f32, is_char: bool) -> f32 {
    let strength = shadow.world_params.x;
    if (strength <= 0.001) {
        return 1.0;
    }
    let sun_facing = smoothstep(0.06, 0.36, dot(n_geo, -shadow.sun.xyz));
    if (sun_facing <= 0.001) {
        return 1.0;
    }
    // Only apply world sun shadow to sunlit surfaces (keeps baked cave/shade intact)
    let sunlit_gate = select(smoothstep(0.28, 0.72, baked_luma), 1.0, is_char);
    if (sunlit_gate <= 0.001) {
        return 1.0;
    }
    let p = shadow.world_view_proj * vec4<f32>(world + n_geo * 0.22 - shadow.sun.xyz * 0.14, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (edge <= 0.0 || p.z <= 0.0 || p.z >= 1.0) {
        return 1.0;
    }
    let ref_z = clamp(p.z - shadow.world_params.z, 0.0, 1.0);
    let step = shadow.world_params.y * 1.05;
    // Smooth 9-tap 3×3 Gaussian-tent PCF (hardware 2×2 bilinear comparison sampler
    // yields continuous C²-smooth 4×4 texel support with zero cross/checkerboard gaps).
    let lit = (
          textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), ref_z) * 4.0
        + ( textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>( step, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>(-step, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>(0.0,  step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>(0.0, -step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z) ) * 2.0
        + ( textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>( step,  step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>(-step,  step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>( step, -step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z)
          + textureSampleCompareLevel(world_shadow_map, shadow_sampler, clamp(uv + vec2<f32>(-step, -step), vec2<f32>(0.0), vec2<f32>(1.0)), ref_z) )
    ) * (1.0 / 16.0);
    let occl = 1.0 - lit;
    let fade = smoothstep(0.0, 0.12, edge);
    let local_soften = 1.0 - 0.60 * smoothstep(0.18, 0.85, dynamic_luma);
    return 1.0 - strength * occl * fade * sun_facing * sunlit_gate * local_soften;
}

fn shadow_light(world: vec3<f32>, n_geo: vec3<f32>, dynamic_luma: f32) -> f32 {
    if (shadow.params.x <= 0.0 || (material.params.w & 1u) != 0u) {
        return 1.0;
    }
    let sun_facing = smoothstep(0.05, 0.35, dot(n_geo, -shadow.sun.xyz));
    if (sun_facing <= 0.001) {
        return 1.0;
    }
    let p = shadow.view_proj * vec4<f32>(world, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    // outside the map there is no shadow
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (edge <= 0.0 || p.z >= 1.0) {
        return 1.0;
    }
    let dims = vec2<i32>(textureDimensions(shadow_map));
    let max_coord = dims - vec2<i32>(1);
    let depth_span = max(shadow.sun.w, 1.0);
    let sun_z = max(abs(shadow.sun.z), 0.30);
    // Smooth 9-tap 3×3 Gaussian-tent PCF at 1.0-texel spacing (hardware 2×2 bilinear
    // comparison sampler yields seamless C²-smooth edges with zero cross/checkerboard
    // gaps). Defer `textureLoad(shadow_map)` and `world_shadow_map` lookup lazily to
    // only shadowed taps (`sample_lit < 0.999`), skipping depth loads on ~96% of pixels.
    let offs = array<vec3<f32>, 9>(
        vec3<f32>( 0.0,  0.0, 0.2500),
        vec3<f32>( 1.0,  0.0, 0.1250),
        vec3<f32>(-1.0,  0.0, 0.1250),
        vec3<f32>( 0.0,  1.0, 0.1250),
        vec3<f32>( 0.0, -1.0, 0.1250),
        vec3<f32>( 1.0,  1.0, 0.0625),
        vec3<f32>(-1.0,  1.0, 0.0625),
        vec3<f32>( 1.0, -1.0, 0.0625),
        vec3<f32>(-1.0, -1.0, 0.0625),
    );
    var checked_world = false;
    var has_world_depth = false;
    var world_dist = 0.0;
    let ref_z = p.z - shadow.params.z;
    var occl = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let at = clamp(uv + offs[i].xy * shadow.params.y, vec2<f32>(0.0), vec2<f32>(1.0));
        let sample_lit = textureSampleCompareLevel(shadow_map, shadow_sampler, at, ref_z);
        if (sample_lit >= 0.999) {
            continue;
        }
        if (!checked_world) {
            checked_world = true;
            if (shadow.world_params.x > 0.001) {
                let wp = shadow.world_view_proj * vec4<f32>(world, 1.0);
                let wuv = vec2<f32>(wp.x * 0.5 + 0.5, 0.5 - wp.y * 0.5);
                let wedge = min(min(wuv.x, 1.0 - wuv.x), min(wuv.y, 1.0 - wuv.y));
                if (wedge > 0.02 && wp.z > 0.0 && wp.z < 1.0) {
                    let wdims = vec2<i32>(textureDimensions(world_shadow_map));
                    let wcoord = clamp(vec2<i32>(wuv * vec2<f32>(wdims)), vec2<i32>(0), wdims - vec2<i32>(1));
                    let w_caster_z = textureLoad(world_shadow_map, wcoord, 0);
                    if (w_caster_z < 0.999) {
                        has_world_depth = true;
                        world_dist = max((wp.z - w_caster_z) * max(shadow.world_params.w, 1.0), 0.0);
                    }
                }
            }
        }
        let coord = clamp(vec2<i32>(at * vec2<f32>(dims)), vec2<i32>(0), max_coord);
        let caster_z = textureLoad(shadow_map, coord, 0);
        let drop_dist = max((p.z - caster_z) * depth_span, 0.0);
        let drop_z = drop_dist * sun_z;
        var drop_fade = 1.0 - smoothstep(16.0, 26.0, drop_z);
        if (has_world_depth && world_dist > 1.5 && world_dist < drop_dist - 0.6) {
            let floor_block = smoothstep(1.5, 2.5, world_dist) * smoothstep(0.6, 1.4, drop_dist - world_dist);
            drop_fade *= (1.0 - floor_block);
        }
        occl += (1.0 - sample_lit) * drop_fade * offs[i].z;
    }
    if (occl <= 0.0005) {
        return 1.0;
    }
    let fade = clamp(edge / 0.05, 0.0, 1.0);
    // Soften sun shadow where strong local point lights already illuminate the
    // surface (and cast their own point-light shadows), avoiding harsh double shadows.
    let local_soften = 1.0 - 0.55 * smoothstep(0.18, 0.85, dynamic_luma);
    return 1.0 - shadow.params.x * occl * fade * sun_facing * local_soften;
}

// How much of a point light's light reaches a point (0..1): the shadow map
// of the face that looks at it, with soft edges (nine taps). The surface leans
// away from the light a little, by about the size of a texel, so it doesn't
// shadow itself.
fn point_shadow(slot: u32, light: PointLight, world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let to = world - light.position_near.xyz;
    let a = abs(to);
    var face = 5u;
    if (a.x >= a.y && a.x >= a.z) {
        face = select(1u, 0u, to.x > 0.0);
    } else if (a.y >= a.z) {
        face = select(3u, 2u, to.y > 0.0);
    } else {
        face = select(5u, 4u, to.z > 0.0);
    }
    let depth = max(a.x, max(a.y, a.z));
    let texel = 2.0 * depth / 512.0;
    let p = point_shadows.faces[slot * 6u + face] * vec4<f32>(world + normal * (texel * 2.0), 1.0);
    if (p.w <= 0.0) {
        return 1.0;
    }
    let ndc = p.xyz / p.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    // depth is not linear: a bias in units, turned into one in depth
    let near = 0.15;
    let far = light.color_far.w;
    let slope = far * near / ((far - near) * depth * depth);
    let reference = ndc.z - slope * (0.04 + texel);
    let layer = i32(slot * 6u + face);
    let step = 1.0 / 512.0;
    var lit = textureSampleCompareLevel(point_shadow_maps, point_shadow_sampler, uv, layer, reference)
        + textureSampleCompareLevel(point_shadow_maps, point_shadow_sampler, uv + vec2<f32>( step, 0.0), layer, reference)
        + textureSampleCompareLevel(point_shadow_maps, point_shadow_sampler, uv + vec2<f32>(-step, 0.0), layer, reference)
        + textureSampleCompareLevel(point_shadow_maps, point_shadow_sampler, uv + vec2<f32>(0.0,  step), layer, reference)
        + textureSampleCompareLevel(point_shadow_maps, point_shadow_sampler, uv + vec2<f32>(0.0, -step), layer, reference);
    return lit * 0.20;
}

struct DynamicLight {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

// The diffuse and specular light the level's point lights add at a point on a
// surface facing `n`.
fn dynamic_light(world: vec3<f32>, n: vec3<f32>, view: vec3<f32>, gloss: f32) -> DynamicLight {
    let c = floor((world - light_grid.origin_cell.xyz) / light_grid.origin_cell.w);
    if (any(c < vec3<f32>(0.0)) || any(c >= vec3<f32>(light_grid.dims.xyz))) {
        return DynamicLight(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let ci = vec3<u32>(c);
    let cell = light_cells[(ci.z * light_grid.dims.y + ci.y) * light_grid.dims.x + ci.x];
    var diff_sum = vec3<f32>(0.0);
    var spec_sum = vec3<f32>(0.0);
    for (var k = 0u; k < cell.y; k++) {
        let index = light_indices[cell.x + k];
        let l = point_lights[index];
        if (l.lo_intensity.w <= 0.0) {
            continue;
        }
        let to = l.position_near.xyz - world;
        let d2 = dot(to, to);
        let far = l.color_far.w;
        if (d2 >= far * far) {
            continue;
        }
        // a light shines inside its sector's box, fading out over the last units
        let e = min(world - l.lo_intensity.xyz, l.hi.xyz - world);
        let inside = clamp(min(e.x, min(e.y, e.z)) * 0.5, 0.0, 1.0);
        if (inside <= 0.001) {
            continue;
        }
        let d = sqrt(d2);
        let near = l.position_near.w;
        // full strength near the light, nothing at its reach; a gentle wrap
        // avoids hard polygonal faceting on curved low-poly terrain
        let reach = 1.0 - smoothstep(near * 0.5, far, d);
        let ldir = to / max(d, 1e-4);
        let ndl = dot(n, ldir);
        let facing = clamp((ndl + 0.5) * (1.0 / 1.5), 0.0, 1.0);
        let strength = l.lo_intensity.w * reach * facing * inside;
        if (strength <= 0.002) {
            continue;
        }
        var visible = 1.0;
        for (var s = 0u; s < 6u; s++) {
            let slot = point_shadows.slots[s];
            if (slot.y > 0.5 && u32(slot.x) == index) {
                visible = point_shadow(s, l, world, n);
                break;
            }
        }
        let contrib = l.color_far.rgb * (strength * visible);
        diff_sum += contrib;
        if (gloss > 0.01 && ndl > 0.0) {
            let half_v = normalize(ldir + view);
            let ndh = max(dot(n, half_v), 0.0);
            let p2 = ndh * ndh;
            let p4 = p2 * p2;
            let p8 = p4 * p4;
            let spec = (p8 * p8 * p4) * gloss * reach * inside * visible * l.lo_intensity.w;
            spec_sum += max(l.color_far.rgb, vec3<f32>(0.0)) * spec;
        }
    }
    // strong lights (some are four times brighter than white) bend over
    // instead of burning out to white
    let s = diff_sum * light_grid.look.x;
    let diff = s / (1.0 + 0.75 * max(s, vec3<f32>(0.0)));
    let sp = spec_sum * light_grid.look.x * 0.32;
    let spec = sp / (1.0 + 0.5 * sp);
    return DynamicLight(diff, spec);
}

// Real-time transient point lights (missile explosions, shockwaves, boss shield flares).
// Evaluated independently of the static sector grid so open boss arenas like `lept_15`
// receive crisp per-pixel fiery flash illumination & glossy floor reflections.
fn transient_dynamic_light(world: vec3<f32>, n: vec3<f32>, view: vec3<f32>, gloss: f32) -> DynamicLight {
    // Active transient lights are packed starting at slot 0; early-out skips loop on 99%+ of frames.
    if (point_shadows.dyn_pos_radius[0].w <= 0.01) {
        return DynamicLight(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    var diff_sum = vec3<f32>(0.0);
    var spec_sum = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let pr = point_shadows.dyn_pos_radius[i];
        let ci = point_shadows.dyn_color_intensity[i];
        if (pr.w <= 0.01 || ci.w <= 0.001) {
            continue;
        }
        let to = pr.xyz - world;
        let d2 = dot(to, to);
        if (d2 >= pr.w * pr.w) {
            continue;
        }
        let d = sqrt(d2);
        let u = 1.0 - clamp(d / pr.w, 0.0, 1.0);
        let atten = u * u * (3.0 - 2.0 * u) * (1.0 / (1.0 + d2 * 0.0045));
        let ldir = to / max(d, 1e-4);
        let ndl = dot(n, ldir);
        let facing = clamp((ndl + 0.42) / 1.42, 0.0, 1.0);
        let strength = ci.w * atten * facing;
        diff_sum += ci.rgb * strength;
        if (gloss > 0.01 && ndl > 0.0) {
            let half_v = normalize(ldir + view);
            let ndh = max(dot(n, half_v), 0.0);
            let p2 = ndh * ndh;
            let p4 = p2 * p2;
            let p8 = p4 * p4;
            let spec = (p8 * p8 * p2) * gloss * atten * ci.w * 0.85;
            spec_sum += ci.rgb * spec;
        }
    }
    let diff = diff_sum / (1.0 + 0.35 * max(diff_sum, vec3<f32>(0.0)));
    let spec = spec_sum / (1.0 + 0.30 * max(spec_sum, vec3<f32>(0.0)));
    return DynamicLight(diff, spec);
}

// Procedural screen-space bump perturbation from texture luminance derivatives
// (Mikkelsen surface-gradient bump mapping, zero extra texture fetches).
struct MicroDetail {
    albedo_mul: f32,
    normal: vec3<f32>,
};

// Analytical value noise + 2D derivatives (1 evaluation instead of 3 finite differences).
fn noise2_grad(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = hash2(i);
    let b = hash2(i + vec2<i32>(1, 0));
    let c = hash2(i + vec2<i32>(0, 1));
    let d = hash2(i + vec2<i32>(1, 1));
    let k0 = a;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;
    let val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    let dxy = du * vec2<f32>(k1 + k3 * u.y, k2 + k3 * u.x);
    return vec3<f32>(val, dxy.x, dxy.y);
}

// Footprint-filtered micro-grain & micro-normal synthesis for nearby static
// surfaces (< 16u). Uses analytical 2D value-noise derivatives along the dominant
// world projection (4× faster than 3-axis finite-difference tri-planar) while
// smoothly fading out before Nyquist so distant surfaces never shimmer.
fn eval_micro_detail(world: vec3<f32>, n_in: vec3<f32>, n_geo: vec3<f32>, world_fp: f32, dist_eye: f32) -> MicroDetail {
    let fp_fade = 1.0 - smoothstep(0.014, 0.088, world_fp);
    let dist_fade = 1.0 - smoothstep(9.0, 16.5, dist_eye);
    let w = fp_fade * dist_fade;
    if (w <= 0.005) {
        return MicroDetail(1.0, n_in);
    }
    let an = abs(n_geo);
    var plane_uv = world.xy;
    if (an.x >= an.y && an.x >= an.z) {
        plane_uv = world.yz;
    } else if (an.y >= an.z) {
        plane_uv = world.xz;
    }

    let g1 = noise2_grad(plane_uv * 8.5);
    let n2 = noise2(plane_uv * 21.0 + vec2<f32>(7.3, -4.1));
    let grain = (g1.x * 0.62 + n2 * 0.38) - 0.5;

    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_in.z) > 0.92);
    let t_ax = normalize(cross(up_ref, n_in));
    let b_ax = cross(n_in, t_ax);
    let n_out = normalize(n_in + (t_ax * g1.y + b_ax * g1.z) * (0.20 * w));
    let albedo_mul = clamp(1.0 + grain * (0.16 * w), 0.90, 1.10);
    return MicroDetail(albedo_mul, n_out);
}

fn perturb_normal(n_geo: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, dhx: f32, dhy: f32, dist_eye: f32) -> vec3<f32> {
    let world_fp = max(length(dx), length(dy));
    let fp_aa = 1.0 - smoothstep(0.055, 0.26, world_fp);
    let fade = (1.0 - smoothstep(14.0, 52.0, dist_eye)) * fp_aa;
    if (fade <= 0.005) {
        return n_geo;
    }
    let r1 = cross(dy, n_geo);
    let r2 = cross(n_geo, dx);
    let det = dot(dx, r1);
    if (abs(det) < 1e-7) {
        return n_geo;
    }
    let grad = (r1 * dhx + r2 * dhy) / det;
    let glen = length(grad);
    let clamped = select(grad, grad * (1.15 / glen), glen > 1.15);
    return normalize(n_geo - clamped * (0.15 * fade));
}

// ---- procedural cave cobwebs (Knaar_30 / Knaar_69) ------------------------
// Completely replaces legacy broken multiply sheets (`kna_spider_mul_effect.gf`)
// with multi-layered backlit silk orb-webs, draped catenary festoons, and
// tattered translucent gossamer curtains with zero straight box edges.

fn fbm2(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0u; i < 4u; i++) {
        sum += amp * noise2(p * freq);
        freq = freq * 2.07 + 0.13;
        amp *= 0.5;
    }
    return sum;
}

fn orb_web_layer(p: vec2<f32>, center: vec2<f32>, radius: f32, spokes: f32, rings: f32, seed: f32) -> f32 {
    let d = p - center;
    let r = length(d);
    if (r > radius * 1.15) {
        return 0.0;
    }
    let ang = atan2(d.y, d.x);
    let wob = (noise2(d * 8.5 + vec2<f32>(seed, seed * 1.7)) - 0.5) * 0.055;
    let rw = max(r + wob * r, 0.001);

    // Radial anchor spokes from the hub outward
    let sp_raw = fract((ang / 6.2831853) * spokes + 0.5 + wob * 0.35) - 0.5;
    let spoke_dist = abs(sp_raw) * 6.2831853 * max(r, 0.035) / spokes;
    let spoke_w = 0.0022 + 0.0012 * (1.0 - clamp(r / radius, 0.0, 1.0));
    let spoke = (1.0 - smoothstep(spoke_w, spoke_w * 2.7, spoke_dist))
        * (1.0 - smoothstep(radius * 0.72, radius * 1.06, r));

    // Concentric silk capture spirals with authentic catenary sag between spokes
    let sag = (0.5 - abs(sp_raw)) * 0.36;
    let ring_coord = (rw / radius) * rings + sag;
    let ring_dist = abs(fract(ring_coord) - 0.5) * (radius / rings);
    let ring = (1.0 - smoothstep(0.0018, 0.0056, ring_dist))
        * smoothstep(0.025, 0.075, r)
        * (1.0 - smoothstep(radius * 0.78, radius, r));

    // Organic ancient tears so webs feel weathered rather than stamped circles
    let tear = smoothstep(0.24, 0.54, fbm2(p * 5.2 + vec2<f32>(seed * 3.1, 2.3)));
    return clamp(max(spoke * 0.95, ring * 0.88) * tear, 0.0, 1.0);
}

fn catenary_strand(u: f32, v: f32, span_freq: f32, phase: f32, top_y: f32, sag: f32, thickness: f32, wobble: f32) -> f32 {
    let x = fract(u * span_freq + phase);
    let arch = 4.0 * x * (1.0 - x);
    let curve_y = top_y + sag * arch + wobble;
    let d = abs(v - curve_y);
    let main_thread = 1.0 - smoothstep(thickness, thickness * 2.6, d);
    // Delicate secondary cobweb filament clinging slightly beneath the main cord
    let sub_d = abs(v - (curve_y + 0.024 + 0.014 * arch));
    let sub_thread = (1.0 - smoothstep(thickness * 0.7, thickness * 2.1, sub_d)) * 0.62;
    return max(main_thread, sub_thread);
}

fn shade_cobweb(in: VertexOut, n_geo: vec3<f32>, view: vec3<f32>, dl: DynamicLight, modern: bool) -> vec4<f32> {
    let t = camera.time.x;
    let u = clamp(in.uv0.x, 0.0, 1.0);
    let v = clamp(in.uv0.y, 0.0, 1.0);

    // Seamless per-location variation so every corridor web looks unique
    let wseed = vec2<f32>(in.world.x * 0.065 + in.world.y * 0.045, in.world.z * 0.05);
    let draft = (noise2(vec2<f32>(u * 3.8 + wseed.x, t * 0.42 + wseed.y)) - 0.5) * 0.032 * v * material.water.y;
    let uw = clamp(u + draft, 0.0, 1.0);

    // Ragged scalloped hanging silhouette: deeper near walls/corners, arched higher
    // over the corridor center, and ALWAYS zero before v = 0.95 (no rectangular box!).
    let edge_hang = 0.24 * pow(abs(uw * 2.0 - 1.0), 1.55);
    let scallop_a = 0.13 * abs(sin(uw * 6.2831853 + 0.4));
    let scallop_b = 0.08 * abs(sin(uw * 9.424778 + 1.3));
    let tatter = 0.20 * fbm2(vec2<f32>(uw * 6.5 + wseed.x * 1.4, wseed.y * 1.4 + 2.1));
    let max_v = clamp(0.42 + edge_hang + scallop_a + scallop_b + tatter, 0.24, 0.88);
    let bottom_guard = 1.0 - smoothstep(0.84, 0.96, v);
    let curtain_mask = (1.0 - smoothstep(max_v - 0.20, max_v, v)) * bottom_guard;

    // 1. Radial spider orb-web clusters anchored near the cave ceiling & upper corners
    let p = vec2<f32>(uw * 1.55, v);
    let orb_l = orb_web_layer(p, vec2<f32>(0.22, 0.17), 0.54, 13.0, 10.0, 1.7 + wseed.x);
    let orb_r = orb_web_layer(p, vec2<f32>(1.33, 0.19), 0.52, 12.0, 9.5, 4.3 + wseed.y);
    let orb_m = orb_web_layer(p, vec2<f32>(0.78, 0.11), 0.42, 11.0, 8.0, 7.9 + wseed.x);
    let orbs = max(max(orb_l, orb_r), orb_m);

    // 2. Sweeping catenary silk festoons & dangling vertical tendrils
    let wob1 = (noise2(vec2<f32>(uw * 11.0 + wseed.x, v * 7.0 + 3.1)) - 0.5) * 0.028;
    let wob2 = (noise2(vec2<f32>(uw * 17.0 - wseed.y, v * 10.0 + 9.4)) - 0.5) * 0.020;
    var festoons = 0.0;
    festoons = max(festoons, catenary_strand(uw, v, 1.0, 0.0, 0.05, 0.34, 0.0038, wob1));
    festoons = max(festoons, catenary_strand(uw, v, 2.0, 0.12, 0.04, 0.40, 0.0034, wob2));
    festoons = max(festoons, catenary_strand(uw, v, 3.0, 0.55, 0.08, 0.30, 0.0028, wob1 * 0.8));
    festoons = max(festoons, catenary_strand(uw, v, 1.5, 0.72, 0.12, 0.44, 0.0032, wob2));
    // Trailing fine vertical cobweb wisps dripping below the draped arch
    let wisp_col = noise2(vec2<f32>(uw * 44.0 + wseed.x * 2.0, 1.9));
    let wisp_line = smoothstep(0.76, 0.94, wisp_col)
        * smoothstep(max_v - 0.28, max_v - 0.04, v)
        * (1.0 - smoothstep(max_v - 0.02, min(max_v + 0.13, 0.94), v))
        * (0.55 + 0.45 * noise2(vec2<f32>(uw * 14.0, v * 18.0)));
    festoons = max(festoons, wisp_line * 0.78);

    // 3. Torn dusty gossamer silk membrane concentrated near ceiling anchor & corners
    let veil_n = fbm2(vec2<f32>(uw * 5.2 + wseed.x, v * 6.0 + wseed.y));
    let holes = fbm2(vec2<f32>(uw * 12.5 - wseed.y, v * 11.0 + 4.7));
    let top_drape = 1.0 - smoothstep(0.08, 0.62, v);
    let corner_drape = pow(abs(uw * 2.0 - 1.0), 1.9) * (1.0 - smoothstep(0.25, 0.80, v));
    let tattered = smoothstep(0.34, 0.68, veil_n) * smoothstep(0.32, 0.62, holes);
    let gossamer = tattered * clamp(top_drape * 0.85 + corner_drape * 0.70 + 0.18, 0.0, 1.0) * curtain_mask;

    // Fine dusty micro-filaments inside the veil
    let micro_s = smoothstep(0.66, 0.92, noise2(vec2<f32>(uw * 26.0 + wob1 * 12.0, v * 22.0 + wseed.x)));
    let threads = clamp(max(orbs, festoons) * (0.35 + 0.65 * curtain_mask) + micro_s * gossamer * 0.55, 0.0, 1.0) * bottom_guard;

    let alpha = clamp((threads * 0.82 + gossamer * 0.34) * material.water.x, 0.0, 0.86);
    if (alpha < 0.015) {
        return vec4<f32>(0.0);
    }

    // Backlit dusty-ivory silk shading: picks up cave ambient + nearby warm torch lights
    let rim = pow(1.0 - abs(dot(n_geo, view)), 2.0);
    let silk_base = mix(vec3<f32>(0.76, 0.74, 0.70), vec3<f32>(0.96, 0.94, 0.90), threads);
    let ambient = max(in.color.rgb, vec3<f32>(0.36, 0.34, 0.32));
    let torch_scatter = dl.diffuse * 0.95;
    let backlight = select(vec3<f32>(0.0), vec3<f32>(0.26, 0.25, 0.24) * rim + torch_scatter * (0.38 + 0.45 * rim), modern);
    var rgb = silk_base * (ambient * 0.86 + torch_scatter * 0.58) + backlight * (0.45 + 0.55 * threads);

    let dist_cb = distance(in.world, camera.eye.xyz);
    let fog = fog_amount(in.world, dist_cb);
    let fog_rgb = fog_tint(dist_cb);
    rgb = mix(rgb, fog_rgb, fog);
    return vec4<f32>(rgb * alpha, alpha);
}

// World-space metric-tangent Steep Parallax Occlusion Mapping (POM):
// mid-plane zero-mean centering, offset limiting + grazing-angle & crease-edge
// fade, fixed 12-step march + 4-step binary search refinement on a pre-smoothed
// height mip (zero step popping, zero stretched-UV sideways sliding), plus
// aligned central-difference world-space normal mapping and cavity self-shadowing.
struct PomResult {
    albedo: vec4<f32>,
    normal: vec3<f32>,
    self_shadow: f32,
};

struct SurfaceMetricBasis {
    valid: bool,
    // Dual tangent vectors `∇_world u` and `∇_world v` (units: 1 / world_unit).
    // Satisfies: `Δu = dot(w, grad_u)`, `Δv = dot(w, grad_v)` for any tangent vector `w`,
    // and `∇_world h = grad_u * (∂h/∂u) + grad_v * (∂h/∂v)` even on stretched or skewed UVs.
    grad_u: vec3<f32>,
    grad_v: vec3<f32>,
    pom_lod: f32,
    tex_sz: vec2<f32>,
};

fn pom_height_lod(uv: vec2<f32>, lod: f32) -> f32 {
    let rgb = textureSampleLevel(tex0, samp0, uv, lod).rgb;
    let luma = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    return clamp((luma - 0.14) * 1.24, 0.0, 1.0);
}

fn build_surface_metric_basis(
    n_geo: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
    duvx_raw: vec2<f32>,
    duvy_raw: vec2<f32>,
    duvx_grad: vec2<f32>,
    duvy_grad: vec2<f32>,
) -> SurfaceMetricBasis {
    let det_uv = duvx_raw.x * duvy_raw.y - duvx_raw.y * duvx_raw.x;
    if (abs(det_uv) < 1e-8) {
        return SurfaceMetricBasis(false, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, vec2<f32>(1.0));
    }
    let inv_det = 1.0 / det_uv;
    // World-space Jacobian columns `T = ∂P/∂u`, `B = ∂P/∂v` projected onto tangent plane.
    let t_raw = (dx * duvy_raw.y - dy * duvx_raw.y) * inv_det;
    let b_raw = (dy * duvx_raw.x - dx * duvy_raw.x) * inv_det;
    let t_ortho = t_raw - n_geo * dot(t_raw, n_geo);
    let b_ortho = b_raw - n_geo * dot(b_raw, n_geo);
    let g00 = dot(t_ortho, t_ortho);
    let g01 = dot(t_ortho, b_ortho);
    let g11 = dot(b_ortho, b_ortho);
    let gdet = g00 * g11 - g01 * g01;
    // Reject degenerate / nearly-collinear UV triangles so dual basis never blows up.
    if (g00 < 1e-5 || g11 < 1e-5 || gdet < max(g00 * g11 * 0.02, 1e-7)) {
        return SurfaceMetricBasis(false, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, vec2<f32>(1.0));
    }
    let inv_gdet = 1.0 / gdet;
    var grad_u = (t_ortho * g11 - b_ortho * g01) * inv_gdet;
    var grad_v = (b_ortho * g00 - t_ortho * g01) * inv_gdet;
    // Clamp max UV-per-world density (prevents spikes on tiny degenerate triangles).
    let gu_len = length(grad_u);
    let gv_len = length(grad_v);
    if (gu_len > 3.5) {
        grad_u *= 3.5 / gu_len;
    }
    if (gv_len > 3.5) {
        grad_v *= 3.5 / gv_len;
    }

    let tex_sz = max(vec2<f32>(textureDimensions(tex0)), vec2<f32>(1.0));
    let tx_dx = duvx_grad * tex_sz;
    let tx_dy = duvy_grad * tex_sz;
    let pom_lod = 0.5 * log2(max(max(dot(tx_dx, tx_dx), dot(tx_dy, tx_dy)), 1.0));
    return SurfaceMetricBasis(true, grad_u, grad_v, pom_lod, tex_sz);
}

// 4-tap central-difference world-space normal map + view-invariant directional cavity shadow.
fn eval_metric_normal_and_shadow(
    uv_base: vec2<f32>,
    n_geo: vec3<f32>,
    key_dir: vec3<f32>,
    basis: SurfaceMetricBasis,
    world_depth: f32,
    normal_fade: f32,
    shadow_fade: f32,
    normal_gain: f32,
) -> vec4<f32> {
    let n_lod = basis.pom_lod + 0.35;
    let texel_uv = clamp(exp2(n_lod) / basis.tex_sz, vec2<f32>(0.0008), vec2<f32>(0.025));
    let hu_p = pom_height_lod(uv_base + vec2<f32>(texel_uv.x, 0.0), n_lod);
    let hu_m = pom_height_lod(uv_base - vec2<f32>(texel_uv.x, 0.0), n_lod);
    let hv_p = pom_height_lod(uv_base + vec2<f32>(0.0, texel_uv.y), n_lod);
    let hv_m = pom_height_lod(uv_base - vec2<f32>(0.0, texel_uv.y), n_lod);
    let dh_du = (hu_p - hu_m) / (2.0 * texel_uv.x);
    let dh_dv = (hv_p - hv_m) / (2.0 * texel_uv.y);

    // Physical slope = world-space height gradient × relief amplitude (scale-invariant across UV densities).
    let bump_h = clamp(world_depth * normal_gain, 0.022, 0.085);
    let slope = (basis.grad_u * dh_du + basis.grad_v * dh_dv) * bump_h;
    let slen = length(slope);
    let clamped_slope = select(slope, slope * (0.90 / slen), slen > 0.90);
    let n_out = normalize(n_geo - clamped_slope * normal_fade);

    // 1-tap directional cavity self-shadowing along `key_dir` projected into UV space.
    var self_shadow = 1.0;
    if (shadow_fade > 0.01) {
        let s_lod = basis.pom_lod + 0.65;
        let h_center = pom_height_lod(uv_base, s_lod);
        var l_shift = vec2<f32>(dot(key_dir, basis.grad_u), dot(key_dir, basis.grad_v)) * (world_depth * 0.52);
        let l_len = length(l_shift);
        if (l_len > 0.036) {
            l_shift *= 0.036 / l_len;
        }
        let h_lit = pom_height_lod(uv_base + l_shift, s_lod);
        self_shadow = 1.0 - clamp((h_lit - h_center - 0.04) * 1.65, 0.0, 0.42) * shadow_fade;
    }
    return vec4<f32>(n_out, self_shadow);
}

// Stabilized world-space Steep Parallax Occlusion Mapping (POM).
// Rich 3D relief with zero view-angle swimming or step popping:
// - Exact 2×2 metric tangent Jacobian keeps UV shift collinear with the 3D view ray even on stretched UVs
// - Mid-plane centering (`uv0 + 0.5*shift -> uv0 - 0.5*shift`) pins average stone dead-still at `uv0`
// - Offset-limited depth + smooth grazing-angle (`0.12..0.38`) & crease-edge taper
// - Fixed 12-step march + 4-step binary search (192 effective layers) + secant finish on pre-filtered mip
fn eval_steep_pom(
    uv0: vec2<f32>,
    t0_raw: vec4<f32>,
    n_geo: vec3<f32>,
    view: vec3<f32>,
    key_dir: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
    duvx_raw: vec2<f32>,
    duvy_raw: vec2<f32>,
    duvx_grad: vec2<f32>,
    duvy_grad: vec2<f32>,
    depth: f32,
    dist_eye: f32,
    n_edge: f32,
) -> PomResult {
    let world_fp = max(length(dx), length(dy));
    let fp_aa = 1.0 - smoothstep(0.065, 0.28, world_fp);
    let normal_fade = (1.0 - smoothstep(22.0, 42.0, dist_eye)) * fp_aa;
    if (normal_fade <= 0.01) {
        return PomResult(t0_raw, n_geo, 1.0);
    }
    let basis = build_surface_metric_basis(n_geo, dx, dy, duvx_raw, duvy_raw, duvx_grad, duvy_grad);
    if (!basis.valid) {
        return PomResult(t0_raw, n_geo, 1.0);
    }
    let world_depth = clamp(depth * 11.5, 0.08, 0.42);
    let dist_fade = (1.0 - smoothstep(18.0, 32.0, dist_eye)) * fp_aa;
    let ndv = clamp(dot(view, n_geo), 0.0, 1.0);
    // Keep full punchy 3D depth across normal viewing angles while smoothly tapering before extreme grazing silhouettes.
    let angle_fade = smoothstep(0.12, 0.38, ndv);
    let crease_fade = 1.0 - smoothstep(0.10, 0.30, n_edge);
    let pom_fade = dist_fade * angle_fade * crease_fade;

    if (pom_fade <= 0.01) {
        let ns = eval_metric_normal_and_shadow(uv0, n_geo, key_dir, basis, world_depth * 0.65, normal_fade, dist_fade, 0.36);
        return PomResult(t0_raw, ns.xyz, ns.w);
    }

    // Exact world-to-UV projection with smooth offset limiting (no `1 / ndv` blowup at silhouettes).
    let vz = mix(max(ndv, 0.48), 1.0, 0.25);
    let eff_world_depth = world_depth * pom_fade;
    var total_shift = vec2<f32>(dot(view, basis.grad_u), dot(view, basis.grad_v)) * (eff_world_depth / vz);
    let max_uv_shift = min(depth * 1.95, 0.058) * pom_fade;
    let shift_len = length(total_shift);
    if (shift_len > max_uv_shift && shift_len > 1e-6) {
        total_shift *= max_uv_shift / shift_len;
    }

    // Slightly pre-filtered mip keeps mortar seams crisp while filtering 1-texel speckles.
    let search_lod = basis.pom_lod + 0.35;
    let steps = 12u;
    let layer_step = 1.0 / f32(steps);
    let delta_uv = total_shift * layer_step;

    // Mid-plane centered march: layer 1.0 (+0.5*shift) down to layer 0.0 (-0.5*shift)
    // so average height `0.5` remains pinned dead-still at `uv0` across all viewing angles.
    var cur_uv = uv0 + total_shift * 0.5;
    var cur_layer = 1.0;
    var cur_h = pom_height_lod(cur_uv, search_lod);
    var prev_uv = cur_uv;
    var prev_layer = cur_layer;
    var prev_h = cur_h;
    var hit_step = 0u;

    for (var i = 0u; i < 12u; i++) {
        if (cur_h >= cur_layer) {
            break;
        }
        prev_uv = cur_uv;
        prev_layer = cur_layer;
        prev_h = cur_h;
        cur_uv -= delta_uv;
        cur_layer -= layer_step;
        cur_h = pom_height_lod(cur_uv, search_lod);
        hit_step = i + 1u;
    }

    var uv_pom = cur_uv;
    if (hit_step > 0u) {
        // 4-step binary search bisection + final secant refinement (192 effective layers, zero stair-stepping).
        var lo_uv = prev_uv;
        var hi_uv = cur_uv;
        var lo_layer = prev_layer;
        var hi_layer = cur_layer;
        var lo_h = prev_h;
        var hi_h = cur_h;
        for (var b = 0u; b < 4u; b++) {
            let mid_uv = 0.5 * (lo_uv + hi_uv);
            let mid_layer = 0.5 * (lo_layer + hi_layer);
            let mid_h = pom_height_lod(mid_uv, search_lod);
            if (mid_h >= mid_layer) {
                hi_uv = mid_uv;
                hi_layer = mid_layer;
                hi_h = mid_h;
            } else {
                lo_uv = mid_uv;
                lo_layer = mid_layer;
                lo_h = mid_h;
            }
        }
        let after = max(hi_h - hi_layer, 0.0);
        let before = max(lo_layer - lo_h, 0.0);
        let w = after / max(after + before, 1e-5);
        uv_pom = mix(hi_uv, lo_uv, w);
    }

    let albedo = textureSampleGrad(tex0, samp0, uv_pom, duvx_grad, duvy_grad);
    let ns = eval_metric_normal_and_shadow(uv_pom, n_geo, key_dir, basis, world_depth * 0.65, normal_fade, dist_fade, 0.38);
    return PomResult(albedo, ns.xyz, ns.w);
}

// Dual-layer animated Voronoi/interference caustics projected onto submerged
// surfaces (`world.z < water_z`). Zero texture fetches; only evaluated underwater.
fn caustic_wave(p: vec2<f32>, t: f32) -> f32 {
    var uv = p;
    var acc = 0.0;
    let w1 = sin(uv.x * 1.45 + t * 1.35 + cos(uv.y * 1.25 - t * 1.05));
    let w2 = cos(uv.y * 1.65 - t * 1.15 + sin(uv.x * 1.35 + t * 0.92));
    uv += vec2<f32>(w1, w2) * 0.42;
    let c1 = abs(sin(uv.x * 2.1 + uv.y * 1.3 + t * 1.6) + cos(uv.y * 2.3 - uv.x * 1.5 - t * 1.3));
    let c2 = abs(sin(uv.x * 3.1 - uv.y * 2.4 - t * 1.9) + cos(uv.x * 1.8 + uv.y * 2.9 + t * 1.5));
    let ridge1 = pow(clamp(1.0 - c1 * 0.55, 0.0, 1.0), 4.0);
    let ridge2 = pow(clamp(1.0 - c2 * 0.55, 0.0, 1.0), 4.5);
    acc = ridge1 * 0.65 + ridge2 * 0.55;
    return clamp(acc, 0.0, 1.4);
}

// Finds the lowest active water volume strictly above `world.z` whose XY footprint
// contains `world.xy`, returning `vec2(water_z, smooth_edge_weight)`. When multiple
// tight sub-boxes cover the same water plane, takes the max edge weight so shared
// interior tile boundaries blend with zero seam.
fn water_above(world: vec3<f32>) -> vec2<f32> {
    var best_z = 1e9;
    var best_w = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let wz = camera.water_zs[i];
        if (wz < -1e8 || world.z >= wz) {
            continue;
        }
        let b = camera.water_boxes[i];
        let edge = min(min(world.x - b.x, b.z - world.x), min(world.y - b.y, b.w - world.y));
        if (edge > 0.0) {
            let w = smoothstep(0.0, 0.45, edge);
            if (wz < best_z - 0.05) {
                best_z = wz;
                best_w = w;
            } else if (abs(wz - best_z) <= 0.05) {
                best_w = max(best_w, w);
            }
        }
    }
    return vec2<f32>(best_z, best_w);
}

// Capillary shoreline wetness strictly along the XY banks of nearby active water pools.
fn shoreline_wetness(world: vec3<f32>, n_geo: vec3<f32>) -> f32 {
    var best = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let wz = camera.water_zs[i];
        if (wz < -1e8) {
            continue;
        }
        let above_w = world.z - wz;
        if (above_w <= -0.55 || above_w >= 1.15) {
            continue;
        }
        let b = camera.water_boxes[i];
        let edge = min(min(world.x - b.x, b.z - world.x), min(world.y - b.y, b.w - world.y));
        if (edge <= -1.35) {
            continue;
        }
        let xy_w = smoothstep(-1.35, -0.05, edge);
        let band_h = 0.68 + 0.28 * noise2(world.xy * 0.62);
        let w = (1.0 - smoothstep(0.04, band_h, above_w))
            * smoothstep(-0.55, -0.08, above_w)
            * smoothstep(-0.35, 0.15, n_geo.z + 0.35)
            * xy_w;
        best = max(best, w);
    }
    return best;
}

fn underwater_caustics(world: vec3<f32>, n_geo: vec3<f32>, dist_eye: f32) -> vec3<f32> {
    if (dist_eye >= 60.0) {
        return vec3<f32>(0.0);
    }
    let wa = water_above(world);
    if (wa.y <= 0.001) {
        return vec3<f32>(0.0);
    }
    let sub_depth = wa.x - world.z;
    if (sub_depth <= 0.0) {
        return vec3<f32>(0.0);
    }
    let up_facing = smoothstep(-0.25, 0.42, n_geo.z);
    if (up_facing <= 0.01) {
        return vec3<f32>(0.0);
    }
    let dist_fade = 1.0 - smoothstep(34.0, 60.0, dist_eye);
    let surface_fade = smoothstep(0.0, 0.28, sub_depth);
    // Shallow riverbeds stay brightest; deep underwater arenas (like moor_19) retain lively caustic light.
    let depth_fade = 0.28 + 0.72 * exp(-sub_depth * 0.048);
    let t = camera.time.x;
    // Slight directional refraction slant along key sunlight + RGB prism dispersion
    let p_base = (world.xy + vec2<f32>(0.22, 0.18) * min(sub_depth, 18.0)) * 0.56;
    let disp = clamp(0.05 + sub_depth * 0.012, 0.05, 0.17);
    let cr = caustic_wave(p_base + vec2<f32>(disp, 0.0), t);
    let cg = caustic_wave(p_base, t);
    let cb = caustic_wave(p_base - vec2<f32>(disp, disp * 0.6), t);
    let chroma = vec3<f32>(cr * 0.85, cg * 1.08, cb * 1.24);
    return chroma * (up_facing * surface_fade * depth_fade * dist_fade * wa.y * 0.68);
}

// View-dependent 3D pinpoint micro-facet crystal glitter for alpine snow & glacial ice.
// Uses a 3D cell lattice with radial pinpoint kernels so slopes never show stripes/blocks.
fn snow_sparkle(world: vec3<f32>, n_geo: vec3<f32>, view: vec3<f32>, key_dir: vec3<f32>, dist_eye: f32, amount: f32) -> vec3<f32> {
    if (amount <= 0.01 || dist_eye >= 28.0) {
        return vec3<f32>(0.0);
    }
    // Only sparkle on snow-covered upward-to-gently-sloped terrain (never steep cliffs),
    // damped by pixel footprint so distant snow slopes never shimmer/alias.
    let world_fp = max(length(dpdx(world)), length(dpdy(world)));
    let fp_aa = 1.0 - smoothstep(0.025, 0.11, world_fp);
    let fade = (1.0 - smoothstep(10.0, 26.0, dist_eye)) * smoothstep(0.42, 0.80, n_geo.z) * fp_aa;
    if (fade <= 0.01) {
        return vec3<f32>(0.0);
    }
    let half_v = normalize(key_dir + view);
    var glint = 0.0;
    for (var layer = 0; layer < 2; layer = layer + 1) {
        let scale = select(26.0, 44.0, layer == 1);
        let wp = world * scale + vec3<f32>(f32(layer) * 19.3, f32(layer) * 7.1, f32(layer) * 13.7);
        let cell = floor(wp);
        let f = fract(wp);
        let ci = vec2<i32>(i32(cell.x) + i32(cell.z) * 53, i32(cell.y) + i32(cell.z) * 97);
        let h1 = hash2(ci + vec2<i32>(11, 3));
        let h2 = hash2(ci + vec2<i32>(29, 17));
        let h3 = hash2(ci + vec2<i32>(53, 7));
        let h4 = hash2(ci + vec2<i32>(71, 43));
        let center = vec3<f32>(0.2 + 0.6 * h1, 0.2 + 0.6 * h2, 0.2 + 0.6 * h4);
        let dot_mask = smoothstep(0.26, 0.04, length(f - center));
        let mn = normalize(n_geo + vec3<f32>(h1 - 0.5, h2 - 0.5, 0.35) * 0.85);
        let align = pow(max(dot(mn, half_v), 0.0), 120.0);
        let sparse = smoothstep(0.70, 0.98, h3);
        glint += dot_mask * align * sparse * select(1.0, 0.75, layer == 1);
    }
    return vec3<f32>(1.10, 1.32, 1.75) * (glint * amount * fade * 1.85);
}

struct DeformDetail {
    normal: vec3<f32>,
    depression: f32,
    rim: f32,
};

// High-resolution finite-difference footprint & snowball-trench normal + recess AO
// from the sliding 512x512 deform heightfield so trails stay crisp across the full slope.
fn eval_deform_detail(world: vec3<f32>, n_in: vec3<f32>, deform_strength: f32, dist_eye: f32) -> DeformDetail {
    var res = DeformDetail(n_in, 0.0, 0.0);
    if (deform_strength <= 0.01 || deform_info.rect.w < 0.5 || dist_eye >= 72.0) {
        return res;
    }
    let span = max(deform_info.rect.z, 1.0);
    let duv = (world.xy - deform_info.rect.xy) / span;
    if (duv.x <= 0.02 || duv.x >= 0.98 || duv.y <= 0.02 || duv.y >= 0.98) {
        return res;
    }
    let edge = smoothstep(0.02, 0.08, min(min(duv.x, 1.0 - duv.x), min(duv.y, 1.0 - duv.y)));
    let dist_fade = 1.0 - smoothstep(50.0, 72.0, dist_eye);
    let w = edge * dist_fade * deform_strength;
    let c = textureSampleLevel(deform_tex, deform_samp, duv, 0.0);
    let e = 1.25 / f32(textureDimensions(deform_tex).x);
    let xp = textureSampleLevel(deform_tex, deform_samp, duv + vec2<f32>(e, 0.0), 0.0);
    let xm = textureSampleLevel(deform_tex, deform_samp, duv - vec2<f32>(e, 0.0), 0.0);
    let yp = textureSampleLevel(deform_tex, deform_samp, duv + vec2<f32>(0.0, e), 0.0);
    let ym = textureSampleLevel(deform_tex, deform_samp, duv - vec2<f32>(0.0, e), 0.0);
    let h_at = vec4<f32>(
        xp.r - xp.g * 0.35,
        xm.r - xm.g * 0.35,
        yp.r - yp.g * 0.35,
        ym.r - ym.g * 0.35,
    );
    // Positive depression slopes downward (-Z), so gradient points inward toward track rim
    let gx = (h_at.x - h_at.y) * (1.55 * w);
    let gy = (h_at.z - h_at.w) * (1.55 * w);
    res.normal = normalize(n_in + vec3<f32>(gx, gy, 0.0));
    res.depression = clamp(c.r * w, 0.0, 1.0);
    res.rim = clamp(c.g * w, 0.0, 1.0);
    return res;
}

fn rain_sky_z_at(xy: vec2<f32>) -> f32 {
    let u = (xy.x - rain_info.rect.x) * rain_info.rect.z;
    let v = (xy.y - rain_info.rect.y) * rain_info.rect.w;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        return -1.0e6;
    }
    let sz = i32(round(rain_info.params.z));
    let px = clamp(vec2<i32>(i32(u * rain_info.params.z), i32(v * rain_info.params.z)), vec2<i32>(0), vec2<i32>(sz - 1));
    return textureLoad(rain_map, px, 0).r;
}

// Smooth 5-tap sky exposure (`0` under cave ceilings/roofs/scaffolds or outside the
// playable `SkyHeightMap` footprint, `1` open to sky) so rain puddles and wetness dry
// naturally across cave mouths/roof eaves and never paint distant black backdrop skirts.
fn rain_sky_exposure(world: vec3<f32>) -> f32 {
    if (rain_info.params.x <= 0.005 && rain_info.params.y <= 0.005) {
        return 0.0;
    }
    let z0 = rain_sky_z_at(world.xy);
    if (z0 < -5.0e5) {
        return 0.0;
    }
    let e0 = 1.0 - smoothstep(0.38, 1.35, z0 - world.z);
    let e1 = 1.0 - smoothstep(0.38, 1.35, rain_sky_z_at(world.xy + vec2<f32>(0.65, 0.0)) - world.z);
    let e2 = 1.0 - smoothstep(0.38, 1.35, rain_sky_z_at(world.xy - vec2<f32>(0.65, 0.0)) - world.z);
    let e3 = 1.0 - smoothstep(0.38, 1.35, rain_sky_z_at(world.xy + vec2<f32>(0.0, 0.65)) - world.z);
    let e4 = 1.0 - smoothstep(0.38, 1.35, rain_sky_z_at(world.xy - vec2<f32>(0.0, 0.65)) - world.z);
    return e0 * 0.40 + (e1 + e2 + e3 + e4) * 0.15;
}

// Organic rotated multi-octave rain puddle basin field (`0..1`, matched in `ao.wgsl`).
fn rain_puddle_field(xy: vec2<f32>) -> f32 {
    let r1 = vec2<f32>(xy.x * 0.8746 - xy.y * 0.4848, xy.x * 0.4848 + xy.y * 0.8746);
    let r2 = vec2<f32>(xy.x * 0.2924 - xy.y * 0.9563, xy.x * 0.9563 + xy.y * 0.2924);
    let warp = vec2<f32>(noise2(r1 * 0.11 + vec2<f32>(2.3, 6.7)) - 0.5, noise2(r2 * 0.11 + vec2<f32>(9.1, 1.4)) - 0.5) * 2.2;
    let p = xy + warp;
    let q1 = vec2<f32>(p.x * 0.8746 - p.y * 0.4848, p.x * 0.4848 + p.y * 0.8746);
    let q2 = vec2<f32>(p.x * 0.2924 - p.y * 0.9563, p.x * 0.9563 + p.y * 0.2924);
    let macro_n = noise2(q1 * 0.135 + vec2<f32>(4.1, 11.7));
    let mid_n = noise2(q2 * 0.34 + vec2<f32>(17.3, 5.2));
    let fine_n = noise2(q1 * 0.82 + vec2<f32>(23.8, 19.4));
    return macro_n * 0.56 + mid_n * 0.31 + fine_n * 0.13;
}

// Concentric animated raindrop ripples perturbing flat puddle water normals.
fn rain_ripple_layer(xy: vec2<f32>, time: f32, scale: f32, seed_off: vec2<i32>) -> vec2<f32> {
    let p = xy * scale;
    let cell = vec2<i32>(floor(p));
    let f = fract(p);
    let h0 = hash2(cell + seed_off);
    let h1 = hash2(cell + seed_off + vec2<i32>(37, 91));
    let h2 = hash2(cell + seed_off + vec2<i32>(73, 19));
    let center = vec2<f32>(0.22 + 0.56 * h0, 0.22 + 0.56 * h1);
    let age = fract(time * (0.78 + 0.32 * h2) + h0 * 3.7 + h1 * 1.9);
    let rel = f - center;
    let d = length(rel);
    let r = age * 0.46;
    let dist_ring = d - r;
    let wave = sin(dist_ring * 36.0) * exp(-abs(dist_ring) * 15.0);
    let env = smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(0.35, 1.0, age)) * smoothstep(0.48, 0.12, d);
    let dir = rel / max(d, 1e-3);
    return dir * (wave * env);
}

fn rain_ripple_normal(xy: vec2<f32>, time: f32, dist_eye: f32) -> vec2<f32> {
    let fade = 1.0 - smoothstep(14.0, 28.0, dist_eye);
    if (fade <= 0.01) {
        return vec2<f32>(0.0);
    }
    let a = rain_ripple_layer(xy, time, 0.85, vec2<i32>(11, 29));
    let b = rain_ripple_layer(xy + vec2<f32>(0.41, 0.67), time * 1.13 + 1.7, 1.32, vec2<i32>(53, 87));
    return (a + b * 0.85) * (0.24 * fade);
}

// ---- Moor_60 spectral chamber shaders (blinking lights, ghost architecture, light shafts) ----

fn hash33(p: vec3<f32>) -> vec3<f32> {
    let q = vec3<f32>(
        dot(p, vec3<f32>(127.1, 311.7, 74.7)),
        dot(p, vec3<f32>(269.5, 183.3, 246.1)),
        dot(p, vec3<f32>(113.5, 271.9, 124.6)),
    );
    return fract(sin(q) * 43758.5453123);
}

fn spectral_star_layer(wp: vec3<f32>, cell_size: f32, t: f32, drift: f32, seed_off: vec3<f32>, star_rad: f32, density: f32) -> vec3<f32> {
    let p = (wp + vec3<f32>(0.0, 0.0, -t * drift)) / cell_size + seed_off;
    let cell = floor(p);
    let f = fract(p);
    let rnd = hash33(cell);
    // Keep star centers safely inside [0.22..0.78] so bokeh glows never clip at cell boundaries.
    let present = smoothstep(density, density + 0.06, fract(rnd.x * 19.37 + rnd.y * 7.13 + rnd.z * 3.91));
    if (present < 0.001) {
        return vec3<f32>(0.0);
    }
    let center = vec3<f32>(0.22) + rnd * 0.56;
    let delta = f - center;
    let d = length(delta);

    // Individual organic twinkling / blinking phase & speed per light
    let freq = 0.75 + rnd.y * 2.45;
    let phase = rnd.x * 6.2831853 + rnd.z * 11.7;
    let blink_wave = 0.5 + 0.5 * sin(t * freq + phase);
    let twinkle = mix(0.14, 1.0, pow(blink_wave, 2.35));

    // Crisp incandescent core + silky Gaussian bokeh halo
    let core = exp(-pow(d / max(star_rad * 0.22, 0.012), 2.0));
    let halo = exp(-pow(d / max(star_rad * 0.78, 0.035), 2.0)) * 0.46;
    let edge_fade = 1.0 - smoothstep(star_rad * 1.12, 0.215, d);

    // Delicate 4-point star flare on the brightest twinkling stars
    let cross_x = exp(-abs(delta.x) * 48.0) * exp(-length(delta.yz) * 14.0);
    let cross_z = exp(-abs(delta.z) * 48.0) * exp(-length(delta.xy) * 14.0);
    let spike = (cross_x + cross_z) * smoothstep(0.60, 0.94, rnd.z) * pow(blink_wave, 2.6) * 0.75;

    // Ethereal celestial color variety: icy starlight cyan, moonlight silver, soft spirit-violet, rare pale gold
    let hue_sel = fract(rnd.x * 5.7 + rnd.z * 2.3);
    var col = vec3<f32>(0.42, 0.86, 1.0); // ethereal cyan-blue
    if (hue_sel > 0.78) {
        col = vec3<f32>(1.0, 0.90, 0.68); // rare warm moonlight gold
    } else if (hue_sel > 0.48) {
        col = vec3<f32>(0.74, 0.54, 1.0); // astral spirit-violet
    } else if (hue_sel > 0.26) {
        col = vec3<f32>(0.88, 0.96, 1.0); // starlight silver-white
    }

    let bright = (core * 1.85 + halo + spike) * edge_fade * twinkle * present;
    let hot_core = vec3<f32>(1.0, 0.99, 1.0) * (core * twinkle * present * 0.85);
    return col * bright + hot_core;
}

// Mode 5 (`lande/lan_effetour02.gf`, additive): multi-layer 3D world-space twinkling celestial lights
// replacing pixelated 128x128 tiled blinking dot textures in `moor_60`'s ghost chamber.
fn shade_ghost_lights(in: VertexOut, n_geo: vec3<f32>, view: vec3<f32>, dist_eye: f32) -> vec4<f32> {
    let t = camera.time.x;
    let shell_id = material.water2.y;
    let seed_base = select(vec3<f32>(1.3, 4.7, 2.1), vec3<f32>(19.7, 8.3, 13.5), shell_id > 0.5);
    let drift_mul = select(1.0, 1.45, shell_id > 0.5);

    // Gentle parallax sway so the two chamber shells drift gracefully past one another
    let sway = vec3<f32>(sin(t * 0.28 + in.world.z * 0.04) * 0.35, cos(t * 0.23 + in.world.z * 0.03) * 0.35, 0.0);
    let wp = in.world + sway * select(1.0, -1.25, shell_id > 0.5);

    // 3 scales of crisp twinkling stars & luminous spirit motes (zero UV tiling seams!)
    let s_fine = spectral_star_layer(wp, 2.25, t, 0.42 * drift_mul, seed_base, 0.140, 0.42);
    let s_med = spectral_star_layer(wp, 4.35, t, 0.78 * drift_mul, seed_base + vec3<f32>(7.1, 3.3, 5.9), 0.172, 0.50);
    let s_hero = spectral_star_layer(wp, 8.00, t, 0.26 * drift_mul, seed_base + vec3<f32>(14.2, 11.8, 2.4), 0.192, 0.62);

    // Subtle deep twilight shimmer only at grazing vault curves (keeps star contrast razor-sharp)
    let veil_a = sin(wp.x * 0.07 + wp.z * 0.06 - t * 0.32) * cos(wp.y * 0.08 - wp.z * 0.04 + t * 0.25);
    let ndv = clamp(abs(dot(n_geo, view)), 0.0, 1.0);
    let aurora = vec3<f32>(0.10, 0.22, 0.46) * (smoothstep(0.0, 0.9, veil_a) * 0.022 * pow(1.0 - ndv, 1.8));

    // Respect authored chamber vertex light gradient while preserving vivid jewel-like star contrast
    let chamber_mask = clamp(in.color.rgb, vec3<f32>(0.24), vec3<f32>(1.15));
    let dist_soft = smoothstep(0.6, 3.2, dist_eye);
    let stars = (s_fine * 0.88 + s_med * 1.12 + s_hero * 1.40) * (0.72 + 0.28 * dist_soft);
    let rgb = (stars + aurora) * chamber_mask * select(0.95, 0.78, shell_id > 0.5);
    return vec4<f32>(rgb, 1.0);
}

// Mode 6 (`lande/lan_tourchrome.gf`, additive): luminous ectoplasmic spectral-crystal shader
// replacing flat translucent ghost stairs, pillars & ghost walls in `moor_60`.
fn shade_ghost_arch(
    in: VertexOut,
    luma: f32,
    n_geo: vec3<f32>,
    n_edge: f32,
    view: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
    dhx: f32,
    dhy: f32,
    duvx: vec2<f32>,
    duvy: vec2<f32>,
    dist_eye: f32,
) -> vec4<f32> {
    let t = camera.time.x;

    // Derive crisp etched architectural stone & gothic border relief from tex0 gradients
    let eps = max(max(length(duvx), length(duvy)) * 1.25, 0.0025);
    let hu = dot(textureSampleGrad(tex0, samp0, in.uv0 + vec2<f32>(eps, 0.0), duvx, duvy).rgb, vec3<f32>(0.299, 0.587, 0.114)) - luma;
    let hv = dot(textureSampleGrad(tex0, samp0, in.uv0 + vec2<f32>(0.0, eps), duvx, duvy).rgb, vec3<f32>(0.299, 0.587, 0.114)) - luma;
    let etch_edge = clamp(length(vec2<f32>(hu, hv)) * 5.8, 0.0, 1.0);

    // Subtle procedural spectral surface normal so ghost crystal facets catch specular glints
    let n_etched = perturb_normal(n_geo, dx, dy, dhx, dhy, dist_eye);
    let ndv = clamp(abs(dot(n_etched, view)), 0.0, 1.0);
    let fresnel = pow(1.0 - ndv, 2.25);

    // Sharp geometric edge highlight picks out every floating stair tread edge, step riser & pillar cornice
    let geom_edge = smoothstep(0.030, 0.22, n_edge);
    let is_tread = smoothstep(0.55, 0.85, abs(n_geo.z));

    // Smooth, silky volumetric ectoplasmic mist waves drifting gently upward (no thin iso-contour lines)
    let wp = in.world;
    let w1 = 0.5 + 0.5 * sin(wp.z * 0.24 - t * 0.85 + sin(wp.x * 0.14 + wp.y * 0.12 + t * 0.30) * 1.6);
    let w2 = 0.5 + 0.5 * cos((wp.x - wp.y) * 0.18 + wp.z * 0.36 - t * 1.15);
    let wisp = smoothstep(0.10, 0.92, w1 * 0.58 + w2 * 0.42);

    // Spectral palette: crystalline ice-cyan treads & rims, deep ethereal sapphire-violet walls
    let ice_cyan = vec3<f32>(0.34, 0.86, 1.00);
    let spirit_violet = vec3<f32>(0.54, 0.42, 0.98);
    let frost_white = vec3<f32>(0.90, 0.97, 1.00);

    let tint_mix = clamp(0.32 + 0.52 * wisp - 0.30 * is_tread, 0.0, 1.0);
    let body_hue = mix(ice_cyan, spirit_violet, tint_mix);

    // Keep distant chamber walls delicately gossamer-translucent so the night sky & twinkling
    // stars shine cleanly through, while foreground ghost stairs & carved stone blocks gleam crisply!
    let far_wall = smoothstep(22.0, 68.0, dist_eye) * (1.0 - is_tread);
    let stone_pattern = mix(0.24, 0.92, smoothstep(0.08, 0.54, luma));
    let interior_gain = mix(0.085, 0.032, far_wall);
    let interior_glow = body_hue * (interior_gain + 0.082 * stone_pattern * mix(1.0, 0.45, far_wall) + 0.075 * is_tread) * (0.65 + 0.45 * wisp);
    let rim_glow = mix(ice_cyan, frost_white, 0.45) * (fresnel * mix(0.48, 0.22, far_wall) * (0.78 + 0.26 * wisp));
    let etch_glow = mix(ice_cyan, frost_white, 0.28) * (etch_edge * (0.24 + 0.18 * (1.0 - ndv)) * mix(1.0, 0.65, far_wall));
    let step_edge_glow = frost_white * (geom_edge * (0.34 + 0.32 * is_tread));

    // Crisp crystalline specular shimmer across faceted spectral stonework & stair treads
    let key_dir = normalize(vec3<f32>(0.28, 0.20, 0.94));
    let h_key = normalize(key_dir + view);
    let spec = frost_white * pow(max(abs(dot(n_etched, h_key)), 0.0), 68.0) * (0.32 + 0.24 * is_tread) * mix(1.0, 0.45, far_wall);

    let v_lit = clamp(in.color.rgb, vec3<f32>(0.30), vec3<f32>(0.94));
    let rgb = (interior_glow + rim_glow + etch_glow + step_edge_glow + spec) * v_lit;
    return vec4<f32>(rgb, 1.0);
}

// Mode 7 (`templeptz/game_shootingstar1.gf`, additive): razor-smooth volumetric shimmering light
// shafts replacing pixelated 128x128 streaked beams in `moor_60`'s ghost chamber & portals.
fn shade_light_shaft(in: VertexOut, tex_luma: f32, n_geo: vec3<f32>, view: vec3<f32>, dist_eye: f32) -> vec4<f32> {
    let t = camera.time.x;

    // `game_shootingstar1.gf` packs violet shaft in u in [0, 0.5) and warm amber-gold shaft in [0.5, 1.0)
    let u_wrap = fract(in.uv0.x);
    let is_gold = u_wrap >= 0.5;
    let u_local = fract(u_wrap * 2.0);
    let r = abs(u_local - 0.5) * 2.0; // 0 at beam axis, 1 at quad edge
    let v_clamped = clamp(in.uv0.y, 0.0, 1.0);

    // Smooth dual-Gaussian volumetric column + soft starburst crown near the top
    let core = exp(-r * r * 54.0);
    let aura = exp(-r * r * 6.8) * 0.44;
    let edge_cut = 1.0 - smoothstep(0.72, 0.99, r);
    let v_fade = smoothstep(0.0, 0.06, v_clamped) * (1.0 - smoothstep(0.86, 1.0, v_clamped));

    // Gentle upward-flowing volumetric light shimmer + sparkling dust motes inside the shaft
    let flow = 0.84 + 0.16 * sin(in.world.z * 0.35 - t * 2.4 + r * 3.5);
    let mote_p = vec3<f32>(in.world.x * 1.4, in.world.y * 1.4, in.world.z * 0.9 - t * 3.8);
    let mc = floor(mote_p);
    let mf = fract(mote_p);
    let mr = hash33(mc);
    let md = length(mf - (vec3<f32>(0.25) + mr * 0.5));
    let mote = (1.0 - smoothstep(0.04, 0.16, md)) * step(0.62, mr.x) * exp(-r * r * 14.0) * 0.75;

    let core_col = select(vec3<f32>(0.90, 0.92, 1.0), vec3<f32>(1.0, 0.97, 0.88), is_gold);
    let aura_col = select(vec3<f32>(0.42, 0.24, 1.0), vec3<f32>(1.0, 0.46, 0.12), is_gold);

    // Preserve top flare accent when UV maps near the starburst cap while keeping the beam smooth
    let cap_flare = smoothstep(0.18, 0.02, v_clamped) * tex_luma * 0.85;
    // Softly fade ultra-grazing crossed cards so intersecting beam quads have no hard seam
    let ndv = clamp(abs(dot(n_geo, view)), 0.0, 1.0);
    let card_soft = smoothstep(0.06, 0.32, ndv) * smoothstep(0.5, 2.5, dist_eye);

    let shaft_rgb = (core_col * (core * 1.05 + mote) + aura_col * (aura * flow + cap_flare)) * edge_cut * v_fade * card_soft;
    let rgb = shaft_rgb * clamp(in.color.rgb, vec3<f32>(0.35), vec3<f32>(1.15));
    return vec4<f32>(rgb, 1.0);
}

// Thin-film iridescent soap-bubble shader for planar water reflections (`params.z == 3`,
// `water2.x == 2`). Renders transparent glassy centers and rainbow iridescent rims with
// premultiplied alpha instead of falling back to opaque purple chrome.
fn bubble_irid_refl(opd_nm: f32) -> vec3<f32> {
    let phase = 6.2831853 * opd_nm / vec3<f32>(650.0, 532.0, 460.0);
    let raw = 0.5 + 0.5 * cos(phase);
    let luma = dot(raw, vec3<f32>(0.299, 0.587, 0.114));
    return clamp(mix(vec3<f32>(luma), raw, 1.48), vec3<f32>(0.04), vec3<f32>(1.15));
}

fn shade_bubble_reflection(in: VertexOut, n_geo: vec3<f32>, view: vec3<f32>, dist_eye: f32) -> vec4<f32> {
    let t = camera.time.x;
    let ndv = clamp(dot(n_geo, view), 0.0, 1.0);
    let is_arcane = material.water2.y > 0.5;
    let irid_strength = clamp(material.water.y, 0.0, 2.0);
    let spec_strength = material.water.w;

    let swirl_speed = select(1.0, 1.65, is_arcane);
    let swirl_a = sin(n_geo.x * 4.2 + n_geo.z * 3.1 + t * 1.15 * swirl_speed) * cos(n_geo.y * 3.7 - t * 0.85 * swirl_speed);
    let swirl_b = sin((n_geo.x - n_geo.y) * 6.5 - n_geo.z * 4.8 + t * 1.65 * swirl_speed) * 0.55;
    let film_nm = 420.0 + swirl_a * 165.0 + swirl_b * 95.0;
    let n_film = 1.38;
    let cos_t = sqrt(max(1.0 - (1.0 - ndv * ndv) / (n_film * n_film), 0.04));
    let opd = 2.0 * n_film * film_nm * cos_t;
    let oil_film = mix(bubble_irid_refl(opd), bubble_irid_refl(opd * 1.37 + 140.0), 0.35);

    let rim = pow(1.0 - ndv, 2.4);
    let sky_base = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.26, 0.30, 0.42));
    let key_dir = normalize(vec3<f32>(0.32, 0.24, 0.92));
    let h_key = normalize(key_dir + view);
    let spec = pow(max(dot(n_geo, h_key), 0.0), 180.0) * 2.2 * spec_strength;
    let spec_col = mix(vec3<f32>(1.0), oil_film, 0.22) * spec;

    let film_col = mix(sky_base * 0.9 + vec3<f32>(0.12), oil_film * 1.35, clamp(irid_strength * 0.80, 0.0, 1.0));
    let alpha = clamp(0.05 + rim * 0.64 + clamp(spec * 0.35, 0.0, 0.28), 0.0, 0.88);
    let fog = fog_amount(in.world, dist_eye);
    let fog_rgb = fog_tint(dist_eye);
    let premul = mix(film_col * alpha + spec_col * (1.0 - fog), fog_rgb * alpha, fog * 0.65);
    return vec4<f32>(premul, alpha);
}

fn shade_glass_reflection(in: VertexOut, n_geo: vec3<f32>, view: vec3<f32>, dist_eye: f32) -> vec4<f32> {
    let ndv = clamp(dot(n_geo, view), 0.0, 1.0);
    let rim = pow(1.0 - ndv, 3.0);
    let sky_base = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.32, 0.42, 0.56));
    let key_dir = normalize(vec3<f32>(0.32, 0.24, 0.92));
    let h_key = normalize(key_dir + view);
    let spec = pow(max(dot(n_geo, h_key), 0.0), 120.0) * 1.3;
    let alpha = clamp(0.10 + rim * 0.48 + clamp(spec * 0.25, 0.0, 0.22), 0.0, 0.72);
    let col = mix(vec3<f32>(0.78, 0.90, 1.0), sky_base * 1.15, 0.45);
    let fog = fog_amount(in.world, dist_eye);
    let fog_rgb = fog_tint(dist_eye);
    return vec4<f32>(mix(col * alpha + vec3<f32>(spec), fog_rgb * alpha, fog * 0.65), alpha);
}

// 3D Voronoi crystal cell evaluation for `Tower_40` Phase 3 disappearing platforms:
// returns `(min_dist, edge_dist, cell_hash, cell_tilt_angle)` in world space.
fn voronoi3_crystal(p: vec3<f32>) -> vec4<f32> {
    let base = floor(p);
    let frac = p - base;
    var f1 = 8.0;
    var f2 = 8.0;
    var best_rnd = vec3<f32>(0.5);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let cell = base + vec3<f32>(f32(dx), f32(dy), f32(dz));
                let rnd = hash33(cell);
                let pt = vec3<f32>(f32(dx), f32(dy), f32(dz)) + (vec3<f32>(0.15) + rnd * 0.70) - frac;
                let d = dot(pt, pt);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                    best_rnd = rnd;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    let d1 = sqrt(f1);
    let d2 = sqrt(f2);
    return vec4<f32>(d1, d2 - d1, best_rnd.x, best_rnd.y * 6.2831853);
}

// Mode 8 (`sfx/gradiant.gf` & `sfx/pafgradiant.gf` in `Tower_40` Phase 3):
// Two-act Leptys Arcane Crystal-to-Plasma Dissolve shader:
// - Act 1 (crystallize): sweeps a refractive faceted amethyst-crystal glass wave
//   across the stone block with chromatic RGB Fresnel dispersion & crisp facet glints.
// - Act 2 (shatter-dissolve): once the stone disappears underneath, fractures and
//   dissolves the crystalline shell along 3D Voronoi facets with a blazing HDR
//   white-cyan -> electric violet-magenta plasma burn frontier.
fn shade_arcane_dissolve(in: VertexOut, n_geo: vec3<f32>, view: vec3<f32>, dist_eye: f32) -> vec4<f32> {
    let t = camera.time.x;
    let is_bridge = material.water2.y > 0.5;
    let offset_mag = abs(material.offset.y);
    let stage = material.offset.z; // 1.0 = crystallize, 2.0 = shatter-dissolve

    let vor = voronoi3_crystal(in.world * 0.52);
    let edge_dist = vor.y;
    let cell_hash = vor.z;
    let cell_ang = vor.w;
    let frac_fbm = fbm2(in.world.xy * 0.55 + vec2<f32>(in.world.z * 0.38, -t * 0.12));
    let fracture = cell_hash * 0.64 + frac_fbm * 0.36;

    // Faceted crystal normal per Voronoi shard so every fragment glints like cut glass.
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_geo.z) > 0.90);
    let tang_u = normalize(cross(ref_up, n_geo));
    let tang_v = cross(n_geo, tang_u);
    let facet_n = normalize(n_geo + (tang_u * cos(cell_ang) + tang_v * sin(cell_ang)) * 0.36);

    let ndv = clamp(abs(dot(facet_n, view)), 0.0, 1.0);
    let fresnel = pow(1.0 - ndv, 2.6);
    let crack = smoothstep(0.14, 0.015, edge_dist);

    // Optical amethyst-violet refractive crystal glass + chromatic RGB prism sheen.
    let opd = 380.0 + (1.0 - ndv) * 340.0 + cell_hash * 220.0 + sin(t * 2.2 + in.world.z * 0.7) * 55.0;
    let prism = bubble_irid_refl(opd);
    let key_dir = normalize(vec3<f32>(0.34, 0.28, 0.90));
    let fill_dir = normalize(vec3<f32>(-0.55, -0.35, 0.75));
    let spec1 = pow(max(abs(dot(facet_n, normalize(key_dir + view))), 0.0), 140.0) * 2.4;
    let spec2 = pow(max(abs(dot(facet_n, normalize(fill_dir + view))), 0.0), 48.0) * 0.85;
    let crystal_body = mix(vec3<f32>(0.20, 0.10, 0.46), vec3<f32>(0.42, 0.24, 0.82), 0.35 + 0.65 * cell_hash);
    let glass_rgb = crystal_body * (0.65 + 0.35 * ndv)
        + prism * (0.28 + fresnel * 1.15)
        + vec3<f32>(0.55, 0.88, 1.0) * (crack * 0.48 + spec2 * 0.55)
        + vec3<f32>(1.45, 1.25, 1.85) * spec1;

    var burn_band = 0.0;
    var alpha = 0.0;
    var seam_boost = 0.0;

    if (is_bridge) {
        // Phase 2/3 energy bridge (`pafgradiant`): smooth crystalline materialize/dematerialize.
        // Zero `discard` in `shade_fragment` (returns premultiplied 0 no-op) so Early-Z stays active.
        let p = clamp(offset_mag / 0.80, 0.0, 1.0);
        if (p < 0.01) {
            return vec4<f32>(0.0);
        }
        let wave = p * 1.22 - (fracture * 0.55 + clamp(in.uv0.y, 0.0, 1.0) * 0.45);
        if (wave < 0.0) {
            return vec4<f32>(0.0);
        }
        burn_band = 1.0 - smoothstep(0.0, 0.18, wave);
        alpha = clamp(0.42 + fresnel * 0.46 + crack * 0.22 + burn_band * 0.55, 0.0, 0.96) * smoothstep(0.0, 0.08, p);
        seam_boost = crack * 0.65;
    } else if (stage >= 1.5 || offset_mag > 0.96) {
        // Act 2: Solid stone is gone — shatter & dissolve the floating crystal shell!
        let d = clamp(1.0 - offset_mag / 2.0, 0.0, 1.0);
        let thresh = d * 1.20 - 0.06;
        let remain = fracture - thresh;
        if (remain < 0.0) {
            return vec4<f32>(0.0);
        }
        burn_band = 1.0 - smoothstep(0.0, 0.20, remain);
        let hot_crack = crack * smoothstep(0.45, 0.0, remain);
        seam_boost = crack * 0.55 + hot_crack * 1.65;
        let tail_fade = 1.0 - smoothstep(0.86, 1.0, d);
        alpha = clamp((0.52 + fresnel * 0.44 + crack * 0.20 + burn_band * 0.55) * tail_fade, 0.0, 0.98);
    } else {
        // Act 1: Crystallize stone block -> gleaming translucent faceted amethyst glass!
        let c = clamp(offset_mag / 0.90, 0.0, 1.0);
        if (c < 0.01) {
            return vec4<f32>(0.0);
        }
        let sweep = c * 1.24 - (fracture * 0.58 + clamp(in.uv0.y, 0.0, 1.0) * 0.42);
        if (sweep < 0.0) {
            return vec4<f32>(0.0);
        }
        burn_band = 1.0 - smoothstep(0.0, 0.19, sweep);
        seam_boost = crack * (0.45 + 0.65 * c);
        alpha = clamp(0.38 + c * 0.34 + fresnel * 0.36 + burn_band * 0.48, 0.0, 0.95);
    }

    // Blazing HDR plasma edge along the crystallization / dissolve frontier (drives bloom).
    let edge_core = pow(burn_band, 2.2);
    let burn_col = mix(vec3<f32>(2.45, 0.38, 3.85), vec3<f32>(3.20, 3.75, 4.85), edge_core) * burn_band * 1.25;
    let crack_glow = mix(vec3<f32>(1.15, 0.32, 2.45), vec3<f32>(0.42, 2.10, 3.25), 0.5 + 0.5 * sin(t * 5.0 + cell_hash * 9.0)) * seam_boost;

    var rgb = glass_rgb + burn_col + crack_glow;
    let fog = fog_amount(in.world, dist_eye);
    let fog_rgb = fog_tint(dist_eye);
    rgb = mix(rgb, fog_rgb, fog * 0.72);
    return vec4<f32>(rgb, alpha);
}

fn shade_fragment(in: VertexOut) -> vec4<f32> {
    // derivatives need every pixel of a quad: before anything is discarded
    let mip_bias = camera.eye.w;
    let grad_scale = exp2(mip_bias);
    let dx = dpdx(in.world);
    let dy = dpdy(in.world);

    let modern = camera.time.y > 0.5;
    let is_character = (material.params.w & 1u) != 0u;
    let sphere0 = (material.params.w & 2u) != 0u;
    let sphere1 = (material.params.w & 4u) != 0u;
    let is_additive = material.params.z == 1u;
    let is_crystal_refl = material.params.z == 3u;
    let is_cobweb = !is_additive && !is_crystal_refl && material.water2.x > 3.5 && material.water2.x < 4.5;
    let is_glitch_wall = modern && !is_character && !is_additive && !is_crystal_refl && material.water2.x > 1.5 && material.water2.x < 2.5;
    let is_arcane_dissolve = modern && !is_character && !is_additive && !is_crystal_refl && material.water2.x > 7.5;
    let to_eye = camera.eye.xyz - in.world;
    let dist_eye = length(to_eye);
    let view = to_eye / max(dist_eye, 1e-4);
    let key_dir = normalize(vec3<f32>(0.26, 0.22, 0.94));

    // Smooth interpolated vertex normal when provided, falling back to the
    // geometric screen-derivative normal for meshes/billboards without normals.
    let vn_len = length(in.normal);
    var n_geo: vec3<f32>;
    if (vn_len > 1e-4) {
        n_geo = in.normal / vn_len;
        // Only flip true back-faces (double-sided foliage/cloth), not gently
        // grazing smooth normals near curved character silhouettes.
        if (dot(n_geo, view) < -0.25) {
            n_geo = -n_geo;
        }
    } else {
        n_geo = cross(dx, dy);
        let nlen = length(n_geo);
        n_geo = select(vec3<f32>(0.0, 0.0, 1.0), n_geo / max(nlen, 1e-12), nlen > 1e-9);
        if (dot(n_geo, view) < 0.0) {
            n_geo = -n_geo;
        }
    }

    // DirectX 8 camera-space normal sphere mapping (`Rayman3.exe` `0x47f8db`:
    // `uv_map == 4` sets `D3DTSS_TCI_CAMERASPACENORMAL` with `0.5 * N_cam + 0.5`).
    // Gives Classic 2003 gems, crowns, bubbles, and chrome trim their authentic
    // shiny reflections instead of sampling degenerate `(0, 0)` UVs.
    let cam_r_raw = vec3<f32>(camera.view_proj[0].x, camera.view_proj[1].x, camera.view_proj[2].x);
    let cam_u_raw = vec3<f32>(camera.view_proj[0].y, camera.view_proj[1].y, camera.view_proj[2].y);
    let cam_r = cam_r_raw * inverseSqrt(max(dot(cam_r_raw, cam_r_raw), 1e-12));
    let cam_u = cam_u_raw * inverseSqrt(max(dot(cam_u_raw, cam_u_raw), 1e-12));
    let sphere_uv = clamp(
        vec2<f32>(dot(n_geo, cam_r) * 0.5 + 0.5, 0.5 - dot(n_geo, cam_u) * 0.5),
        vec2<f32>(0.002),
        vec2<f32>(0.998),
    );
    let uv0_eff = select(in.uv0, sphere_uv, sphere0);
    let uv1_eff = select(in.uv1, sphere_uv, sphere1);

    let duvx_raw = dpdx(uv0_eff);
    let duvy_raw = dpdy(uv0_eff);
    let duvx = duvx_raw * grad_scale;
    let duvy = duvy_raw * grad_scale;
    let t0_raw = textureSampleBias(tex0, samp0, uv0_eff, mip_bias);
    // Gate layer-1 texture fetch under uniform `material.params.x > 1u` (skips tex1 on ~85% of draws
    // and eliminates the duplicate moss-detection sample later in `shade_fragment`).
    var t1_raw = vec4<f32>(0.0);
    if (material.params.x > 1u) {
        t1_raw = textureSampleBias(tex1, samp1, uv1_eff, mip_bias);
    }
    let h0 = dot(t0_raw.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let dhx = dpdx(h0);
    let dhy = dpdy(h0);
    let n_edge = length(fwidth(in.normal));

    // Translucent `Blend::Crystal` soap bubbles and clear diamond glass rendered inside the
    // planar reflection pass (`params.z == 3`): preserve transparent rainbow iridescence
    // and Fresnel instead of solid blobs, while stained-glass windows (`water2.x == 1.0`)
    // fall through to solid opaque stained-glass shading so exterior void never bleeds through.
    if (modern && is_crystal_refl) {
        if (material.water2.x > 5.5) {
            return vec4<f32>(0.0);
        }
        if (material.water2.x > 1.5 && material.water2.x < 2.5) {
            return shade_bubble_reflection(in, n_geo, view, dist_eye);
        }
        if (material.water2.x > 4.5) {
            return shade_glass_reflection(in, n_geo, view, dist_eye);
        }
    }

    // Modern procedural spectral shaders for `moor_60` ghost chamber (blinking lights,
    // ghost stairs & ghost walls, and volumetric light shafts).
    if (modern && is_additive && material.water2.x > 4.5) {
        if (material.water2.x < 5.5) {
            return shade_ghost_lights(in, n_geo, view, dist_eye);
        }
        if (material.water2.x < 6.5) {
            return shade_ghost_arch(in, h0, n_geo, n_edge, view, dx, dy, dhx, dhy, duvx, duvy, dist_eye);
        }
        return shade_light_shaft(in, h0, n_geo, view, dist_eye);
    }

    if (is_arcane_dissolve) {
        return shade_arcane_dissolve(in, n_geo, view, dist_eye);
    }

    // Glitchy chromatic aberration effect for no-collision illusory jump-through walls
    // (e.g. `Flash_30` Sector 121 `node=122`): horizontal reality-tear slices, bold RGB
    // chromatic channel splitting, and subtle holographic scanline flicker so the player
    // can immediately spot that the wall is not real.
    if (is_glitch_wall) {
        let t = camera.time.x;
        let ndv = clamp(dot(n_geo, view), 0.0, 1.0);
        let beat = fract(t * 0.55);
        let burst = smoothstep(0.0, 0.04, beat) * (1.0 - smoothstep(0.22, 0.34, beat))
            + smoothstep(0.56, 0.60, beat) * (1.0 - smoothstep(0.70, 0.78, beat)) * 0.70;

        // Horizontal glitch slices at two vertical frequencies (coarse blocks + fine scan tears)
        let tick1 = i32(floor(t * 3.5));
        let tick2 = i32(floor(t * 9.5));
        let row1 = i32(floor(in.world.z * 2.4));
        let row2 = i32(floor(in.world.z * 9.5));
        let h1 = hash2(vec2<i32>(row1, tick1));
        let h2 = hash2(vec2<i32>(row2, tick2 + 37));
        let h1_dir = hash2(vec2<i32>(row1 + 19, tick1 + 7)) * 2.0 - 1.0;
        let h2_dir = hash2(vec2<i32>(row2 + 53, tick2 + 13)) * 2.0 - 1.0;

        let slice1 = step(0.66 - burst * 0.24, h1);
        let slice2 = step(0.78 - burst * 0.20, h2);
        let tear_u = slice1 * h1_dir * (0.022 + 0.042 * burst)
            + slice2 * h2_dir * (0.014 + 0.032 * burst)
            + sin(in.world.z * 3.8 - t * 4.5) * 0.005;

        // Chromatic aberration RGB channel separation (always readable, stronger on tears & grazing edges)
        let ca_u = 0.016 + 0.018 * (1.0 - ndv) + (slice1 * 0.024 + slice2 * 0.018) * (0.65 + 0.65 * burst);
        let ca_v = 0.0045 + slice2 * 0.008 * h2_dir;
        let uv_g = in.uv0 + vec2<f32>(tear_u, 0.0);
        let uv_r = uv_g + vec2<f32>(ca_u, ca_v);
        let uv_b = uv_g - vec2<f32>(ca_u, ca_v * 0.75);

        let sr = textureSampleGrad(tex0, samp0, uv_r, duvx, duvy);
        let sg = textureSampleGrad(tex0, samp0, uv_g, duvx, duvy);
        let sb = textureSampleGrad(tex0, samp0, uv_b, duvx, duvy);
        var wall_rgb = vec3<f32>(sr.r, sg.g, sb.b) * in.color.rgb;

        // Prismatic RGB edge bleed wherever displaced R/B channels separate across stone relief
        let red_bleed = max(sr.r - sg.g, 0.0);
        let blue_bleed = max(sb.b - sg.g, 0.0);
        let chroma_fringe = vec3<f32>(red_bleed * 1.55, (red_bleed + blue_bleed) * 0.28, blue_bleed * 1.65)
            + vec3<f32>(0.95, 0.14, 0.52) * (slice1 * max(h1_dir, 0.0) * 0.24)
            + vec3<f32>(0.10, 0.88, 1.00) * (slice1 * max(-h1_dir, 0.0) * 0.26);

        // Moving subtle scanline shimmer + thin cyan/magenta phase lines + grazing hologram rim
        let scan = 0.90 + 0.10 * sin(in.world.z * 42.0 - t * 14.0);
        let phase_bar = pow(max(sin(in.world.z * 4.2 - t * 3.4), 0.0), 22.0) * (0.35 + 0.45 * burst);
        let rim = pow(1.0 - ndv, 2.2) * vec3<f32>(0.24, 0.76, 1.0) * 0.42;
        let pulse_tint = mix(vec3<f32>(0.16, 0.92, 1.0), vec3<f32>(1.0, 0.22, 0.72), 0.5 + 0.5 * sin(in.world.z * 2.1 + t * 5.0));

        wall_rgb = wall_rgb * scan + chroma_fringe * (0.65 + 0.45 * burst) + pulse_tint * (phase_bar * 0.45 + slice2 * 0.14) + rim;
        let fog = fog_amount(in.world, dist_eye);
        let fog_rgb = fog_tint(dist_eye);
        return vec4<f32>(mix(wall_rgb, fog_rgb, fog), sg.a * in.color.a);
    }

    // Standard material surface tuning (POM depth, SSS intensity, wetness, snow/sand deform & sparkle).
    let pom_depth = select(0.0, material.water.x, modern && !is_character && !is_additive && !is_cobweb && !sphere0);
    let mat_sss = select(0.0, material.water.y, modern && !is_character && !is_additive && !is_cobweb);
    let mat_wet = select(0.0, material.water.z, modern && !is_character && !is_additive && !is_cobweb);
    let mat_deform = select(0.0, material.water.w, modern && !is_character && !is_additive && !is_cobweb);
    let mat_sparkle = select(0.0, material.offset.z, modern && !is_character && !is_additive && !is_cobweb);
    let sss_tint = material.water2.yzw;

    // Stabilized world-space mid-plane-centered Steep POM on nearby opaque stone/brick/wood surfaces.
    var t0_eff = t0_raw;
    var pom_shadow = 1.0;
    var n = n_geo;
    if (pom_depth > 0.001 && dist_eye < 42.0) {
        let pom = eval_steep_pom(in.uv0, t0_raw, n_geo, view, key_dir, dx, dy, duvx_raw, duvy_raw, duvx, duvy, pom_depth, dist_eye, n_edge);
        t0_eff = pom.albedo;
        n = pom.normal;
        pom_shadow = pom.self_shadow;
    } else if (modern && !is_character && !is_additive && !is_cobweb) {
        n = perturb_normal(n_geo, dx, dy, dhx, dhy, dist_eye);
    }

    // Interactive snow / sand / mud footprint heightfield normal & cavity darkening
    let def_detail = eval_deform_detail(in.world, n, select(0.0, mat_deform, n_geo.z > 0.45), dist_eye);
    n = def_detail.normal;

    // Close-up footprint-filtered tri-planar PBR micro-grain & micro-normal detail
    let world_fp = max(length(dx), length(dy));
    var micro_albedo = 1.0;
    if (modern && !is_character && !is_additive && !is_cobweb && dist_eye < 16.5) {
        let md = eval_micro_detail(in.world, n, n_geo, world_fp, dist_eye);
        micro_albedo = md.albedo_mul;
        n = md.normal;
    }

    // Geometric/Toksvig screen-space normal-variance AA (prevents grazing specular twinkling)
    let dn_x = dpdx(n);
    let dn_y = dpdy(n);
    let n_var = clamp(dot(dn_x, dn_x) + dot(dn_y, dn_y), 0.0, 1.0);
    let spec_aa = 1.0 / (1.0 + n_var * 10.0);

    // Reuse `t1_raw` sampled once in uniform control flow for green-moss detection.
    var albedo_eff = t0_eff.rgb;
    if (modern && !is_character && !is_additive && !is_cobweb && material.params.x > 1u) {
        let w1 = clamp(in.weights.y, 0.0, 1.0);
        switch material.params.y {
            case 1u, 6u, 9u: {}
            case 3u: { albedo_eff = mix(albedo_eff, t1_raw.rgb, t1_raw.a * w1); }
            case 4u: { albedo_eff = albedo_eff * mix(vec3<f32>(1.0), t1_raw.rgb, t1_raw.a * w1); }
            default: { albedo_eff = mix(albedo_eff, t1_raw.rgb, w1); }
        }
    }

    // Green moss mask on world surfaces (matches `shells.wgsl`): moss stays velvety
    // and matte with zero mirror reflection, zero puddles, zero wet plastic sheen, and low specular.
    let moss_excess = albedo_eff.g - max(albedo_eff.r * 0.96, albedo_eff.b * 0.94);
    let moss_mask = select(
        0.0,
        smoothstep(0.015, 0.085, moss_excess) * smoothstep(0.14, 0.30, albedo_eff.g),
        modern && !is_character && !is_additive && !is_cobweb,
    );
    let refl_scale = select(1.0, material.offset.w, material.offset.w > 0.001);
    let is_rough_stone = modern && !is_character && !is_additive && !is_cobweb && refl_scale < 0.99;
    let h_eff = dot(albedo_eff, vec3<f32>(0.299, 0.587, 0.114));
    let baked_luma_early = dot(in.color.rgb, vec3<f32>(0.299, 0.587, 0.114));

    // Sky-occluded atmospheric rain wetness, organic rain puddles, and concentric rain ripples
    // strictly on open-sky upward-facing non-moss playable surfaces (completely dry inside caves,
    // under roofs, and on distant/pitch-black horizon backdrops).
    var puddle = 0.0;
    var puddle_apron = 0.0;
    var rain_damp = 0.0;
    let puddle_dist_fade = 1.0 - smoothstep(55.0, 95.0, dist_eye);
    let puddle_lit_gate = smoothstep(0.015, 0.085, baked_luma_early * max(h_eff, 0.06));
    if (modern && !is_character && !is_additive && !is_cobweb && n_geo.z > 0.22 && puddle_dist_fade > 0.01 && puddle_lit_gate > 0.01 && (rain_info.params.x > 0.005 || rain_info.params.y > 0.005)) {
        let sky_exp = rain_sky_exposure(in.world) * puddle_dist_fade * puddle_lit_gate;
        if (sky_exp > 0.01) {
            let non_moss = 1.0 - moss_mask;
            rain_damp = sky_exp * rain_info.params.x * smoothstep(0.22, 0.84, n_geo.z) * non_moss;
            let flat_w = smoothstep(0.80, 0.94, n_geo.z);
            if (rain_info.params.y > 0.005 && flat_w > 0.01 && non_moss > 0.02) {
                // Pool naturally in slightly lower/darker stone hollows
                let pfield = rain_puddle_field(in.world.xy) + (0.52 - h_eff) * 0.16;
                puddle = smoothstep(0.51, 0.60, pfield) * sky_exp * flat_w * non_moss * rain_info.params.y;
                puddle_apron = smoothstep(0.39, 0.56, pfield) * sky_exp * flat_w * non_moss * rain_info.params.y;
                if (puddle > 0.03) {
                    let rip = rain_ripple_normal(in.world.xy, camera.time.x, dist_eye) * rain_info.params.x;
                    let water_n = normalize(vec3<f32>(rip.x, rip.y, 1.0));
                    n = normalize(mix(n, water_n, puddle * 0.95));
                }
            }
        }
    }

    // Capillary shoreline wetness strictly along the XY banks of nearby water pools.
    var shore_wet = 0.0;
    if (modern && !is_character && !is_additive && !is_cobweb && camera.time.w > 0.5) {
        shore_wet = shoreline_wetness(in.world, n_geo);
    }
    let rain_wet = clamp(rain_damp * 0.24 + puddle_apron * 0.46 + puddle * 0.96, 0.0, 1.0);
    let raw_wetness = select(clamp(max(max(mat_wet, shore_wet), rain_wet), 0.0, 1.0), clamp(in.extra.x, 0.0, 1.0), is_character);
    let wetness = raw_wetness * (1.0 - moss_mask * 0.92);

    // surface gloss boosted smoothly by wetness and puddles; kept matte on moss & rough raised stone
    let base_gloss = clamp(0.16 + 0.34 * h_eff, 0.14, 0.48) * select(1.0, mix(0.52, 1.0, puddle), is_rough_stone);
    let gloss = select(0.0, clamp(base_gloss + wetness * 0.52, 0.10, 0.96) * (1.0 - moss_mask * 0.86), modern && !is_additive);

    let has_lights = light_grid.look.x > 0.0 && light_grid.dims.x > 0u;
    var dl = DynamicLight(vec3<f32>(0.0), vec3<f32>(0.0));
    var tdl = DynamicLight(vec3<f32>(0.0), vec3<f32>(0.0));
    if (!is_additive) {
        if (has_lights) {
            dl = dynamic_light(in.world, n, view, gloss);
        }
        if (modern) {
            tdl = transient_dynamic_light(in.world, n, view, max(gloss, 0.28));
            dl.specular += tdl.specular;
        }
    }

    if (is_cobweb) {
        return shade_cobweb(in, n_geo, view, dl, modern);
    }

    var vertex_light = in.color;
    let baked_luma_in = dot(in.color.rgb, vec3<f32>(0.299, 0.587, 0.114));
    if (modern) {
        if (!is_character && !is_additive) {
            let baked = in.color.rgb;
            let room = 1.0 - 0.65 * clamp(baked_luma_in, 0.0, 1.0);
            let base = select(baked, max(baked * light_grid.look.y + dl.diffuse * room, vec3<f32>(0.0)), has_lights);
            vertex_light = vec4<f32>(base + tdl.diffuse, in.color.a);
        } else if (is_character && !is_additive) {
            // Characters pick up warm/cool glow from nearby static & transient dynamic lights
            let static_b = select(vec3<f32>(0.0), dl.diffuse * 0.36, has_lights);
            vertex_light = vec4<f32>(in.color.rgb + static_b + tdl.diffuse * 0.72, in.color.a);
        }
    } else if (!is_additive) {
        // Authentic Classic 2003 shading (no normal maps, POM, PBR, SSAO, or shadow cubes):
        // uses original 2003 vertex normals (`n_geo`), baked RLI with MODULATE2X contrast/
        // overbright response, and lightweight unshadowed diffuse sector lights.
        let sun_len = length(shadow.sun.xyz);
        let c_sun = select(key_dir, normalize(-shadow.sun.xyz), shadow.sun.w > 0.01 && sun_len > 0.1);
        let c_ndl = dot(n_geo, c_sun);
        let c_hemi = n_geo.z * 0.5 + 0.5;
        if (!is_character) {
            let baked = in.color.rgb;
            let room = 1.0 - 0.65 * clamp(baked_luma_in, 0.0, 1.0);
            let base_lit = select(baked, max(baked * 0.90 + dl.diffuse * (room * 0.72), vec3<f32>(0.0)), has_lights);
            // Subtle vertex-normal directional form so moving SPOs (doors, bridges, altars)
            // and broad baked facets have genuine 3D shading instead of flat albedo.
            let c_flat = smoothstep(0.32, 0.92, baked_luma_in);
            let c_dir = mix(0.76, 1.15, clamp(c_ndl * 0.46 + c_hemi * 0.34 + 0.28, 0.0, 1.0));
            let c_form = mix(1.0, c_dir, 0.48 + 0.36 * c_flat);
            let c_shaped = pow(max(base_lit * c_form, vec3<f32>(0.0)), vec3<f32>(1.15)) * 1.08;
            vertex_light = vec4<f32>(c_shaped, in.color.a);
        } else if (sphere0) {
            // DirectX 8 fixed-function lighting saturates `D3DFVF_DIFFUSE` (`Emissive + Diffuse * Light`)
            // to `[0, 1]`: clamping Classic sphere-mapped gems, crowns, and chrome to `<= 1.0` keeps the
            // full dark-to-bright highlight contrast of `gold_txy_reflect*.gf` instead of blowing out to flat neon.
            let c_bounce = select(vec3<f32>(0.0), dl.diffuse * 0.20, has_lights);
            vertex_light = vec4<f32>(clamp(in.color.rgb + c_bounce, vec3<f32>(0.0), vec3<f32>(1.0)), in.color.a);
        } else {
            // Characters carry authentic `0xB1 & 0x02` Gouraud vertex lighting plus gentle
            // local diffuse point-light bounce and clean top-key legibility in dark alcoves.
            let c_bounce = select(vec3<f32>(0.0), dl.diffuse * 0.28, has_lights);
            let dark_room = 1.0 - clamp(baked_luma_in * 1.15, 0.0, 1.0);
            let c_fill = vec3<f32>(0.05 + 0.13 * clamp(c_ndl * 0.5 + 0.5, 0.0, 1.0)) * dark_room;
            vertex_light = vec4<f32>(max(in.color.rgb + c_bounce + c_fill, vec3<f32>(0.0)), in.color.a);
        }
    }

    let s = shade(in, t0_eff, t1_raw, vertex_light);
    var c = s.color;

    // additive things (glows) are light themselves; the rest receives shadows + modern surface response
    if (!is_additive) {
        let dl_luma = dot(dl.diffuse, vec3<f32>(0.299, 0.587, 0.114));
        let baked_luma = dot(in.color.rgb, vec3<f32>(0.299, 0.587, 0.114));
        let char_sh = shadow_light(in.world, n_geo, dl_luma);
        let world_sh = select(1.0, world_shadow_light(in.world, n_geo, baked_luma, dl_luma, is_character), modern);
        let shadow_vis = min(char_sh, world_sh);
        c = vec4<f32>(c.rgb * (shadow_vis * pom_shadow), c.a);

        if (modern) {
            let sky_tint = max(camera.fog_color.rgb * 1.35, vec3<f32>(0.28, 0.38, 0.55));
            let ndv = clamp(dot(n, view), 0.0, 1.0);
            let om_ndv = 1.0 - ndv;
            let om2 = om_ndv * om_ndv;
            let fresnel = om2 * om_ndv;
            let wet_fresnel = om2 * om2 * wetness;
            // Realistic wet darkening (internal reflection inside thin water film)
            let wet_darken = mix(1.0, 0.78, wetness);
            // Projected chromatic underwater caustics strictly inside submerged water volumes
            var caustics = vec3<f32>(0.0);
            if (camera.time.w > 0.5) {
                caustics = underwater_caustics(in.world, n_geo, dist_eye) * shadow_vis;
            }

            if (is_character) {
                // Crisp fairy-tale rim light + directional specular + wet sheen + subtle warm SSS
                let half_k = normalize(key_dir + view);
                let spec_pow = mix(22.0, 52.0, wetness) * mix(1.0, 0.45, clamp(n_var * 3.0, 0.0, 1.0));
                let spec_mul = mix(0.16, 0.50, wetness) * spec_aa;
                let key_spec = pow(max(dot(n_geo, half_k), 0.0), spec_pow) * spec_mul;
                let rim = sky_tint * (fresnel * 0.34 + wet_fresnel * 0.42);
                // Soft warm wrap subsurface scatter across Rayman's nose, hands, and cheeks
                let wrap_sss = in.extra.y * smoothstep(-0.35, 0.55, dot(n_geo, key_dir)) * (1.0 - ndv * 0.55);
                let char_sss = vec3<f32>(1.0, 0.56, 0.40) * c.rgb * wrap_sss * 0.22;
                // Subtle plush Charlie/velvet grazing sheen on saturated fabrics (Rayman's hoodie & Hoodlum cloaks)
                let c_max = max(c.r, max(c.g, c.b));
                let c_min = min(c.r, min(c.g, c.b));
                let sat = (c_max - c_min) / max(c_max, 0.05);
                let velvet_sheen = c.rgb * pow(1.0 - ndv, 2.6) * (0.24 * sat * (1.0 - wetness));
                let luma_scale = 0.45 + 0.55 * dot(in.color.rgb, vec3<f32>(0.333));
                c = vec4<f32>(
                    c.rgb * wet_darken + c.rgb * caustics * 0.85 + char_sss + velvet_sheen + rim + dl.specular * (0.55 + 0.65 * wetness) + vec3<f32>(key_spec) * luma_scale,
                    c.a
                );
            } else {
                // Tactile micro-relief from POM/bump + deform cavity shading + point-light specular + wet sheen + backlit SSS + snow sparkle
                let relief_gain = select(0.34, 0.48, is_rough_stone);
                let relief = dot(n - n_geo, key_dir) * relief_gain;
                let relief_scale = clamp(1.0 + relief, 0.68, 1.32);
                // Inside depressed snow tracks shift slightly icy-blue shadowed; sand/mud darkens warmly
                let is_snow_track = mat_sparkle > 0.25;
                let track_tint = select(
                    mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.64, 0.58), def_detail.depression),
                    mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.78, 0.96), def_detail.depression),
                    is_snow_track,
                );
                let rim_lift = 1.0 + def_detail.rim * 0.14;
                let half_k = normalize(key_dir + view);
                let wet_pow = mix(46.0, 14.0, clamp(n_var * 3.2, 0.0, 1.0));
                let wet_spec = pow(max(dot(n, half_k), 0.0), wet_pow) * (0.34 * wetness + 0.12 * def_detail.rim) * spec_aa * shadow_vis * (1.0 - moss_mask);
                let rough_grazing = select(1.0, 0.42, is_rough_stone) * (1.0 - moss_mask * 0.88);
                let grazing = sky_tint * (fresnel * 0.085 + wet_fresnel * 0.34) * clamp(dot(in.color.rgb, vec3<f32>(0.333)) + 0.25, 0.0, 1.0) * rough_grazing;
                // Soft velvety matte micro-fuzz grazing on green moss seams (organic moss, never glassy)
                let moss_velvet = c.rgb * moss_mask * pow(1.0 - ndv, 2.2) * 0.14;
                // Micro-facet diamond crystal glints across snowbanks & ice
                let sparkle = snow_sparkle(in.world, n, view, key_dir, dist_eye, mat_sparkle) * shadow_vis;
                // Backlit subsurface translucency for swamp mushrooms, forest foliage, slimes, and alpine snow;
                // on stone-with-moss paths (`pom_depth > 0.025` with green moss SSS tint), restrict SSS to moss seams.
                var sss_contrib = vec3<f32>(0.0);
                let green_moss_sss = pom_depth > 0.025 && sss_tint.g > sss_tint.r;
                let eff_sss = select(mat_sss, mat_sss * moss_mask, is_rough_stone || green_moss_sss);
                if (eff_sss > 0.01) {
                    let back_sun = pow(clamp(dot(view, normalize(-key_dir + n * 0.45)), 0.0, 1.0), 3.0) * shadow_vis;
                    let wrap_sun = clamp((dot(n, key_dir) + 0.55) / 1.55, 0.0, 1.0) * 0.35;
                    let torch_trans = dl.diffuse * (0.38 + 0.45 * fresnel);
                    let tint = select(vec3<f32>(0.75, 0.95, 0.30), sss_tint, dot(sss_tint, vec3<f32>(1.0)) > 0.01);
                    sss_contrib = c.rgb * tint * eff_sss * (back_sun * 0.55 + wrap_sun * 0.22 + dot(torch_trans, vec3<f32>(0.333)) * 0.65);
                }
                let rough_spec_mul = select(1.0, mix(0.45, 1.35, puddle), is_rough_stone) * (1.0 - moss_mask * 0.85);
                var lit_rgb = c.rgb * (relief_scale * wet_darken * mix(1.0, 0.64, puddle) * rim_lift * mix(micro_albedo, 1.0, puddle)) * track_tint
                    + (c.rgb * 0.85 + vec3<f32>(0.12, 0.20, 0.24)) * caustics
                    + sss_contrib
                    + moss_velvet
                    + sparkle
                    + dl.specular * (shadow_vis * spec_aa * rough_spec_mul * (1.0 + 0.85 * wetness + 0.95 * puddle))
                    + vec3<f32>(wet_spec)
                    + grazing;
                if (puddle > 0.01) {
                    // Rain puddle glassy Fresnel overcast-sky reflection + crisp rain-ripple specular glints
                    let puddle_fres = 0.08 + 0.92 * pow(1.0 - ndv, 3.4);
                    let puddle_sky = sky_tint * (0.62 + 0.48 * shadow_vis);
                    let ripple_glint = pow(max(dot(n, half_k), 0.0), 78.0) * puddle * 0.78 * spec_aa * (0.55 + 0.45 * shadow_vis);
                    lit_rgb = mix(lit_rgb, puddle_sky, puddle * puddle_fres * 0.74) + vec3<f32>(ripple_glint);
                }
                c = vec4<f32>(lit_rgb, c.a);
            }
        }
    }

    switch material.params.z {
        // additive: `shade()` already scaled each layer once by its alpha & weight;
        // `Rayman3.exe` (`0x47f42e`) disables fog (`D3DRS_FOGENABLE = 0`) on additive
        // passes so distant stars, galaxies, flames, and neon highway rails glow cleanly.
        case 1u: {
            return vec4<f32>(c.rgb, 1.0);
        }
        // alpha: premultiplied for the blend state
        case 2u: {
            let fog = fog_amount(in.world, dist_eye);
            let fog_rgb = fog_tint(dist_eye);
            var r = s.reflection;
            if (modern && r.a > 0.001) {
                let ndv_r = clamp(dot(n, view), 0.0, 1.0);
                let om_r = 1.0 - ndv_r;
                let fres_r = om_r * om_r * om_r;
                let rough_fres = select(1.0, mix(0.50, 1.35, fres_r), is_rough_stone);
                let r_base = r.a * refl_scale * rough_fres;
                // Open-sky rain puddles on rough cobblestone catch stronger lantern/sky reflections
                let r_puddle = max(r_base, r.a * (0.58 + 0.26 * fres_r));
                r.a = clamp(mix(r_base, r_puddle, puddle) * (1.0 - moss_mask), 0.0, 1.0);
            }
            let rgb = mix(mix(c.rgb, r.rgb, r.a), fog_rgb, fog);
            return vec4<f32>(rgb * c.a, c.a * (1.0 - r.a));
        }
        default: {
            let fog = fog_amount(in.world, dist_eye);
            let fog_rgb = fog_tint(dist_eye);
            return vec4<f32>(mix(c.rgb, fog_rgb, fog), c.a);
        }
    }
}

// Main-pass entry point: ZERO `discard` anywhere in `shade_fragment`'s call graph so
// Vulkan/DX12/Metal drivers enable full hardware Early-Z rejection on all opaque draws.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade_fragment(in);
}

// Planar-reflection entry point: enforces the reflection clip plane (`camera.clip`).
@fragment
fn fs_clipped(in: VertexOut) -> @location(0) vec4<f32> {
    let out = shade_fragment(in);
    if (dot(camera.clip.xyz, in.world) < camera.clip.w) {
        discard;
    }
    return out;
}

// Single-sample alpha-tested cutout entry point used for 1× non-MSAA rippled
// water reflections (replaces 4× MSAA alpha-to-coverage with crisp alpha-test).
@fragment
fn fs_cutout_1x(in: VertexOut) -> @location(0) vec4<f32> {
    let out = shade_fragment(in);
    if (dot(camera.clip.xyz, in.world) < camera.clip.w || out.a < 0.48) {
        discard;
    }
    return out;
}
