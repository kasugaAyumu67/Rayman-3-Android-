// Modern refractive crystal & antique church-window glass shader:
//
// Mode 0 (`material.water2.x < 0.5`) — Cut Gemstones (yellow, red, green gems):
// - Analytical 3D internal pavilion facets (total internal reflection inside the gem)
//   creating sharp dark-next-to-brilliant internal crystal shards on every face
// - Deep Beer-Lambert jewel absorption (rich blood-ruby / emerald / honey-amber,
//   never washed-out pastel or chalky milky-white)
// - Screen-space optical refraction with prismatic RGB dispersion fire
// - Geometric facet-ridge diamond edge highlights + razor-sharp HDR clear-coat specular
//
// Mode 1 (`material.water2.x >= 0.5`) — Smooth Leaded Stained & Architectural Glass:
// - 100% smooth vertex normals (zero flat-triangle seams on curved domes/lanterns)
// - Texture-derived leaded-glass bevel/pillow normals from the dark lead-came borders
// - Optical screen-space refraction warping geometry behind the glass panes
// - Symmetric, glare-free Fresnel sky sheen + rich backlit stained-glass transmittance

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
    // Packed shader parameters:
    // Crystal: x=IOR, y=transparency, z=dispersion, w=specular
    // Glass:   x=IOR, y=transparency, z=bump,       w=specular
    // Bubble:  x=IOR, y=iridescence,  z=dispersion, w=specular
    // Gold:    rgb=24k metallic F0 tint, w=specular
    crystal: vec4<f32>,
    // x: 0.0 = crystal gem, 1.0 = leaded/imperfect glass, 2.0 = soap/arcane bubble,
    //    3.0 = reflective 24k gold, 4.0 = Alyx sloshing liquid-in-glass
    // y: spatial ripple frequency (glass) / arcane flag (bubble) / polish (gold) / fill (liquid_glass)
    // z: industrial imperfections (glass) / wobble scale (liquid_glass)
    water2: vec4<f32>,
    // LiquidGlass: rgb = meniscus foam highlight tint
    wind: vec4<f32>,
    offset: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

struct CrystalPass {
    // xy: viewport size in pixels, zw: 1 / viewport size
    screen: vec4<f32>,
    // Camera world-space basis for physically directional screen-space refraction
    view_right: vec4<f32>,
    view_up: vec4<f32>,
    view_fwd: vec4<f32>,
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
@group(2) @binding(0) var<uniform> pass_data: CrystalPass;
@group(2) @binding(1) var scene_bg: texture_2d<f32>;
@group(2) @binding(2) var linear_clamp: sampler;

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
    @location(4) uv1: vec2<f32>,
    // LiquidGlass: x = normalized local height (-1..1), y = slosh plane dz, z = agitation, w = 1 if dynamic
    @location(5) liquid: vec4<f32>,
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
    out.uv1 = v.uv1;
    out.liquid = v.wind;
    return out;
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

// High-contrast studio/sky environment probe so polished glass & gems show
// deep dark contrasts right next to crisp sky highlights (never milky grey).
fn studio_env(dir: vec3<f32>, sky_base: vec3<f32>) -> vec3<f32> {
    let up = dir.z;
    // Deep shadow band below horizon, sharp bright horizon rim, crisp sky dome above
    let ground = sky_base * 0.14;
    let horizon = mix(sky_base * 0.9 + vec3<f32>(0.22, 0.25, 0.30), vec3<f32>(1.05, 1.02, 0.98), 0.45);
    let zenith = mix(sky_base * 0.55, vec3<f32>(0.42, 0.56, 0.85), 0.50);
    var col = select(
        mix(ground, horizon, smoothstep(-0.55, 0.02, up)),
        mix(horizon, zenith, smoothstep(0.0, 0.65, up)),
        up > 0.0,
    );
    // Two crisp overhead key windows + warm side bounce for jewel scintillation
    let k1 = normalize(vec3<f32>(0.38, -0.28, 0.88));
    let k2 = normalize(vec3<f32>(-0.66, 0.44, 0.61));
    let k3 = normalize(vec3<f32>(0.18, 0.78, 0.60));
    col += vec3<f32>(1.65, 1.58, 1.45) * pow(max(dot(dir, k1), 0.0), 48.0);
    col += vec3<f32>(0.95, 1.08, 1.35) * pow(max(dot(dir, k2), 0.0), 32.0);
    col += vec3<f32>(1.10, 0.95, 0.82) * pow(max(dot(dir, k3), 0.0), 28.0);
    return col;
}

// Smooth, azimuth-symmetric reflection dome for architectural & stained glass.
// No directional point-light hotspots, so curved domes and lanterns look rich,
// smooth, and glossy from all 360 degrees without one-sided white glare.
fn glass_env(dir: vec3<f32>, sky_base: vec3<f32>) -> vec3<f32> {
    let up = dir.z;
    let ground = sky_base * 0.28 + vec3<f32>(0.04, 0.05, 0.08);
    let horizon = mix(sky_base * 0.85 + vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.76, 0.80, 0.86), 0.32);
    let zenith = mix(sky_base * 0.65 + vec3<f32>(0.12, 0.16, 0.26), vec3<f32>(0.48, 0.62, 0.88), 0.38);
    return select(
        mix(ground, horizon, smoothstep(-0.65, 0.05, up)),
        mix(horizon, zenith, smoothstep(0.0, 0.72, up)),
        up > 0.0,
    );
}

// Smooth mask separating colored/clear glass panes (1.0) from dark lead cames / mullions (0.0).
fn glass_pane_height(rgb: vec3<f32>) -> f32 {
    let luma = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    let chroma = max_c - min_c;
    return smoothstep(0.05, 0.24, luma + chroma * 0.72);
}

fn shade_glass(in: VertexOut, view: vec3<f32>, dist: f32, n_smooth: vec3<f32>) -> vec4<f32> {
    // Perform all implicit-derivative texture samples and dpdx/dpdy in uniform
    // control flow before any alpha discard.
    let tex_sample = textureSample(tex0, samp0, in.uv0);
    let tex_dim = max(vec2<f32>(textureDimensions(tex0, 0)), vec2<f32>(64.0));
    let eps = max(vec2<f32>(2.4) / tex_dim, vec2<f32>(0.012));
    let s_r = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>( eps.x, 0.0), 1.25).rgb;
    let s_l = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(-eps.x, 0.0), 1.25).rgb;
    let s_u = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(0.0,  eps.y), 1.25).rgb;
    let s_d = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(0.0, -eps.y), 1.25).rgb;

    let eps2 = eps * 2.2;
    let w_r = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>( eps2.x, 0.0), 2.0).rgb;
    let w_l = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(-eps2.x, 0.0), 2.0).rgb;
    let w_u = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(0.0,  eps2.y), 2.0).rgb;
    let w_d = textureSampleBias(tex0, samp0, in.uv0 + vec2<f32>(0.0, -eps2.y), 2.0).rgb;

    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let duvx = dpdx(in.uv0);
    let duvy = dpdy(in.uv0);

    if (tex_sample.a < 0.04) {
        discard;
    }

    let ior = max(material.crystal.x, 1.05);
    let base_transparency = clamp(material.crystal.y, 0.0, 0.95);
    let bump_strength = material.crystal.z;
    let spec_strength = material.crystal.w;

    // 100% smooth vertex normal so curved domes and lanterns never show triangle seams.
    let base_n = n_smooth;

    // Smooth UV cotangent basis projected onto base_n's tangent plane.
    let dp1 = dpx - base_n * dot(dpx, base_n);
    let dp2 = dpy - base_n * dot(dpy, base_n);
    let sign_w = select(1.0, -1.0, dot(cross(dp1, dp2), base_n) < 0.0);
    let dp2_perp = cross(dp2, base_n);
    let dp1_perp = cross(base_n, dp1);
    let raw_t = (dp2_perp * duvx.x + dp1_perp * duvy.x) * sign_w;
    let raw_b = (dp2_perp * duvx.y + dp1_perp * duvy.y) * sign_w;
    let max_tb = max(dot(raw_t, raw_t), dot(raw_b, raw_b));
    let inv_max = inverseSqrt(max(max_tb, 1e-8));
    let uv_valid = smoothstep(1e-5, 1e-3, max_tb);
    let t_uv = raw_t * inv_max;
    let b_uv = raw_b * inv_max;

    // Separate stained/clear glass panes from dark lead cames / mullions.
    let rgb_tex = tex_sample.rgb;
    let luma = dot(rgb_tex, vec3<f32>(0.299, 0.587, 0.114));
    let max_c = max(rgb_tex.r, max(rgb_tex.g, rgb_tex.b));
    let min_c = min(rgb_tex.r, min(rgb_tex.g, rgb_tex.b));
    let chroma = max_c - min_c;
    let glass_mask = glass_pane_height(rgb_tex);

    // Texture-derived leaded-glass bevel/pillow gradient: each colored pane bulges
    // gently out of its recessed dark lead frame with zero procedural polka dots.
    let dh_du = (glass_pane_height(s_r) - glass_pane_height(s_l)) * 0.55
              + (glass_pane_height(w_r) - glass_pane_height(w_l)) * 0.45;
    let dh_dv = (glass_pane_height(s_u) - glass_pane_height(s_d)) * 0.55
              + (glass_pane_height(w_u) - glass_pane_height(w_d)) * 0.45;

    let dist_fade = clamp(1.0 - smoothstep(28.0, 95.0, dist), 0.25, 1.0);
    let bevel_strength = clamp(bump_strength * 0.85, 0.15, 0.60) * glass_mask * uv_valid * dist_fade;
    let bevel_vec = (-t_uv * dh_du - b_uv * dh_dv) * bevel_strength;

    // Ultra-broad, low-amplitude crown-glass curvature for subtle optical refraction
    // on plain unframed clear windows (invisible as bumps, no repeating spots).
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(base_n.z) > 0.92);
    let w_tan = normalize(cross(up_ref, base_n));
    let w_bit = normalize(cross(base_n, w_tan));
    let gentle_wave = (w_tan * cos(in.world.x * 0.45 + in.world.y * 0.30)
                     + w_bit * sin(in.world.z * 0.42 - in.world.x * 0.28)) * (0.028 * glass_mask * dist_fade);

    // Industrial blown-glass imperfections (Factory glass tubes, lamps, antique panes):
    // wavy borosilicate thickness ripples, trapped air bubbles, diagonal micro-scratches,
    // mineral grime streaks, and selective frosted refraction distortion.
    let imp = clamp(material.water2.z, 0.0, 1.5);
    var imp_n = vec3<f32>(0.0);
    var scratch_glint = 0.0;
    var bubble_glint = 0.0;
    var grime = 0.0;
    if (imp > 0.05) {
        let wp = in.world * max(material.water2.y * 0.45, 0.8);
        // 1. Subtle hand-blown borosilicate glass waves (organic lensing without S-curve glare)
        let wx = sin(wp.x * 1.35 + wp.z * 1.45 + sin(wp.y * 1.1) * 0.7)
               + 0.45 * sin(wp.z * 3.1 - wp.x * 2.2);
        let wy = cos(wp.y * 1.40 - wp.z * 1.25 + cos(wp.x * 1.0) * 0.6)
               + 0.45 * cos(wp.z * 2.8 + wp.y * 2.4);
        imp_n += (w_tan * wx + w_bit * wy) * (0.028 * imp * dist_fade);

        // 2. Tiny pinpoint trapped glass seeds / air micro-bubbles inside the thick wall
        let bcell = floor(wp * 7.2);
        let bfrac = fract(wp * 7.2);
        let bh = fract(sin(vec3<f32>(
            dot(bcell, vec3<f32>(127.1, 311.7, 74.7)),
            dot(bcell, vec3<f32>(269.5, 183.3, 246.1)),
            dot(bcell, vec3<f32>(113.5, 271.9, 124.6)),
        )) * 43758.5453);
        let bdist = length(bfrac - (vec3<f32>(0.22) + bh * 0.56));
        let b_exist = step(0.84, fract(bh.x * 19.3 + bh.y * 7.1 + bh.z * 11.7));
        let bubble = (1.0 - smoothstep(0.025, 0.075, bdist)) * b_exist * imp * dist_fade;
        bubble_glint = bubble;
        imp_n += normalize(bfrac - vec3<f32>(0.5)) * (bubble * 0.18);

        // 3. Fine anisotropic hairline factory scuffs & diagonal scratches
        let s1 = fract(sin(floor((in.world.x * 7.5 + in.world.z * 11.2) * 3.5)) * 43758.5);
        let s2 = abs(fract((in.world.x * 2.4 - in.world.y * 1.9 + in.world.z * 3.2) * 2.6 + s1 * 0.4) - 0.5);
        let s_mask = smoothstep(0.62, 0.94, sin(in.world.z * 2.1 + in.world.x * 1.7) * 0.5 + 0.5);
        scratch_glint = (1.0 - smoothstep(0.005, 0.018, s2)) * s_mask * imp * dist_fade * 0.42;

        // 4. Patchy industrial soot/condensation smudges (mostly subtle; thickens near frame edges)
        let g1 = sin(wp.x * 0.85 + sin(wp.y * 1.3)) * cos(wp.z * 0.65 + cos(wp.x * 0.9));
        let g2 = sin(wp.y * 2.1 - wp.z * 1.7 + wp.x * 1.4);
        let frame_soot = clamp(1.0 - luma, 0.0, 1.0);
        grime = clamp((smoothstep(0.28, 0.88, 0.5 + 0.35 * g1 + 0.22 * g2) * 0.36 + frame_soot * 0.72) * imp, 0.0, 0.62);
    }

    var normal = normalize(base_n + bevel_vec + gentle_wave + imp_n);
    if (dot(normal, view) < 0.08) {
        normal = normalize(mix(base_n, normal, 0.35));
    }
    let ndv = clamp(dot(normal, view), 0.0, 1.0);

    // Physical Fresnel for glass (~4.5% at normal incidence, silky sheen at grazing angles).
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - ndv, 4.2), f0, 0.76) * glass_mask;

    // Smooth optical screen-space refraction through the leaded / industrial glass panes.
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let refr_dir = refract(-view, normal, 1.0 / ior);
    let bend = refr_dir + view;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let dist_scale = clamp((0.11 + 0.04 * imp) / clamp(dist * 0.08, 0.50, 3.5), 0.010, 0.095);
    let offset = bend_screen * dist_scale * glass_mask;
    let disp = 0.06 + 0.08 * imp;
    let uv_r = clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));
    var refracted_bg = vec3<f32>(
        textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0).r,
        textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0).g,
        textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0).b,
    );
    // Selective 2-tap condensation frost blur ONLY in dirty/steamed patches on imperfect tubes
    if (grime > 0.22) {
        let blur_r = pass_data.screen.zw * (2.6 * grime);
        let b1 = textureSampleLevel(scene_bg, linear_clamp, clamp(uv_g + vec2<f32>(blur_r.x, blur_r.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
        let b2 = textureSampleLevel(scene_bg, linear_clamp, clamp(uv_g - vec2<f32>(blur_r.x, blur_r.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
        refracted_bg = mix(refracted_bg, (refracted_bg + b1 + b2) * (1.0 / 3.0), clamp((grime - 0.22) * 1.8, 0.0, 0.72));
    }

    // Rich stained-glass colour filtering & backlit glow.
    // Over dark interior ceilings/walls, colored stained glass keeps its warm luminous
    // body instead of turning muddy; over bright sky/rooms, refracted light pours through.
    let stained_hue = rgb_tex / max(max_c, 0.08);
    let stained_tint = mix(vec3<f32>(1.0), stained_hue, clamp(chroma * 1.25 + 0.16, 0.14, 0.84));
    let bevel_slope = clamp(length(vec2<f32>(dh_du, dh_dv)) * 1.4, 0.0, 1.0);
    let bevel_relief = clamp(1.0 + (dh_dv * 0.14 - abs(dh_du) * 0.05) * glass_mask, 0.88, 1.14);

    let bg_luma = dot(refracted_bg, vec3<f32>(0.299, 0.587, 0.114));
    let is_stained = smoothstep(0.08, 0.28, chroma);
    let clear_tube = smoothstep(0.45, 0.90, imp) * (1.0 - is_stained);
    let bg_trans_factor = mix(1.0, smoothstep(0.03, 0.36, bg_luma) * 0.82 + 0.18, is_stained);

    let transmitted = refracted_bg * stained_tint * bevel_relief;
    let lit_surface = rgb_tex * max(in.color.rgb, vec3<f32>(0.54)) * bevel_relief;
    let backlit = rgb_tex * stained_tint * smoothstep(0.14, 0.85, luma) * 0.32 * glass_mask * (1.0 - clear_tube);
    let base_tw = clamp(base_transparency * (0.68 + 0.32 * ndv) * (1.0 - fresnel * 0.45) * bg_trans_factor, 0.0, 0.84);
    let tube_tw = clamp(0.96 * (1.0 - fresnel * 0.45), 0.45, 0.97);
    let trans_weight = mix(base_tw, tube_tw, clear_tube) * glass_mask;
    let body_tint_mix = mix(0.34, 0.01, clear_tube);
    let glass_body = mix(lit_surface + backlit, transmitted + lit_surface * body_tint_mix, trans_weight);

    // Azimuth-symmetric glossy Fresnel reflection + gentle view-aligned bevel sheen.
    let refl = reflect(-view, normal);
    let sky_base = mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5);
    // Keep clear industrial tube reflections moody & deep so dark shafts never turn milky grey.
    let raw_env = glass_env(refl, sky_base) * mix(vec3<f32>(1.0), stained_tint, 0.30);
    let env_refl = mix(raw_env, raw_env * vec3<f32>(0.26, 0.34, 0.36), clear_tube);

    let top_light = normalize(vec3<f32>(view.x, view.y, max(view.z, 0.0) + 0.85));
    let h_top = normalize(top_light + view);
    let soft_sheen = pow(max(dot(normal, h_top), 0.0), 28.0) * (0.14 + 0.28 * bevel_slope)
                   + pow(max(dot(normal, h_top), 0.0), 8.0) * 0.06;
    let sheen_color = mix(vec3<f32>(0.94, 0.96, 1.0), stained_hue, 0.32);

    // Sleek, razor-sharp curved-glass flank reflection streaks (warm furnace on one curve,
    // cool factory skylight on the opposite curve) leaving the middle crystal-clear & transparent.
    var tube_refl = vec3<f32>(0.0);
    if (clear_tube > 0.01) {
        let cam_right_l = normalize(view + pass_data.view_right.xyz * 0.72 + pass_data.view_up.xyz * 0.22);
        let cam_left_l = normalize(view - pass_data.view_right.xyz * 0.78 + pass_data.view_up.xyz * 0.18);
        let h_cr = normalize(cam_right_l + view);
        let h_cl = normalize(cam_left_l + view);
        let right_streak = pow(max(dot(normal, h_cr), 0.0), 220.0) * vec3<f32>(1.0, 0.84, 0.62) * 0.95
                         + pow(max(dot(normal, h_cr), 0.0), 36.0) * vec3<f32>(0.95, 0.72, 0.45) * 0.10;
        let left_streak = pow(max(dot(normal, h_cl), 0.0), 170.0) * vec3<f32>(0.68, 0.94, 1.0) * 0.70
                        + pow(max(dot(normal, h_cl), 0.0), 28.0) * vec3<f32>(0.50, 0.78, 0.88) * 0.08;
        tube_refl = (right_streak + left_streak) * clear_tube * (1.0 - grime * 0.65);
    }

    let imp_glints = vec3<f32>(0.86, 0.96, 0.94) * (bubble_glint * (0.22 + 0.55 * pow(1.0 - ndv, 1.6)) + scratch_glint * (0.14 + 0.55 * pow(1.0 - ndv, 2.2)));
    let spec = sheen_color * soft_sheen * spec_strength * (1.0 - grime * 0.55) * (1.0 - clear_tube * 0.75) * glass_mask + tube_refl + imp_glints;

    // Thick soda-lime borosilicate tube edge tint (deep emerald-teal strictly along curved flanks) + subtle smoky grime
    let soda_rim = vec3<f32>(0.24, 0.68, 0.58) * (pow(1.0 - ndv, mix(2.8, 3.2, clear_tube)) * mix(0.28, 0.44, clear_tube) * imp);
    let grime_lit = vec3<f32>(0.15, 0.17, 0.14) * max(in.color.rgb, vec3<f32>(0.45));
    let dirty_body = mix(glass_body, grime_lit, grime * mix(0.36, 0.24, clear_tube));

    var rgb = mix(dirty_body, env_refl, clamp(fresnel * mix(0.56, 0.52, clear_tube) + 0.03 * glass_mask * (1.0 - clear_tube), 0.0, 0.66)) + spec + soda_rim;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

fn shade_crystal(in: VertexOut, view: vec3<f32>, dist: f32, n_geo: vec3<f32>, n_smooth: vec3<f32>) -> vec4<f32> {
    // Razor-crisp flat facet normal (95% geometric facet plane so every cut facet on
    // our high-poly gemstones refracts & reflects like true polished optical crystal).
    let crease = 1.0 - clamp(dot(n_geo, n_smooth), 0.0, 1.0);
    let bevel = smoothstep(0.055, 0.28, crease);
    let normal = normalize(mix(n_geo, n_smooth, 0.05));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);

    let ior = max(material.crystal.x, 1.05);
    let base_transparency = clamp(material.crystal.y, 0.0, 0.96);
    let dispersion = clamp(material.crystal.z, 0.0, 1.0);
    let spec_strength = material.crystal.w;

    // Extract pure, luminous gemstone chroma from the reflection map + authored texture
    // (citrine gold, ruby crimson, emerald/sapphire green) with zero UV seam artifacts.
    let refl = reflect(-view, normal);
    let env_uv = vec2<f32>(
        dot(refl, pass_data.view_right.xyz) * 0.36 + 0.5,
        -dot(refl, pass_data.view_up.xyz) * 0.36 + 0.5,
    );
    let tex_base = textureSample(tex0, samp0, in.uv0).rgb;
    let tex_env = textureSample(tex0, samp0, clamp(env_uv, vec2<f32>(0.06), vec2<f32>(0.94))).rgb;
    let raw_jewel = mix(tex_env, tex_base, 0.45);
    let raw_luma = dot(raw_jewel, vec3<f32>(0.299, 0.587, 0.114));
    let vivid = clamp(mix(vec3<f32>(raw_luma), raw_jewel, 1.50), vec3<f32>(0.02), vec3<f32>(1.6));
    let max_v = max(vivid.r, max(vivid.g, vivid.b));
    let jewel_hue = clamp(vivid / max(max_v, 0.08), vec3<f32>(0.04), vec3<f32>(1.0));

    // Optical Beer-Lambert crystal absorption: ultra-clear glass transparency straight
    // through facing facets so refracted walls, stairs & dispersion pop cleanly, while
    // steep angled bevels & deep pavilion facets build rich pigeon-blood/emerald/citrine depth.
    let sigma = (vec3<f32>(1.0) - jewel_hue) * 1.65 + vec3<f32>(0.02);

    // Physical Fresnel from high gemstone IOR (ultra-clear center, glossy grazing facets)
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - ndv, 4.8), f0, 0.90);

    // Refract view ray into the crystal body
    let refr_dir = refract(-view, normal, 1.0 / ior);

    // Analytical 3D internal back-pavilion facets (gives subtle real-gem internal
    // lensing & sparkling TIR fire flashes without clouding the transparent glass).
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_geo.z) > 0.92);
    let t_axis = normalize(cross(ref_up, n_geo));
    let b_axis = normalize(cross(n_geo, t_axis));
    let r_local = normalize(vec3<f32>(
        dot(refr_dir, t_axis) + (in.uv0.x - 0.5) * 0.44,
        dot(refr_dir, b_axis) + (in.uv0.y - 0.5) * 0.44,
        dot(refr_dir, n_geo) - 0.30,
    ));

    var best_dot = -2.0;
    var second_dot = -2.0;
    var best_n = vec3<f32>(0.0, 0.0, -1.0);
    var best_id = 0.0;

    for (var i = 0; i < 8; i = i + 1) {
        let ang = f32(i) * 0.78539816 + 0.38;
        let tilt = select(0.74, 0.52, (i & 1) == 0);
        let z_comp = -sqrt(max(1.0 - tilt * tilt, 0.05));
        let pn = vec3<f32>(cos(ang) * tilt, sin(ang) * tilt, z_comp);
        let d_val = dot(r_local, pn);
        if (d_val > best_dot) {
            second_dot = best_dot;
            best_dot = d_val;
            best_n = pn;
            best_id = f32(i);
        } else if (d_val > second_dot) {
            second_dot = d_val;
        }
    }
    let culet_d = dot(r_local, vec3<f32>(0.0, 0.0, -1.0)) * 0.92;
    if (culet_d > best_dot) {
        second_dot = best_dot;
        best_dot = culet_d;
        best_n = vec3<f32>(0.0, 0.0, -1.0);
        best_id = 8.0;
    } else if (culet_d > second_dot) {
        second_dot = culet_d;
    }

    let n_back_world = normalize(t_axis * best_n.x + b_axis * best_n.y + n_geo * best_n.z);
    let r_tir = reflect(refr_dir, -n_back_world);
    let inner_crease = 1.0 - smoothstep(0.0, 0.024, best_dot - second_dot);

    // Optical thickness through the gem: crystal-clear straight through facing crown
    // tables, thickening cleanly along beveled step cuts & deep pavilion facets.
    let path_depth = mix(0.26, 1.32, pow(1.0 - ndv, 1.35)) + bevel * 0.14;
    let beer = exp(-sigma * path_depth);

    // High-clarity 5-band spectral screen-space refraction (`R / Y / G / C / B`),
    // driven sharply by each physical cut facet's flat normal so walls, stairs,
    // torches, and characters visibly refract & split across every cut plane.
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let bend = (refr_dir + view) + n_back_world * 0.12;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let angle_boost = 0.78 + 1.05 * pow(1.0 - ndv, 1.20) + 0.45 * bevel;
    let dist_scale = clamp(0.105 / clamp(dist * 0.092, 0.28, 3.6), 0.012, 0.088);
    let offset = bend_screen * dist_scale * angle_boost;
    let disp = dispersion * (0.34 + 0.62 * pow(1.0 - ndv, 1.15) + 0.48 * bevel);

    let uv_r = clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_y = clamp(screen_uv + offset * (1.0 - disp * 0.5), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_c = clamp(screen_uv + offset * (1.0 + disp * 0.5), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));

    let s_r = textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0);
    let s_y = textureSampleLevel(scene_bg, linear_clamp, uv_y, 0.0);
    let s_g = textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0);
    let s_c = textureSampleLevel(scene_bg, linear_clamp, uv_c, 0.0);
    let s_b = textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0);
    let refracted_bg = vec3<f32>(
        s_r.r * 0.55 + s_y.r * 0.45,
        s_y.g * 0.30 + s_g.g * 0.40 + s_c.g * 0.30,
        s_c.b * 0.45 + s_b.b * 0.55,
    );
    let bg_luma = dot(refracted_bg, vec3<f32>(0.299, 0.587, 0.114));

    // Prismatic internal total-internal-reflection fire (high contrast so it sparks
    // cleanly inside faceted crystals without adding cloudy opacity to the glass)
    let sky_base = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.08, 0.12, 0.20));
    let d_shift = cross(r_tir, normal) * (dispersion * 0.36);
    let raw_int_env = vec3<f32>(
        studio_env(normalize(r_tir - d_shift), sky_base).r,
        studio_env(r_tir, sky_base).g,
        studio_env(normalize(r_tir + d_shift), sky_base).b,
    );
    let internal_env = pow(max(raw_int_env, vec3<f32>(0.0)), vec3<f32>(1.65)) * 1.10;

    let key_dir = normalize(vec3<f32>(0.36, -0.26, 0.90));
    let rim_dir = normalize(vec3<f32>(-0.58, 0.46, 0.67));
    let ndl_key = max(dot(normal, key_dir), 0.0);
    let tir_flash = pow(max(dot(r_tir, key_dir), 0.0), 20.0) * 1.35
        + pow(max(dot(r_tir, rim_dir), 0.0), 16.0) * 0.80;

    // Ultra-clear glass transmission: refracted background contrast shines cleanly
    // through every facet while Beer-Lambert absorption + subtle rim glow preserve
    // unmistakable emerald, ruby, and citrine jewel colour in every lighting condition.
    let facet_step = select(0.78, 1.14, (i32(best_id) & 1) == 0);
    let inner_fire = (internal_env * 0.38 + vec3<f32>(tir_flash) * 0.42) * beer * mix(jewel_hue, vec3<f32>(1.0), 0.48);
    let crease_flash = mix(jewel_hue, vec3<f32>(1.0, 0.99, 0.95), 0.65) * inner_crease * 0.16;
    let vertex_light = max(in.color.rgb, vec3<f32>(0.65));
    let deep_core = jewel_hue * vertex_light * (0.30 + 0.50 * ndl_key) * facet_step;

    let transmitted = refracted_bg * beer
        + jewel_hue * (bg_luma * 0.16 + 0.045) * (0.34 + 0.66 * (1.0 - ndv));
    let trans_weight = clamp(base_transparency * (0.86 + 0.14 * ndv) * (1.0 - fresnel * 0.36), 0.55, 0.94);
    let interior = mix(deep_core * 0.55 + inner_fire * 0.65, transmitted + inner_fire * 0.32, trans_weight)
        + crease_flash;

    // High-contrast clear-coat outer Fresnel reflection (glassy highlights, zero milky veil)
    let raw_outer = studio_env(refl, sky_base);
    let outer_refl = pow(max(raw_outer, vec3<f32>(0.0)), vec3<f32>(1.55)) * 1.12 * mix(vec3<f32>(1.0), jewel_hue, 0.14);

    // Pinpoint HDR diamond specular flashes (tight exponents avoid blowing out flat girdles)
    // + prismatic spectral edge glints along crisp physical cut ridges
    let cam_sparkle_dir = normalize(view + pass_data.view_up.xyz * 0.48 + pass_data.view_right.xyz * 0.30);
    let cam_sparkle_dir2 = normalize(view + pass_data.view_up.xyz * 0.34 - pass_data.view_right.xyz * 0.42);
    let h_key = normalize(key_dir + view);
    let h_cam = normalize(cam_sparkle_dir + view);
    let h_cam2 = normalize(cam_sparkle_dir2 + view);
    let h_rim = normalize(rim_dir + view);
    let spec_pinpoint = pow(max(dot(normal, h_key), 0.0), 420.0) * 2.8
        + pow(max(dot(normal, h_cam), 0.0), 280.0) * 1.45
        + pow(max(dot(normal, h_cam2), 0.0), 220.0) * 0.90
        + pow(max(dot(normal, h_rim), 0.0), 180.0) * 0.85;

    let spectral_phase = dot(refr_dir, pass_data.view_right.xyz) * 8.0
        + dot(normal, pass_data.view_up.xyz) * 5.2
        + (1.0 - ndv) * 6.283;
    let spectral = 0.5 + 0.5 * cos(spectral_phase + vec3<f32>(0.0, 2.094, 4.188));
    let bevel_glint = bevel * (0.14 + 0.46 * pow(max(dot(n_smooth, h_cam), 0.0), 10.0));
    let prism_edge = mix(vec3<f32>(1.0, 0.99, 0.97), spectral, 0.62) * bevel * (0.14 + 0.38 * (1.0 - ndv));
    let spec_color = mix(vec3<f32>(1.0, 0.995, 0.98), jewel_hue, 0.10);
    let specular = spec_color * (spec_pinpoint + bevel_glint) * spec_strength + prism_edge;

    // Keep the flat center super transparent; let steep grazing faces gleam like cut crystal
    let refl_mix = clamp(fresnel * 0.28 + pow(1.0 - ndv, 4.0) * 0.22, 0.02, 0.54);
    var rgb = mix(interior, outer_refl, refl_mix) + specular;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

// Mode 2 (`material.water2.x >= 1.5`) — Iridescent Oil-Film Soap Bubbles:
// - Physical thin-film spectral interference (rainbow cyan/magenta/gold/emerald
//   oil-slick bands swirling across the curved bubble surface with view angle)
// - Curved screen-space lensing with strong chromatic RGB dispersion fringing
// - Ultra-clear glassy center transitioning to a luminous iridescent Fresnel rim
// - Dual crisp sky/studio window specular glints
fn bubble_iridescence(opd_nm: f32) -> vec3<f32> {
    // Physical RGB wavelengths in nanometers (650nm red, 532nm green, 460nm blue)
    let phase = 6.2831853 * opd_nm / vec3<f32>(650.0, 532.0, 460.0);
    let raw = 0.5 + 0.5 * cos(phase);
    // Boost spectral purity so rainbow bands pop like a real soap/oil film
    let luma = dot(raw, vec3<f32>(0.299, 0.587, 0.114));
    return clamp(mix(vec3<f32>(luma), raw, 1.48), vec3<f32>(0.04), vec3<f32>(1.15));
}

fn shade_bubble(in: VertexOut, view: vec3<f32>, dist: f32, n_smooth: vec3<f32>) -> vec4<f32> {
    let t = camera.time.x;
    let normal = n_smooth;
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let is_arcane = material.water2.y > 0.5;

    let ior = max(material.crystal.x, 1.05);
    let irid_strength = clamp(material.crystal.y, 0.0, 2.0);
    let dispersion = clamp(material.crystal.z, 0.0, 1.0);
    let spec_strength = material.crystal.w;

    // Subtle organic swirling soap-film thickness across the sphere surface
    let world_freq = select(1.0, material.water2.z, material.water2.z > 0.001);
    let is_boss_dome = world_freq < 0.5;
    let wp = in.world * world_freq;
    let swirl_speed = select(1.0, 1.65, is_arcane);
    let swirl_a = sin(normal.x * 4.2 + normal.z * 3.1 + t * 1.15 * swirl_speed) * cos(normal.y * 3.7 - t * 0.85 * swirl_speed);
    let swirl_b = sin((normal.x - normal.y) * 6.5 - normal.z * 4.8 + t * 1.65 * swirl_speed) * 0.55;
    let swirl_c = cos(wp.x * 1.3 + wp.y * 1.1 - wp.z * 1.7 + t * 0.95 * swirl_speed) * 0.45;
    // Arcane shields add flowing vertical energy waves across the thin-film thickness
    let arcane_wave = select(0.0, sin(wp.z * 4.6 - t * 4.2 + swirl_a * 2.2) * 70.0, is_arcane);
    let film_nm = 420.0 + (swirl_a * 165.0 + swirl_b * 95.0 + swirl_c * 75.0) + arcane_wave;

    // Real thin-film optical path difference: 2 * n_film * d * cos(theta_t)
    let n_film = 1.38;
    let sin2_t = max(1.0 - ndv * ndv, 0.0) / (n_film * n_film);
    let cos_t = sqrt(max(1.0 - sin2_t, 0.04));
    let opd = 2.0 * n_film * film_nm * cos_t;
    let irid = bubble_iridescence(opd);
    // Secondary higher-order interference shimmer for rich oil-slick bands
    let irid2 = bubble_iridescence(opd * 1.37 + 140.0);
    let oil_film = mix(irid, irid2, 0.35);

    // Physical Fresnel: ultra-clear center, bright glossy iridescent rim
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let rim = pow(1.0 - ndv, 2.75);
    let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - ndv, 3.6), f0, 0.92);

    // Curved spherical screen-space lensing with strong chromatic RGB dispersion
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let refr_dir = refract(-view, normal, 1.0 / ior);
    let bend = refr_dir + view;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let dist_scale = clamp(0.14 / clamp(dist * 0.09, 0.45, 3.6), 0.012, 0.095);
    let lens_offset = bend_screen * dist_scale * (0.65 + 1.15 * rim);
    let disp = dispersion * 0.48;
    let uv_r = clamp(screen_uv + lens_offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + lens_offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + lens_offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let refracted_bg = vec3<f32>(
        textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0).r,
        textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0).g,
        textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0).b,
    );

    // Subtle tint inside the transmitted bubble (lavender-cyan for soap bubbles,
    // luminous mystic violet-rainbow shimmer for Hoodsorcerer arcane shields)
    let sky_base = mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5);
    let refl_dir = reflect(-view, normal);
    let env_refl = studio_env(refl_dir, sky_base);

    // Transmitted background stays crystal-clear glassy in the middle so the
    // lensed world/protected enemy shows through cleanly, building into rich
    // iridescent oil-film rainbow bands toward the smooth round silhouette rim
    let base_tint = select(vec3<f32>(0.94, 0.90, 1.0), vec3<f32>(0.92, 0.84, 1.08), is_arcane);
    let plum_tint = mix(base_tint, oil_film, 0.52);
    let center_tint = mix(vec3<f32>(1.0), plum_tint, 0.14 + 0.40 * rim);
    let transmitted = refracted_bg * center_tint;
    let film_refl = (env_refl * 0.78 + vec3<f32>(0.10, 0.13, 0.18)) * mix(vec3<f32>(0.92, 0.96, 1.0), oil_film * 1.48, clamp(irid_strength * 0.76, 0.0, 1.0));
    let arcane_pulse = select(0.0, (0.5 + 0.5 * sin(wp.z * 6.0 - t * 5.0)) * 0.28, is_arcane);
    let impact_flash = max(in.color.a - 1.0, 0.0);
    let rim_accent = select(vec3<f32>(0.26, 0.14, 0.38) * 0.22, vec3<f32>(0.55, 0.24, 0.92) * (0.42 + arcane_pulse + impact_flash * 1.35), is_arcane);
    let rim_glow = oil_film * pow(1.0 - ndv, 2.55) * (0.62 * irid_strength * (1.0 + impact_flash * 0.95)) + rim_accent * rim;

    // On Reflux's giant 25u boss repel dome, illuminate a crisp shimmering ground-contact
    // perimeter ring where the bubble meets the arena floor (`base_z = in.uv1.x`) so the
    // exact 25u repel boundary is unmistakable from the aerial bombing camera.
    var floor_ring = vec3<f32>(0.0);
    if (is_boss_dome) {
        let dz_floor = abs(in.world.z - in.uv1.x);
        let contact = exp(-dz_floor * dz_floor * 0.38);
        let shimmer = 0.72 + 0.28 * sin(atan2(normal.y, normal.x) * 14.0 - t * 3.8);
        floor_ring = mix(oil_film, vec3<f32>(0.82, 0.62, 1.0), 0.35) * contact * shimmer * (0.95 + impact_flash * 1.65);
    }

    // Dual crisp wet-glass specular glints (tight upper-right key + cool lower-left bounce)
    let key_dir = normalize(view + pass_data.view_up.xyz * 0.62 + pass_data.view_right.xyz * 0.44);
    let fill_dir = normalize(view - pass_data.view_up.xyz * 0.40 - pass_data.view_right.xyz * 0.55);
    let h_key = normalize(key_dir + view);
    let h_fill = normalize(fill_dir + view);
    let spec_sharp = pow(max(dot(normal, h_key), 0.0), 420.0) * 3.4 + pow(max(dot(normal, h_key), 0.0), 72.0) * 0.22;
    let spec_fill = pow(max(dot(normal, h_fill), 0.0), 220.0) * 1.15;
    let spec_col = mix(vec3<f32>(1.0), oil_film, 0.22);
    let specular = spec_col * (spec_sharp + spec_fill) * spec_strength;

    let refl_scale = select(0.68, 0.44, is_boss_dome);
    let impact_sheen = vec3<f32>(0.85, 0.70, 1.0) * (impact_flash * (0.18 + 0.75 * rim));
    var rgb = mix(transmitted, film_refl, clamp(fresnel * refl_scale + 0.04, 0.0, 0.84)) + rim_glow + floor_ring + impact_sheen + specular;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

// Mode 3 (`material.water2.x >= 2.5`) — Reflective Burnished 24k Gold (crowns):
// - Physical conductor Schlick Fresnel (`F0` = rich 24k metallic gold tint)
// - High-contrast golden studio/sky environment reflection blended with live
//   screen-space surrounding room reflection (`scene_bg`)
// - Sculpted crevice AO from layer 1 (`charact/pickup.gf` when present) so carved
//   grooves show warm bronze depth without ever crushing to black
// - Razor-sharp HDR specular glints & beveled crown-tip edge shimmer
fn shade_gold(in: VertexOut, view: vec3<f32>, n_geo: vec3<f32>, n_smooth: vec3<f32>) -> vec4<f32> {
    let t0 = textureSample(tex0, samp0, in.uv0);
    let t1 = textureSample(tex1, samp1, in.uv1);

    let f0 = clamp(material.crystal.rgb, vec3<f32>(0.78, 0.54, 0.14), vec3<f32>(1.0, 0.92, 0.58));
    let spec_strength = material.crystal.w;
    let polish = clamp(material.water2.y, 0.15, 1.0);

    // Blend smooth crown curvature with crisp geometric facet edges for jewel-like crown tips.
    let normal = normalize(mix(n_smooth, n_geo, 0.24));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 4.6);

    // Optional layer-1 crevice occlusion (`charact/pickup.gf` carries AO in alpha with black RGB).
    var crevice_ao = 1.0;
    if (material.params.x > 1u && material.params.y == 3u) {
        let t1_luma = dot(t1.rgb, vec3<f32>(0.299, 0.587, 0.114));
        // If layer 1 is a black AO overlay (`charact/pickup.gf`), keep sculpted warm-bronze depth
        // (`0.56..1.0`); otherwise softly blend painted royal details (gems/trim).
        if (t1_luma < 0.08) {
            crevice_ao = mix(1.0, 0.56, clamp(t1.a, 0.0, 1.0));
        }
    }
    // Subtle micro-variation from the source texture luminance so hammered/engraved gold breathes.
    let tex_luma = dot(t0.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let surface_var = mix(0.88, 1.12, clamp(tex_luma, 0.0, 1.0));

    // High-contrast reflective dome + live screen-space room reflection from `scene_bg`.
    let refl_dir = reflect(-view, normal);
    let sky_base = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.24, 0.26, 0.34));
    let env_studio = studio_env(refl_dir, sky_base);

    // Project reflected ray onto screen plane to pull real room colors (e.g. stained glass in flash_10).
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let refl_screen = vec2<f32>(
        dot(refl_dir, pass_data.view_right.xyz),
        -dot(refl_dir, pass_data.view_up.xyz),
    );
    let ruv = clamp(screen_uv + refl_screen * 0.24, vec2<f32>(0.01), vec2<f32>(0.99));
    let room_refl = textureSampleLevel(scene_bg, linear_clamp, ruv, 0.0).rgb;
    let room_luma = dot(room_refl, vec3<f32>(0.299, 0.587, 0.114));
    let room_w = clamp(polish * 0.42 * smoothstep(0.02, 0.22, room_luma), 0.0, 0.42);
    let env_comb = mix(env_studio, max(room_refl * 1.35, env_studio * 0.65), room_w);

    // Rich metallic gold response: dark burnished amber-bronze shadows right next to gleaming gold bands.
    let light_floor = max(in.color.rgb, vec3<f32>(0.58, 0.54, 0.46));
    let metal_refl = env_comb * fresnel * (0.85 + 0.35 * polish) * surface_var;
    let warm_core = f0 * vec3<f32>(0.42, 0.26, 0.06) * (0.45 + 0.55 * ndv) * light_floor;

    // Multi-lobe HDR golden specular glints + sparkling beveled crown-tip ridges.
    let key_dir = normalize(vec3<f32>(0.36, -0.24, 0.90));
    let cam_glint1 = normalize(view + pass_data.view_up.xyz * 0.48 + pass_data.view_right.xyz * 0.32);
    let cam_glint2 = normalize(view + pass_data.view_up.xyz * 0.26 - pass_data.view_right.xyz * 0.44);
    let h_key = normalize(key_dir + view);
    let h_c1 = normalize(cam_glint1 + view);
    let h_c2 = normalize(cam_glint2 + view);
    let exp_sharp = mix(64.0, 220.0, polish);
    let exp_broad = mix(18.0, 48.0, polish);
    let spec_sharp = pow(max(dot(normal, h_key), 0.0), exp_sharp) * 2.8
        + pow(max(dot(normal, h_c1), 0.0), exp_sharp * 0.75) * 1.9
        + pow(max(dot(normal, h_c2), 0.0), exp_sharp * 0.65) * 1.15;
    let spec_broad = pow(max(dot(normal, h_key), 0.0), exp_broad) * 0.42
        + pow(max(dot(normal, h_c1), 0.0), exp_broad) * 0.28;
    let bevel = smoothstep(0.05, 0.36, 1.0 - clamp(dot(n_geo, n_smooth), 0.0, 1.0));
    let bevel_fire = bevel * (0.28 + 0.65 * pow(max(dot(n_smooth, h_c1), 0.0), 6.0));
    let spec_tint = mix(f0, vec3<f32>(1.0, 0.96, 0.82), 0.55);
    let specular = spec_tint * (spec_sharp + spec_broad + bevel_fire) * spec_strength;

    var rgb = (warm_core + metal_refl) * crevice_ao + specular * (0.65 + 0.35 * crevice_ao);
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

// Blown Optical Glass + Volumetric Sloshing Alchemical Liquid Shader (`material.water2.x >= 3.5`):
// - Preserves opaque bottle trim (leather X-straps, cork stopper, braided rope collar)
//   with tactile PBR matte shading so fittings never turn into glass or liquid.
// - Renders the empty upper vessel as crystal-clear refractive blown optical glass with
//   chromatic dispersion, wall-thickness rim tint, studio reflections, and crisp specular glints.
// - Renders the gravity-aligned sloshing interior liquid with Beer-Lambert depth absorption,
//   swirling animated alchemical plasma currents, internal caustic bounce, multi-octave
//   rising effervescent bubbles, luminous frothy meniscus, and back-face liquid top surface.
fn shade_liquid_glass(in: VertexOut, view: vec3<f32>, dist: f32, n_smooth: vec3<f32>, is_front: bool) -> vec4<f32> {
    let t = camera.time.x;
    let tex_sample = textureSample(tex0, samp0, in.uv0);
    if (tex_sample.a < 0.05) {
        discard;
    }

    // Separate warm tan/ochre opaque fittings (leather X-straps, cork stopper, braided rope
    // on `charact/cagbomb_bottle.gf`) from the glass/liquid body (violet/green/clear).
    let warm_rb = tex_sample.r - tex_sample.b;
    let warm_gb = tex_sample.g - tex_sample.b;
    let trim_mask = smoothstep(0.11, 0.24, warm_rb)
        * smoothstep(0.03, 0.14, warm_gb)
        * smoothstep(0.20, 0.36, tex_sample.r);

    let fill_frac = clamp(material.water2.y, 0.1, 0.95);
    let wobble_mul = material.water2.z;
    let ior = max(material.crystal.w, 1.32);

    // Compute normalized local height (-1 = vessel base, +1 = vessel top) + tilted slosh plane.
    var h_norm: f32;
    var slosh_dz: f32;
    var agitation: f32;
    if (in.liquid.w > 0.5) {
        h_norm = in.liquid.x;
        slosh_dz = in.liquid.y * wobble_mul;
        agitation = clamp(in.liquid.z * wobble_mul, 0.0, 1.35);
    } else {
        h_norm = (1.0 - clamp(in.uv0.y, 0.0, 1.0)) * 2.0 - 1.0;
        slosh_dz = (0.045 * wobble_mul) * sin(t * 2.1 + in.world.x * 1.7 + in.world.y * 1.3);
        agitation = 0.22;
    }
    let fill_line = mix(-0.80, 0.80, fill_frac);
    let ripple = (0.018 + 0.048 * agitation)
        * sin(in.world.x * 11.5 + t * 5.8)
        * cos(in.world.y * 11.5 - t * 4.9);
    let level_diff = (h_norm + slosh_dz + ripple) - fill_line;

    // Liquid colour: explicit `materials.toml` tint, or vivid hue auto-extracted from `tex0`.
    var liq_color = material.crystal.rgb;
    if (dot(liq_color, vec3<f32>(1.0)) < 0.05) {
        let tc = tex_sample.rgb;
        let max_c = max(tc.r, max(tc.g, tc.b));
        let luma = dot(tc, vec3<f32>(0.299, 0.587, 0.114));
        let sat = clamp(mix(vec3<f32>(luma), tc, 1.65), vec3<f32>(0.08), vec3<f32>(1.2));
        liq_color = select(vec3<f32>(0.28, 0.88, 0.96), sat / max(max_c, 0.25), max_c > 0.18);
    }
    let foam_color = select(
        mix(liq_color, vec3<f32>(1.0), 0.72),
        material.wind.rgb,
        dot(material.wind.rgb, vec3<f32>(1.0)) > 0.05,
    );

    // Animated 3D alchemical liquid swirl pattern (reacts to flight/motion agitation).
    let flow_t = t * (1.85 + 2.1 * agitation);
    let sw_p = in.world * 7.5 + vec3<f32>(sin(in.world.y * 4.0 + flow_t), cos(in.world.x * 4.0 - flow_t), -flow_t * 0.65);
    let swirl_a = 0.5 + 0.5 * sin(sw_p.x + sin(sw_p.y * 1.3 + sw_p.z));
    let swirl_b = 0.5 + 0.5 * cos(sw_p.y * 1.4 - sw_p.z * 1.1 + swirl_a * 2.2);
    let swirl = clamp(swirl_a * 0.55 + swirl_b * 0.45, 0.0, 1.0);

    // Back faces render ONLY the glowing interior liquid volume & sloshing top meniscus.
    if (!is_front) {
        if (trim_mask > 0.55 || level_diff > 0.04) {
            discard;
        }
        let ndv_back = clamp(dot(n_smooth, view), 0.0, 1.0);
        let surface_band = smoothstep(-0.24, 0.02, level_diff);
        let top_sheen = pow(1.0 - ndv_back, 2.2) * 0.42;
        let deep_pool = liq_color * (0.58 + 0.38 * swirl);
        let bright_meniscus = mix(liq_color * 1.25, foam_color * 1.35, 0.62 + 0.26 * agitation);
        var top_rgb = mix(deep_pool, bright_meniscus, surface_band * (0.52 + 0.30 * swirl + 0.18 * agitation))
            + foam_color * (top_sheen * surface_band);
        top_rgb = mix(top_rgb, fog_tint(in.world), fog_amount(in.world));
        return vec4<f32>(top_rgb, 1.0);
    }

    let normal = n_smooth;
    let ndv = clamp(dot(normal, view), 0.0, 1.0);
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - ndv, 3.8), f0, 0.90);

    // Screen-space refraction through the curved optical glass wall (stronger bending in liquid).
    let in_liquid = 1.0 - smoothstep(-0.02, 0.03, level_diff);
    let eff_ior = mix(ior, ior + 0.16, in_liquid);
    let refr_dir = refract(-view, normal, 1.0 / eff_ior);
    let bend = refr_dir + view;
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let dist_scale = clamp(0.115 / clamp(dist * 0.10, 0.42, 3.8), 0.010, 0.088);
    let offset = bend_screen * dist_scale * (0.85 + 0.55 * in_liquid);
    let disp = 0.15 + 0.18 * in_liquid;
    let bg_r = textureSampleLevel(scene_bg, linear_clamp, clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).r;
    let bg_g = textureSampleLevel(scene_bg, linear_clamp, clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).g;
    let bg_b = textureSampleLevel(scene_bg, linear_clamp, clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).b;
    let bg = vec3<f32>(bg_r, bg_g, bg_b);

    // High-contrast curved glass reflection dome + glass wall edge tint.
    let sky_base = mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5);
    let refl_dir = reflect(-view, normal);
    let env_refl = mix(glass_env(refl_dir, sky_base), studio_env(refl_dir, sky_base), 0.65);

    // Crystal-clear blown glass upper chamber: clean optical transmission + subtle rim wall tint.
    let glass_wall_tint = mix(vec3<f32>(0.95, 0.98, 1.0), mix(vec3<f32>(1.0), liq_color, 0.28), pow(1.0 - ndv, 2.1));
    let empty_glass = bg * glass_wall_tint;

    // Volumetric alchemical liquid interior: Beer-Lambert depth absorption + swirling luminescence
    // + internal bottom caustic focus + two octaves of rising effervescent fizz micro-bubbles.
    let depth_in_liq = clamp(-level_diff * 0.85 + (1.0 - ndv) * 0.72, 0.06, 1.55);
    let sigma = (vec3<f32>(1.0) - clamp(liq_color, vec3<f32>(0.04), vec3<f32>(1.0))) * 2.35 + vec3<f32>(0.06);
    let beer = exp(-sigma * depth_in_liq);

    // Two octaves of animated rising fizz bubbles drifting upward toward the sloshing meniscus
    let rise_speed = 1.65 + 2.2 * agitation;
    let bp1 = vec3<f32>(in.world.x * 10.5, in.world.y * 10.5, in.world.z * 10.5 - t * rise_speed);
    let bc1 = floor(bp1);
    let bf1 = fract(bp1);
    let bh1 = fract(sin(vec3<f32>(
        dot(bc1, vec3<f32>(127.1, 311.7, 74.7)),
        dot(bc1, vec3<f32>(269.5, 183.3, 246.1)),
        dot(bc1, vec3<f32>(113.5, 271.9, 124.6)),
    )) * 43758.5453);
    let b_present1 = step(0.54 - 0.26 * agitation, fract(bh1.x * 13.7 + bh1.z * 5.3));
    let fizz1 = (1.0 - smoothstep(0.07, 0.22, length(bf1 - (vec3<f32>(0.2) + bh1 * 0.6)))) * b_present1;

    let bp2 = vec3<f32>(in.world.x * 19.0 + 3.1, in.world.y * 19.0 - 1.7, in.world.z * 19.0 - t * rise_speed * 1.45);
    let bc2 = floor(bp2);
    let bf2 = fract(bp2);
    let bh2 = fract(sin(vec3<f32>(
        dot(bc2, vec3<f32>(127.1, 311.7, 74.7)),
        dot(bc2, vec3<f32>(269.5, 183.3, 246.1)),
        dot(bc2, vec3<f32>(113.5, 271.9, 124.6)),
    )) * 43758.5453);
    let b_present2 = step(0.62 - 0.22 * agitation, fract(bh2.y * 17.3 + bh2.x * 7.1));
    let fizz2 = (1.0 - smoothstep(0.06, 0.20, length(bf2 - (vec3<f32>(0.22) + bh2 * 0.56)))) * b_present2;
    let fizz = clamp((fizz1 + fizz2 * 0.72) * in_liquid, 0.0, 1.35);

    // Translucent liquid body: refracted background tinted by Beer-Lambert absorption +
    // swirling bioluminescent alchemical currents + caustic belly glow + sparkling bubbles.
    let belly_caustic = smoothstep(-0.95, -0.15, h_norm) * (1.0 - smoothstep(-0.15, 0.45, h_norm)) * pow(ndv, 1.4);
    let swirl_glow = mix(liq_color * 0.42, mix(liq_color, foam_color, 0.32) * 0.92, swirl);
    let core_glow = swirl_glow * (0.52 + 0.42 * ndv) + foam_color * (belly_caustic * 0.24 * (0.6 + 0.4 * swirl));
    var liquid_body = bg * beer * 0.64 + core_glow + foam_color * (fizz * 1.15);

    // Luminous frothy meniscus ring right along the tilted sloshing liquid plane
    let meniscus_w = 0.062 + 0.052 * agitation;
    let meniscus = exp(-pow(level_diff / meniscus_w, 2.0));
    let meniscus_froth = 0.74 + 0.26 * sin(in.world.x * 28.0 + in.world.y * 24.0 + t * 6.5);
    liquid_body = mix(liquid_body, foam_color * (1.42 + 0.40 * agitation), clamp(meniscus * meniscus_froth * 0.92, 0.0, 0.96));

    var body = mix(empty_glass, liquid_body, in_liquid);

    // Curved optical glass Fresnel reflection + razor-sharp dual-lobe HDR specular highlights
    let key_dir = normalize(vec3<f32>(0.36, -0.24, 0.90));
    let cam_glint1 = normalize(view + pass_data.view_up.xyz * 0.50 + pass_data.view_right.xyz * 0.36);
    let cam_glint2 = normalize(view - pass_data.view_up.xyz * 0.28 - pass_data.view_right.xyz * 0.54);
    let spec_sharp = pow(max(dot(normal, normalize(key_dir + view)), 0.0), 260.0) * 3.4
        + pow(max(dot(normal, normalize(cam_glint1 + view)), 0.0), 160.0) * 1.85
        + pow(max(dot(normal, normalize(cam_glint2 + view)), 0.0), 96.0) * 0.95;
    let spec_broad = pow(max(dot(normal, normalize(cam_glint1 + view)), 0.0), 28.0) * 0.18;
    let spec = vec3<f32>(0.97, 0.99, 1.0) * (spec_sharp + spec_broad);

    // Delicate refractive glass rim glow (clear cyan-white on empty top, vibrant potion hue on liquid)
    let rim_col = mix(vec3<f32>(0.78, 0.92, 1.0) * 0.22, liq_color * 0.52, in_liquid);
    let glass_rgb = mix(body, env_refl, clamp(fresnel * 0.68 + 0.04, 0.0, 0.80))
        + spec
        + rim_col * pow(1.0 - ndv, 2.75);

    // Opaque bottle fittings (leather X-straps, cork stopper, braided rope) get crisp matte PBR shading.
    let ndl_trim = max(dot(normal, key_dir), 0.0);
    let wrap_trim = clamp(dot(normal, key_dir) * 0.45 + 0.55, 0.28, 1.0);
    let trim_sheen = pow(max(dot(normal, normalize(cam_glint1 + view)), 0.0), 18.0) * 0.14;
    let trim_rgb = tex_sample.rgb * max(in.color.rgb, vec3<f32>(0.55)) * (0.48 + 0.68 * wrap_trim + 0.22 * ndl_trim)
        + vec3<f32>(1.0, 0.92, 0.80) * trim_sheen;

    var rgb = mix(glass_rgb, trim_rgb, trim_mask);
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

// Clear Optical Crystal Glass Shader (`material.water2.x >= 4.5`):
// Ultra-clear, diamond-grade smooth optical glass for `Flash_30`'s mirror-puzzle
// platforms: razor-crisp planar & chamfered glass faces, water-white optical
// clarity straight through the slab, high-IOR refraction of `scene_bg`, rich
// 5-band prismatic spectral dispersion along angled rims & chamfers, and sharp
// specular edge glints without any milky/frosted reflection veil.
fn shade_diamond_glass(in: VertexOut, view: vec3<f32>, dist: f32, n_geo: vec3<f32>, n_smooth: vec3<f32>) -> vec4<f32> {
    let ior = max(material.crystal.x, 2.25);
    let dispersion = clamp(material.crystal.z, 0.35, 1.0);
    let spec_strength = material.crystal.w;

    // Preserve the crisp flat top and sharp chamfered octagonal sides of the real
    // 3D platform geometry (avoiding pillowy blurred smooth normals that look frosted).
    let crease = 1.0 - clamp(dot(n_geo, n_smooth), 0.0, 1.0);
    let edge_line = smoothstep(0.14, 0.48, crease);
    let normal = normalize(mix(n_geo, n_smooth, 0.16));
    let ndv = clamp(dot(normal, view), 0.0, 1.0);

    // Physical optical Fresnel: nearly invisible straight through the broad glass top,
    // crisp mirror reflection jumping cleanly on steep grazing side faces.
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - ndv, 4.8), f0, 0.94);

    // True high-IOR refraction vector + strong crisp 5-band spectral dispersion
    let refr_dir = refract(-view, normal, 1.0 / ior);
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let bend = refr_dir + view;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    // Gentle, distortion-free lens shift on flat top; bold prismatic bend on angled chamfers/sides
    let angle_weight = 0.42 + 1.15 * pow(1.0 - ndv, 1.35) + edge_line * 0.55;
    let dist_scale = clamp(0.072 / clamp(dist * 0.085, 0.35, 3.4), 0.008, 0.058);
    let offset = bend_screen * dist_scale * angle_weight;

    // 5-band spectral sampling (R / Y / G / C / B) summing to neutral white on uniform bg,
    // producing razor-clean optical diamond dispersion rainbows across edges and details behind.
    let disp = dispersion * (0.20 + 0.52 * pow(1.0 - ndv, 1.25) + 0.42 * edge_line);
    let uv_r = clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_y = clamp(screen_uv + offset * (1.0 - disp * 0.5), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_c = clamp(screen_uv + offset * (1.0 + disp * 0.5), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));

    let s_r = textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0);
    let s_y = textureSampleLevel(scene_bg, linear_clamp, uv_y, 0.0);
    let s_g = textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0);
    let s_c = textureSampleLevel(scene_bg, linear_clamp, uv_c, 0.0);
    let s_b = textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0);
    let refracted_bg = vec3<f32>(
        s_r.r * 0.55 + s_y.r * 0.45,
        s_y.g * 0.30 + s_g.g * 0.40 + s_c.g * 0.30,
        s_c.b * 0.45 + s_b.b * 0.55,
    );

    // High-contrast crisp optical reflection (dark shadow troughs + razor bright highlights,
    // never a cloudy grey veil over the clear center of the glass)
    let refl = reflect(-view, normal);
    let sky_base = max(mix(camera.background.rgb, camera.fog_color.rgb, camera.fog_color.a * 0.5), vec3<f32>(0.08, 0.14, 0.24));
    let d_shift = cross(refl, normal) * (dispersion * 0.30);
    let env_raw = vec3<f32>(
        studio_env(normalize(refl - d_shift), sky_base).r,
        studio_env(refl, sky_base).g,
        studio_env(normalize(refl + d_shift), sky_base).b,
    );
    // Keep only crisp bright specular bands of the environment reflection, not flat ambient grey
    let prism_refl = pow(max(env_raw, vec3<f32>(0.0)), vec3<f32>(1.65)) * 1.15;

    // Razor-sharp optical crystal specular glints + delicate spectral dispersion along true chamfers
    let key_dir = normalize(vec3<f32>(0.34, -0.26, 0.90));
    let h_key = normalize(key_dir + view);
    let h_cam = normalize(normalize(view + pass_data.view_up.xyz * 0.44 + pass_data.view_right.xyz * 0.24) + view);
    let spec_pin = pow(max(dot(normal, h_key), 0.0), 480.0) * 3.4
                 + pow(max(dot(normal, h_cam), 0.0), 320.0) * 1.9
                 + pow(max(dot(normal, h_key), 0.0), 96.0) * 0.10;

    let spectral_phase = dot(refr_dir, pass_data.view_right.xyz) * 7.0 + dot(normal, pass_data.view_up.xyz) * 4.5 + (1.0 - ndv) * 6.28;
    let spectral = 0.5 + 0.5 * cos(spectral_phase + vec3<f32>(0.0, 2.094, 4.188));
    let grazing_rim = pow(1.0 - ndv, 3.8);
    // Crisp prismatic rim outline & thin optical edge gleam (zero fuzzy cloudiness)
    let edge_prism = mix(vec3<f32>(0.92, 0.97, 1.0), spectral, 0.62) * (grazing_rim * 0.42 + edge_line * (0.14 + 0.24 * (1.0 - ndv)));

    // Ultra-clear glass body: 92-96% pure refracted background in center, crisp specular & dispersion on edges
    let clear_body = refracted_bg * mix(vec3<f32>(1.0), vec3<f32>(0.94, 0.98, 1.02), pow(1.0 - ndv, 2.8));
    let refl_mix = clamp(fresnel * 0.14 + grazing_rim * 0.36, 0.02, 0.54);
    var rgb = mix(clear_body, prism_refl, refl_mix);
    rgb += edge_prism + vec3<f32>(0.99, 0.995, 1.0) * spec_pin * spec_strength;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world));
    return vec4<f32>(rgb, 1.0);
}

// Mode 6 (`material.water2.x >= 5.5 && < 6.5`) — Expanding 3D Refractive Blast Shockwave:
// - Strong radial screen-space optical blast lensing + chromatic RGB dispersion along
//   the expanding spherical Mach shell (`scene_bg` refracts arena, snipers, Reflux & fireballs)
// - Animated thermal-wake turbulence & secondary trailing pressure ripple
// - Blazing incandescent HDR shock crest + scorching ground-contact Mach ring (triggers bloom)
// - Dissolves seamlessly into pure unrefracted `scene_bg` as `in.color.a -> 0`
fn shade_shockwave(in: VertexOut, view: vec3<f32>, dist: f32, n_smooth: vec3<f32>) -> vec4<f32> {
    let t = camera.time.x;
    let prog = clamp(in.uv0.x, 0.0, 1.0);
    let fade = clamp(in.color.a, 0.0, 1.0);
    let tint = in.color.rgb;
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let raw_bg = textureSampleLevel(scene_bg, linear_clamp, screen_uv, 0.0).rgb;
    if (fade <= 0.002) {
        return vec4<f32>(raw_bg, 1.0);
    }

    let ndv = clamp(dot(n_smooth, view), 0.0, 1.0);
    let crest = pow(1.0 - ndv, 1.85);
    let razor = pow(1.0 - ndv, 4.2);
    // Secondary concentric pressure harmonic racing behind the primary shock front
    let ripple_wave = 0.5 + 0.5 * sin(ndv * 16.0 - prog * 18.0 + sin(in.world.x * 0.35 + in.world.y * 0.35) * 1.4);
    let turb_a = sin(in.world.x * 0.65 - in.world.y * 0.55 + t * 11.0);
    let turb_b = cos(in.world.y * 0.70 + in.world.z * 0.85 - t * 9.5);

    // Screen-space radial blast-wave lensing: strong clear-air pressure refraction
    // with subtle chromatic edge dispersion so the scene visibly warps through the wave.
    let refr_dir = refract(-view, n_smooth, 1.0 / 1.56);
    let bend = refr_dir + view;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let turb_offset = vec2<f32>(turb_a, turb_b) * (0.0062 * (1.0 - prog * 0.45));
    let strength = max(material.crystal.x, 0.5) * fade;
    let dist_scale = clamp(0.34 / clamp(dist * 0.055, 0.45, 4.0), 0.028, 0.175);
    let wave_profile = (0.45 + 2.35 * crest + 0.55 * ripple_wave * (1.0 - crest)) * strength;
    let offset = bend_screen * dist_scale * wave_profile + turb_offset * strength;
    let disp = clamp(material.crystal.y, 0.08, 1.0) * (0.32 + 0.68 * crest);

    let uv_r = clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let refracted_bg = vec3<f32>(
        textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0).r,
        textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0).g,
        textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0).b,
    );

    // Subtle Mach stem condensation ring along the detonation plane (`base_z = in.uv1.x`)
    let dz_floor = abs(in.world.z - in.uv1.x);
    let ground_stem = exp(-dz_floor * dz_floor * 0.48) * (0.45 + 0.45 * (1.0 - prog));

    // Mostly clear, high-transparency pressure rim with only a delicate desaturated glint
    let hot_core = mix(vec3<f32>(1.0, 0.99, 0.96), tint, 0.14);
    let prism_fringe = bubble_iridescence(520.0 + (1.0 - ndv) * 440.0 + turb_a * 80.0);
    let flash_boost = 1.0 + 0.55 * pow(1.0 - prog, 2.2);
    let crest_glow = (tint * (crest * 0.18 + ripple_wave * 0.06 * (1.0 - prog))
        + hot_core * (razor * 0.62 + ground_stem * 0.24)
        + prism_fringe * (razor * 0.16)) * fade * flash_boost;

    let lens_mask = clamp(fade * (0.28 + 0.72 * pow(1.0 - ndv, 1.35) + ground_stem * 0.25), 0.0, 1.0);
    let body = refracted_bg * mix(vec3<f32>(1.0), mix(vec3<f32>(1.0), tint, 0.07), crest * fade);
    var rgb = mix(raw_bg, body, lens_mask) + crest_glow;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world) * lens_mask * 0.35);
    return vec4<f32>(rgb, 1.0);
}

// Helper: crisp 2D hexagonal forcefield grid returning `x = distance to nearest hex edge`,
// `y = cell hash (0..1)` for arcane magic-wall shielding.
fn hex_wall(p: vec2<f32>) -> vec2<f32> {
    let s = vec2<f32>(1.0, 1.7320508);
    let h = s * 0.5;
    let a = p - s * floor(p / s) - h;
    let b = (p - h) - s * floor((p - h) / s) - h;
    let gv = select(b, a, dot(a, a) < dot(b, b));
    let id = p - gv;
    let ag = abs(gv);
    let edge = 0.5 - max(dot(ag, normalize(s)), ag.x);
    let hash = fract(sin(dot(floor(id * 2.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    return vec2<f32>(max(edge, 0.0), hash);
}

// Mode 7 (`material.water2.x >= 6.5`) — Reflux's Multi-Color Glowing Arcane Magic-Wall Shield:
// Replaces the flat low-res concentric ring shields (`charact/shield.gf` in `Tower_40`,
// `charact/shield_l15.gf` in `lept_15`, `sfx/shlid.gf` in `knaar_*`) and golden barrier
// curtains (`knagrott/kna_bouclier.gf`) with a refractive hexagonal magic wall, distinct
// vivid HDR colors per concentric ring, sharpened incandescent Leptys runes, and bloom glow.
fn shade_rune_shield(in: VertexOut, view: vec3<f32>, dist: f32, n_smooth: vec3<f32>) -> vec4<f32> {
    let t = camera.time.x;
    let screen_uv = in.clip.xy * pass_data.screen.zw;
    let raw_bg = textureSampleLevel(scene_bg, linear_clamp, screen_uv, 0.0).rgb;
    let ndv = clamp(dot(n_smooth, view), 0.0, 1.0);
    let is_curtain = material.water2.y > 0.5;

    // Distinct HDR color palette per ring (0=Violet core, 1=Cyan inner, 2=Magenta mid, 3=Gold outer)
    var ring_id = 0;
    var r_norm = 0.5;
    var angle = in.uv0.x * 6.2831853;
    var disc_mask = 1.0;

    if (is_curtain) {
        ring_id = 3;
        r_norm = clamp(in.uv0.y, 0.0, 1.0);
        // `kna_bouclier.gf` has a pitch-black top (`uv0.y = 0`) and blazing golden floor anchor (`uv0.y = 1`).
        disc_mask = smoothstep(0.04, 0.32, in.uv0.y);
    } else if (material.water2.z < 0.5 && in.uv1.y >= -0.25) {
        // Bone-tagged 4-ring Reflux shield (`charact/shield.gf` & `charact/shield_l15.gf`):
        // uv1.x = ring index (0..3), uv1.y = normalized radial coordinate (0..1) across the ring.
        ring_id = clamp(i32(round(in.uv1.x)), 0, 3);
        r_norm = clamp(in.uv1.y, 0.0, 1.0);
    } else {
        // Flat radial mandala quad (`sfx/shlid.gf` in `knaar_*`)
        let c = in.uv0 - vec2<f32>(0.5, 0.5);
        let rad = length(c);
        angle = atan2(c.y, c.x);
        if (rad < 0.145) {
            ring_id = 0;
            r_norm = clamp(rad / 0.145, 0.0, 1.0);
        } else if (rad < 0.245) {
            ring_id = 1;
            r_norm = clamp((rad - 0.145) / 0.10, 0.0, 1.0);
        } else if (rad < 0.355) {
            ring_id = 2;
            r_norm = clamp((rad - 0.245) / 0.11, 0.0, 1.0);
        } else {
            ring_id = 3;
            r_norm = clamp((rad - 0.355) / 0.125, 0.0, 1.0);
        }
        disc_mask = 1.0 - smoothstep(0.45, 0.50, rad);
    }

    var primary_col = vec3<f32>(0.78, 0.30, 1.0);   // Ring 0: Electric Leptys Amethyst-Violet
    var hot_col = vec3<f32>(0.96, 0.84, 1.0);
    var spin_dir = 1.0;
    if (ring_id == 1) {
        primary_col = vec3<f32>(0.10, 0.92, 1.0);   // Ring 1: Luminous Arcane Cyan-Turquoise
        hot_col = vec3<f32>(0.80, 1.0, 1.0);
        spin_dir = -1.0;
    } else if (ring_id == 2) {
        primary_col = vec3<f32>(1.0, 0.24, 0.78);   // Ring 2: Vibrant Plasma Magenta-Rose
        hot_col = vec3<f32>(1.0, 0.82, 0.96);
        spin_dir = 1.0;
    } else if (ring_id == 3) {
        primary_col = vec3<f32>(1.0, 0.68, 0.12);   // Ring 3: Radiant Solar Gold-Amber
        hot_col = vec3<f32>(1.0, 0.96, 0.74);
        spin_dir = -1.0;
    }

    // 1. Shimmering hexagonal magic-wall lattice + animated energy wave
    let wall_uv = select(
        vec2<f32>(angle * (1.8 + f32(ring_id) * 1.15), r_norm * 3.4),
        in.world.xy * 0.55 + vec2<f32>(in.world.z * 0.65, -t * 0.8),
        is_curtain,
    );
    let hex = hex_wall(wall_uv * 2.1 + vec2<f32>(t * 0.45 * spin_dir, -t * 0.35));
    let hex_line = 1.0 - smoothstep(0.015, 0.085, hex.x);
    let cell_pulse = 0.5 + 0.5 * sin(hex.y * 6.283 + t * 4.2 - f32(ring_id) * 1.4);
    let sweep = pow(0.5 + 0.5 * sin(r_norm * 6.283 - t * 4.5 + f32(ring_id) * 1.57), 3.0);

    // 2. Optical screen-space magic-wall refraction (warps Reflux & arena behind shield!)
    let refr_dir = refract(-view, n_smooth, 1.0 / 1.24);
    let bend = refr_dir + view;
    let bend_screen = vec2<f32>(
        dot(bend, pass_data.view_right.xyz),
        -dot(bend, pass_data.view_up.xyz),
    );
    let hex_ripple = vec2<f32>(
        sin(wall_uv.x * 3.0 + t * 3.2),
        cos(wall_uv.y * 3.5 - t * 2.8),
    ) * (0.0045 + 0.0055 * hex_line);
    let dist_scale = clamp(0.085 / clamp(dist * 0.08, 0.45, 3.6), 0.008, 0.048);
    let offset = (bend_screen * dist_scale + hex_ripple) * disc_mask;
    let disp = 0.42;
    let uv_r = clamp(screen_uv + offset * (1.0 - disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_g = clamp(screen_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let uv_b = clamp(screen_uv + offset * (1.0 + disp), vec2<f32>(0.002), vec2<f32>(0.998));
    let refracted_bg = vec3<f32>(
        textureSampleLevel(scene_bg, linear_clamp, uv_r, 0.0).r,
        textureSampleLevel(scene_bg, linear_clamp, uv_g, 0.0).g,
        textureSampleLevel(scene_bg, linear_clamp, uv_b, 0.0).b,
    );

    // 3. Sharpened incandescent ancient Leptys runes from the authored texture
    let tex_rgb = textureSample(tex0, samp0, in.uv0).rgb;
    let tex_luma = max(tex_rgb.r, max(tex_rgb.g, tex_rgb.b));
    let glyph_core = smoothstep(0.32, 0.64, tex_luma);
    let glyph_halo = smoothstep(0.14, 0.46, tex_luma);

    // 4. Razor-crisp procedural double-filigree ring rims + orbiting energy nodes + core star
    var border_glow = 0.0;
    var node_spark = 0.0;
    var core_sigil = 0.0;
    if (!is_curtain) {
        let outer_edge = exp(-pow((r_norm - 0.94) * 18.0, 2.0));
        let inner_edge = select(exp(-pow((r_norm - 0.06) * 18.0, 2.0)), 0.0, ring_id == 0);
        let mid_track = exp(-pow((r_norm - 0.84) * 26.0, 2.0)) * 0.45;
        border_glow = (outer_edge + inner_edge + mid_track);

        // Orbiting radiant rune pips chasing around each ring
        let pips = 6.0 + f32(ring_id) * 4.0;
        let orb_wave = pow(max(0.5 + 0.5 * cos(angle * pips + t * 3.8 * spin_dir), 0.0), 10.0);
        node_spark = orb_wave * (outer_edge + inner_edge * 0.7) * 1.45;

        // Center medallion (Ring 0): glowing 8-point arcane Leptys star & bright heart
        if (ring_id == 0) {
            let star_rays = pow(max(0.5 + 0.5 * cos(angle * 8.0 - t * 2.2), 0.0), 6.0);
            let center_dot = exp(-r_norm * r_norm * 9.5);
            let inner_circle = exp(-pow((r_norm - 0.56) * 15.0, 2.0));
            core_sigil = center_dot * 1.4 + star_rays * smoothstep(0.85, 0.15, r_norm) * 0.95 + inner_circle * 0.85;
        }
    } else {
        let v_stream = pow(max(0.5 + 0.5 * sin(in.world.x * 2.4 + in.world.y * 2.4 + sin(in.world.z * 1.2 - t * 3.0) * 1.5), 0.0), 4.0);
        border_glow = v_stream * 0.75 + exp(-pow((1.0 - r_norm - 0.08) * 10.0, 2.0)) * 1.1;
    }

    // Iridescent Fresnel magic-wall sheen + gentle feather at outermost edge
    let fresnel = pow(1.0 - ndv, 2.2);
    let irid = bubble_iridescence(460.0 + (1.0 - ndv) * 320.0 + f32(ring_id) * 110.0 + t * 45.0);
    let edge_feather = select(1.0, 1.0 - smoothstep(0.94, 1.0, r_norm) * 0.65, !is_curtain && ring_id == 3);
    let mask = disc_mask * edge_feather * clamp(in.color.a, 0.0, 1.0);

    // Translucent tinted refractive magic wall pane
    let wall_tint = mix(vec3<f32>(1.0), mix(primary_col, irid, 0.35), 0.24 + 0.28 * fresnel + 0.16 * cell_pulse);
    let wall_body = refracted_bg * wall_tint;

    // Layered HDR glowing energy: hex lattice + sharpened glowing runes + filigree borders + sparks
    let hex_glow = mix(primary_col, irid, 0.30) * (hex_line * (0.48 + 0.65 * cell_pulse) + sweep * 0.32);
    let rune_glow = primary_col * (glyph_halo * 1.15) + hot_col * (glyph_core * 1.85);
    let rim_glow = primary_col * (border_glow * 1.35 + fresnel * 0.65) + hot_col * (border_glow * 0.95 + node_spark * 1.55 + core_sigil * 1.45);
    let total_glow = (hex_glow + rune_glow + rim_glow) * mask;

    var rgb = mix(raw_bg, wall_body, mask * (0.58 + 0.32 * fresnel)) + total_glow;
    rgb = mix(rgb, fog_tint(in.world), fog_amount(in.world) * mask);
    return vec4<f32>(rgb, 1.0);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let to_eye = camera.eye.xyz - in.world;
    let dist = max(length(to_eye), 0.001);
    let view = to_eye / dist;

    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    var n_geo = normalize(cross(dpx, dpy));
    if (dot(n_geo, view) < 0.0) {
        n_geo = -n_geo;
    }
    var n_smooth = n_geo;
    if (dot(in.normal, in.normal) > 1e-6) {
        n_smooth = normalize(in.normal);
        if (dot(n_smooth, view) < 0.0) {
            n_smooth = -n_smooth;
        }
    }

    if (material.water2.x >= 6.5) {
        return shade_rune_shield(in, view, dist, n_smooth);
    }
    if (material.water2.x >= 5.5) {
        return shade_shockwave(in, view, dist, n_smooth);
    }
    if (material.water2.x >= 4.5) {
        return shade_diamond_glass(in, view, dist, n_geo, n_smooth);
    }
    if (material.water2.x >= 3.5) {
        return shade_liquid_glass(in, view, dist, n_smooth, is_front);
    }
    if (material.water2.x >= 2.5) {
        return shade_gold(in, view, n_geo, n_smooth);
    }
    if (material.water2.x >= 1.5) {
        return shade_bubble(in, view, dist, n_smooth);
    }
    if (material.water2.x >= 0.5) {
        return shade_glass(in, view, dist, n_smooth);
    }
    return shade_crystal(in, view, dist, n_geo, n_smooth);
}
