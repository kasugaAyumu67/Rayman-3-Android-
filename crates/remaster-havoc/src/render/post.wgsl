// HDR post-processing:
// 1. `fs_bright`: soft-knee linear-space bright extraction with 4-tap Karis average
//    (eliminates specular/glow fireflies) into half-res mip 0.
// 2. `fs_down`: 13-tap Jimenez progressive downsample through the bloom mip chain.
// 3. `fs_up`: 9-tap tent-filter upsample accumulated additively up the mip chain.
// 4. `fs_tonemap`: screen-space rising thermal heat haze (zero cost when no
//    nearby heat emitters), optional 12-tap Golden-Angle Vogel-disk depth-aware
//    bokeh DoF (zero cost in normal gameplay), multi-scale linear bloom, ACES
//    filmic tone mapping, gentle vibrance, subtle vignette, and gamma encoding.

struct PostUniform {
    // xy: source texture texel size (1/w, 1/h), z: bloom radius / strength,
    // w: 0 = classic gamma HDR, 1 = modern gamma HDR, 2 = modern already-linear HDR (DLSS)
    params: vec4<f32>,
};

struct TonemapExtras {
    inv_view_proj: mat4x4<f32>,
    // xyz = camera eye, w = elapsed time (seconds)
    eye_time: vec4<f32>,
    // x = focus distance (<= 0 auto-focuses center pixel), y = aperture (0 = off),
    // z = dof active (1 or 0), w = active heat emitter count (0..12)
    dof_heat: vec4<f32>,
    // x = full width, y = full height, z = aspect, w = unused
    screen: vec4<f32>,
    // x = beat pulse (0..1), y = bass groove (0..1), z = music FX strength (0..1), w = radial zoom
    music_fx: vec4<f32>,
    // Each heat emitter: xy = screen UV, z = screen radius, w = shimmer strength
    heat_emitters: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> post: PostUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_clamp: sampler;

// Composite-only secondary bindings (bloom + scene depth + DoF/heat extras)
@group(1) @binding(0) var bloom_tex: texture_2d<f32>;
@group(1) @binding(1) var scene_depth: texture_depth_multisampled_2d;
@group(1) @binding(2) var<uniform> extras: TonemapExtras;

// Cinematic Classic ↔ Remastered era-transition bindings (group 0 when running `fs_era_transition`)
@group(0) @binding(3) var era_curr_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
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

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn to_gamma(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_w = (soft * soft) / max(4.0 * knee, 1e-4);
    let contrib = max(soft_w, br - threshold) / max(br, 1e-4);
    var out = c * contrib;
    // Hue-preserving cap prevents stacked full-bright additive layers (e.g.
    // Teensie Highway rails & disco flowers) from flooding the 5-mip bloom
    // pyramid into white glare while leaving normal torches/sun glints untouched.
    let peak = max(out.r, max(out.g, out.b));
    if (peak > 1.4) {
        out *= 1.4 / peak;
    }
    return out;
}

fn decode_scene_lin(c: vec3<f32>) -> vec3<f32> {
    if (post.params.w >= 1.5) {
        return max(c, vec3<f32>(0.0));
    }
    return to_linear(c);
}

@fragment
fn fs_bright(in: VsOut) -> @location(0) vec4<f32> {
    let d = post.params.xy * 0.5;
    let c0 = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, in.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb);
    let c1 = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, in.uv + vec2<f32>( d.x, -d.y), 0.0).rgb);
    let c2 = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, in.uv + vec2<f32>(-d.x,  d.y), 0.0).rgb);
    let c3 = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, in.uv + vec2<f32>( d.x,  d.y), 0.0).rgb);

    // Karis weighting prevents bright single-pixel fireflies from pulsing in bloom
    let w0 = 1.0 / (1.0 + luma(c0));
    let w1 = 1.0 / (1.0 + luma(c1));
    let w2 = 1.0 / (1.0 + luma(c2));
    let w3 = 1.0 / (1.0 + luma(c3));
    let avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / (w0 + w1 + w2 + w3);

    let thresh = select(0.98, 0.82, post.params.w >= 0.5);
    let knee = select(0.28, 0.42, post.params.w >= 0.5);
    let extracted = soft_threshold(avg, thresh, knee);
    return vec4<f32>(extracted, 1.0);
}

// 13-tap Jimenez downsample (Call of Duty: Advanced Warfare)
@fragment
fn fs_down(in: VsOut) -> @location(0) vec4<f32> {
    let t = post.params.xy;
    let uv = in.uv;
    let a = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>(-2.0, -2.0), 0.0).rgb;
    let b = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 0.0, -2.0), 0.0).rgb;
    let c = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 2.0, -2.0), 0.0).rgb;
    let d = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>(-2.0,  0.0), 0.0).rgb;
    let e = textureSampleLevel(src_tex, linear_clamp, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 2.0,  0.0), 0.0).rgb;
    let g = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>(-2.0,  2.0), 0.0).rgb;
    let h = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 0.0,  2.0), 0.0).rgb;
    let i = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 2.0,  2.0), 0.0).rgb;
    let j = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let k = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 1.0, -1.0), 0.0).rgb;
    let l = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>(-1.0,  1.0), 0.0).rgb;
    let m = textureSampleLevel(src_tex, linear_clamp, uv + t * vec2<f32>( 1.0,  1.0), 0.0).rgb;

    var out = e * 0.125;
    out += (a + c + g + i) * 0.03125;
    out += (b + d + f + h) * 0.0625;
    out += (j + k + l + m) * 0.125;
    return vec4<f32>(max(out, vec3<f32>(0.0)), 1.0);
}

// 9-tap tent filter upsample (accumulated additively into the higher-res mip)
@fragment
fn fs_up(in: VsOut) -> @location(0) vec4<f32> {
    let t = post.params.xy * post.params.z;
    let uv = in.uv;
    var sum = textureSampleLevel(src_tex, linear_clamp, uv, 0.0).rgb * 4.0;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x,  0.0), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x,  0.0), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( 0.0, -t.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( 0.0,  t.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x, -t.y), 0.0).rgb;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x, -t.y), 0.0).rgb;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x,  t.y), 0.0).rgb;
    sum += textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x,  t.y), 0.0).rgb;
    return vec4<f32>(sum * (1.0 / 16.0), 1.0);
}

// ACES-inspired filmic curve tuned to keep Rayman 3's fairy-tale saturation
// without crushing dark forest shadows.
fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn dist_at_uv(uv: vec2<f32>) -> f32 {
    let px = vec2<i32>(clamp(uv * extras.screen.xy, vec2<f32>(0.0), extras.screen.xy - vec2<f32>(1.0)));
    let d = textureLoad(scene_depth, px, 0);
    if (d <= 0.00025) {
        return 140.0;
    }
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let h = extras.inv_view_proj * ndc;
    let world = h.xyz / max(h.w, 1e-5);
    return length(world - extras.eye_time.xyz);
}

// Rising convective heat-haze UV warp above molten lava, boiling cauldrons,
// blazing braziers, and Shock Rocket thrusters (zero cost when heat_count == 0).
fn heat_haze_offset(uv: vec2<f32>) -> vec2<f32> {
    let count = i32(round(extras.dof_heat.w));
    if (count <= 0) {
        return vec2<f32>(0.0);
    }
    let aspect = extras.screen.z;
    var mask = 0.0;
    for (var i = 0; i < count; i = i + 1) {
        let e = extras.heat_emitters[i];
        let r = max(e.z, 0.02);
        // Plume extends upward in screen space (-Y in UV) above the heat source
        let dx = (uv.x - e.x) * aspect;
        let dy_up = e.y - uv.y;
        if (dy_up > -r * 0.45 && dy_up < r * 2.35 && abs(dx) < r * 1.45) {
            let horiz = 1.0 - smoothstep(0.0, r * (0.95 + max(dy_up, 0.0) * 0.45), abs(dx));
            let vert = smoothstep(-r * 0.45, r * 0.20, dy_up) * (1.0 - smoothstep(r * 0.55, r * 2.35, dy_up));
            mask = max(mask, horiz * vert * e.w);
        }
    }
    if (mask <= 0.002) {
        return vec2<f32>(0.0);
    }
    let t = extras.eye_time.w;
    let w1 = sin(uv.y * 58.0 + t * 8.2 + cos(uv.x * 34.0 - t * 3.1));
    let w2 = cos(uv.y * 92.0 + t * 12.6 - sin(uv.x * 48.0 + t * 4.7));
    let amp = mask * 0.0036;
    return vec2<f32>((w1 * 0.65 + w2 * 0.35) * amp / max(aspect, 0.5), (w2 * 0.45) * amp);
}

fn eval_coc(dist: f32, focus: f32, aperture: f32) -> f32 {
    let diff = abs(dist - focus);
    // Gentle focus dead-zone around the focal plane so the framed subject stays razor sharp
    let dead = max(focus * 0.16, 1.5);
    let out_of_focus = max(diff - dead, 0.0) / max(dist + 2.5, 2.5);
    return clamp(out_of_focus * aperture * 1.45, 0.0, 1.0);
}

// 5-point center cross depth sample for auto-focus: locks reliably onto
// center-framed subjects (characters, altars, props) even if the exact center
// pixel falls on a narrow gap between two subjects, while ignoring single
// off-center foreground outliers.
fn auto_focus_dist() -> f32 {
    let d0 = dist_at_uv(vec2<f32>(0.50, 0.50));
    let d1 = dist_at_uv(vec2<f32>(0.45, 0.50));
    let d2 = dist_at_uv(vec2<f32>(0.55, 0.50));
    let d3 = dist_at_uv(vec2<f32>(0.50, 0.45));
    let d4 = dist_at_uv(vec2<f32>(0.50, 0.55));
    var m1 = d0;
    var m2 = 1e9;
    if (d1 < m1) { m2 = m1; m1 = d1; } else if (d1 < m2) { m2 = d1; }
    if (d2 < m1) { m2 = m1; m1 = d2; } else if (d2 < m2) { m2 = d2; }
    if (d3 < m1) { m2 = m1; m1 = d3; } else if (d3 < m2) { m2 = d3; }
    if (d4 < m1) { m2 = m1; m1 = d4; } else if (d4 < m2) { m2 = d4; }
    return min(d0, m2);
}

@fragment
fn fs_tonemap(in: VsOut) -> @location(0) vec4<f32> {
    let m_beat = extras.music_fx.x;
    let m_bass = extras.music_fx.y;
    let m_fx = extras.music_fx.z;
    let m_zoom = extras.music_fx.w;

    if (post.params.w < 0.5) {
        // Authentic Classic 2003 display pass: subtle hardware Overlight glow on
        // overbright lamps/windows/gems + hue-preserving highlight shoulder, plus
        // subtle beat-reactive Overlight & edge dispersion on Teensie Highway.
        var classic_uv = in.uv;
        var raw_classic: vec3<f32>;
        var overlight: vec3<f32>;
        if (m_fx > 0.001) {
            classic_uv = clamp((in.uv - vec2<f32>(0.5)) * (1.0 - m_zoom * 0.55) + vec2<f32>(0.5), vec2<f32>(0.001), vec2<f32>(0.999));
            let pc = classic_uv - vec2<f32>(0.5);
            let rad = length(pc);
            let edge = smoothstep(0.18, 0.72, rad);
            let ca_dir = select(vec2<f32>(0.0), pc / rad, rad > 1e-4);
            let ca_mag = (0.0003 + 0.0024 * m_beat + 0.0006 * m_bass) * m_fx * edge;
            let uv_r = clamp(classic_uv + ca_dir * ca_mag, vec2<f32>(0.001), vec2<f32>(0.999));
            let uv_b = clamp(classic_uv - ca_dir * ca_mag, vec2<f32>(0.001), vec2<f32>(0.999));
            raw_classic = max(vec3<f32>(
                textureSampleLevel(src_tex, linear_clamp, uv_r, 0.0).r,
                textureSampleLevel(src_tex, linear_clamp, classic_uv, 0.0).g,
                textureSampleLevel(src_tex, linear_clamp, uv_b, 0.0).b,
            ), vec3<f32>(0.0));
            overlight = vec3<f32>(
                textureSampleLevel(bloom_tex, linear_clamp, uv_r, 0.0).r,
                textureSampleLevel(bloom_tex, linear_clamp, classic_uv, 0.0).g,
                textureSampleLevel(bloom_tex, linear_clamp, uv_b, 0.0).b,
            );
        } else {
            raw_classic = max(textureSampleLevel(src_tex, linear_clamp, classic_uv, 0.0).rgb, vec3<f32>(0.0));
            overlight = textureSampleLevel(bloom_tex, linear_clamp, classic_uv, 0.0).rgb;
        }
        var col_lin = to_linear(raw_classic) + overlight * post.params.z;
        let peak = max(col_lin.r, max(col_lin.g, col_lin.b));
        if (peak > 0.80) {
            let rolled = 0.80 + 0.20 * tanh((peak - 0.80) / 0.70);
            col_lin *= rolled / peak;
        }
        return vec4<f32>(to_gamma(col_lin), 1.0);
    }

    // 1. Optional rising thermal heat shimmer (zero cost when no nearby heat emitters)
    var haze_uv = clamp(in.uv + heat_haze_offset(in.uv), vec2<f32>(0.001), vec2<f32>(0.999));
    if (m_zoom > 0.0001) {
        haze_uv = clamp((haze_uv - vec2<f32>(0.5)) * (1.0 - m_zoom) + vec2<f32>(0.5), vec2<f32>(0.001), vec2<f32>(0.999));
    }

    // 2. Optional 12-tap Golden-Angle Vogel-disk bokeh DoF (zero cost during normal play)
    //    and optional radial beat chromatic aberration on Teensie Highway (zero cost elsewhere).
    var scene_lin: vec3<f32>;
    var ca_vec = vec2<f32>(0.0);
    if (m_fx > 0.001) {
        let pc = haze_uv - vec2<f32>(0.5);
        let rad = length(pc);
        let edge = smoothstep(0.16, 0.72, rad);
        let ca_dir = select(vec2<f32>(0.0), pc / rad, rad > 1e-4);
        let ca_mag = (0.0005 + 0.0046 * m_beat + 0.0011 * m_bass) * m_fx * edge;
        ca_vec = ca_dir * ca_mag;
        let uv_r = clamp(haze_uv + ca_vec, vec2<f32>(0.001), vec2<f32>(0.999));
        let uv_b = clamp(haze_uv - ca_vec, vec2<f32>(0.001), vec2<f32>(0.999));
        scene_lin = decode_scene_lin(vec3<f32>(
            textureSampleLevel(src_tex, linear_clamp, uv_r, 0.0).r,
            textureSampleLevel(src_tex, linear_clamp, haze_uv, 0.0).g,
            textureSampleLevel(src_tex, linear_clamp, uv_b, 0.0).b,
        ));
    } else {
        scene_lin = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, haze_uv, 0.0).rgb);
    }
    if (extras.dof_heat.z > 0.5 && extras.dof_heat.y > 0.001) {
        let focus = select(extras.dof_heat.x, auto_focus_dist(), extras.dof_heat.x <= 0.01);
        let aperture = extras.dof_heat.y;
        let d_center = dist_at_uv(haze_uv);
        let coc = eval_coc(d_center, focus, aperture);
        if (coc > 0.025) {
            let max_rad_px = 13.0 * coc;
            let texel = post.params.xy;
            let golden = 2.39996323;
            let rot = fract(52.9829189 * fract(dot(in.clip.xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
            var acc = scene_lin;
            var wsum = 1.0;
            for (var i = 0; i < 16; i = i + 1) {
                let r = sqrt((f32(i) + 0.5) / 16.0) * max_rad_px;
                let a = f32(i) * golden + rot;
                let suv = clamp(haze_uv + vec2<f32>(cos(a), sin(a)) * (r * texel), vec2<f32>(0.001), vec2<f32>(0.999));
                let sd = dist_at_uv(suv);
                let scoc = eval_coc(sd, focus, aperture);
                // Prevent sharp foreground characters from bleeding into blurred backgrounds
                let bg_ok = select(smoothstep(0.0, coc, scoc), 1.0, sd >= d_center - 0.9);
                let s_col = decode_scene_lin(textureSampleLevel(src_tex, linear_clamp, suv, 0.0).rgb);
                // Mild HDR bokeh highlight boost creates lush luminous bokeh circles
                let hi_w = 1.0 + clamp(luma(s_col) - 0.85, 0.0, 2.0) * 0.45;
                let w = (0.15 + 0.85 * bg_ok) * hi_w;
                acc += s_col * w;
                wsum += w;
            }
            scene_lin = acc / wsum;
        }
    }

    var bloom_raw: vec3<f32>;
    if (m_fx > 0.001) {
        let buv_r = clamp(haze_uv + ca_vec * 1.35, vec2<f32>(0.001), vec2<f32>(0.999));
        let buv_b = clamp(haze_uv - ca_vec * 1.35, vec2<f32>(0.001), vec2<f32>(0.999));
        bloom_raw = vec3<f32>(
            textureSampleLevel(bloom_tex, linear_clamp, buv_r, 0.0).r,
            textureSampleLevel(bloom_tex, linear_clamp, haze_uv, 0.0).g,
            textureSampleLevel(bloom_tex, linear_clamp, buv_b, 0.0).b,
        );
    } else {
        bloom_raw = textureSampleLevel(bloom_tex, linear_clamp, haze_uv, 0.0).rgb;
    }
    // Compress extreme multi-mip bloom accumulation (large screen-filling additive
    // areas) while keeping localized torch/lum/glint halos untouched.
    let bloom_lin = bloom_raw / (1.0 + luma(bloom_raw) * 0.65);

    // Combine HDR scene + soft multi-scale bloom
    var col = scene_lin + bloom_lin * post.params.z;

    // Filmic tone mapping with hue-preserving highlight chroma recovery so
    // vibrant neon/magic highlights (Teensie Highway rails, energy beams, gems)
    // keep their rich color instead of desaturating toward milky white under ACES.
    let exp_mul = 1.12 * (1.0 + m_beat * 0.09 + m_bass * 0.03);
    let exp_col = col * exp_mul;
    let aces_col = aces_filmic(exp_col);
    let hdr_peak = max(exp_col.r, max(exp_col.g, exp_col.b));
    if (hdr_peak > 0.75) {
        let rolled = 0.75 + 0.25 * tanh((hdr_peak - 0.75) / 0.95);
        let hue_col = exp_col * (rolled / hdr_peak);
        let hi_blend = smoothstep(0.75, 2.2, hdr_peak) * 0.42;
        col = mix(aces_col, hue_col, hi_blend);
    } else {
        col = aces_col;
    }

    // Gentle vibrance boost (lifts muted colours slightly without clipping vivid ones)
    let y = luma(col);
    let sat = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));
    let vib = 1.0 + (0.14 + m_beat * 0.09 + m_bass * 0.03) * (1.0 - clamp(sat, 0.0, 1.0));
    col = max(mix(vec3<f32>(y), col, vib), vec3<f32>(0.0));

    // Subtle cinematic edge vignette
    let p = in.uv * 2.0 - 1.0;
    let vig = 1.0 - dot(p, p) * 0.09;
    col *= clamp(vig, 0.78, 1.0);

    let gamma_rgb = to_gamma(col);
    // Pack perceptual gamma luma in alpha ONLY when feeding the intermediate FXAA pass
    // (`extras.screen.w > 0.5`); direct swapchain writes (Classic / DLSS) keep `alpha = 1.0`
    // so Wayland/macOS compositors never treat dark areas as transparent.
    let lum = dot(gamma_rgb, vec3<f32>(0.299, 0.587, 0.114));
    let out_a = select(1.0, lum, extras.screen.w > 0.5);
    return vec4<f32>(gamma_rgb, out_a);
}

// High-quality edge-preserving FXAA 3.11 pass (stabilizes shader/POM/grass/specular
// aliasing on top of 4× MSAA while preserving crisp surface textures).
@fragment
fn fs_fxaa(in: VsOut) -> @location(0) vec4<f32> {
    let t = post.params.xy;
    let uv = in.uv;

    let rgbl_m = textureSampleLevel(src_tex, linear_clamp, uv, 0.0);
    let luma_m = rgbl_m.a;
    let luma_n = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(0.0, -t.y), 0.0).a;
    let luma_s = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(0.0,  t.y), 0.0).a;
    let luma_e = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x, 0.0), 0.0).a;
    let luma_w = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x, 0.0), 0.0).a;

    let range_min = min(luma_m, min(min(luma_n, luma_s), min(luma_e, luma_w)));
    let range_max = max(luma_m, max(max(luma_n, luma_s), max(luma_e, luma_w)));
    let range = range_max - range_min;
    if (range < max(0.045, range_max * 0.125)) {
        return vec4<f32>(rgbl_m.rgb, 1.0);
    }

    let luma_nw = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x, -t.y), 0.0).a;
    let luma_ne = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x, -t.y), 0.0).a;
    let luma_sw = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>(-t.x,  t.y), 0.0).a;
    let luma_se = textureSampleLevel(src_tex, linear_clamp, uv + vec2<f32>( t.x,  t.y), 0.0).a;

    let luma_ns = luma_n + luma_s;
    let luma_ew = luma_e + luma_w;
    let luma_l = (luma_ns + luma_ew) * 0.25;
    let range_l = abs(luma_l - luma_m);
    let blend_l = clamp((range_l / max(range, 1e-4) - 0.25) / 0.75, 0.0, 1.0);
    let subpix = blend_l * blend_l * (3.0 - 2.0 * blend_l) * 0.62;

    let edge_h = abs(-2.0 * luma_w + (luma_nw + luma_sw))
        + abs(-2.0 * luma_m + luma_ns) * 2.0
        + abs(-2.0 * luma_e + (luma_ne + luma_se));
    let edge_v = abs(-2.0 * luma_n + (luma_nw + luma_ne))
        + abs(-2.0 * luma_m + luma_ew) * 2.0
        + abs(-2.0 * luma_s + (luma_sw + luma_se));
    let horiz = edge_h >= edge_v;

    let luma1 = select(luma_w, luma_n, horiz);
    let luma2 = select(luma_e, luma_s, horiz);
    let grad1 = abs(luma1 - luma_m);
    let grad2 = abs(luma2 - luma_m);
    let steep1 = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    var step_len = select(t.x, t.y, horiz);
    var luma_local = 0.5 * (luma_m + select(luma2, luma1, steep1));
    if (steep1) {
        step_len = -step_len;
    }

    var cur_uv = uv;
    if (horiz) {
        cur_uv.y += step_len * 0.5;
    } else {
        cur_uv.x += step_len * 0.5;
    }
    let off = select(vec2<f32>(0.0, t.y), vec2<f32>(t.x, 0.0), horiz);

    var uv1 = cur_uv - off;
    var uv2 = cur_uv + off;
    var end1 = textureSampleLevel(src_tex, linear_clamp, uv1, 0.0).a - luma_local;
    var end2 = textureSampleLevel(src_tex, linear_clamp, uv2, 0.0).a - luma_local;
    var done1 = abs(end1) >= grad_scaled;
    var done2 = abs(end2) >= grad_scaled;

    let steps = array<f32, 5>(1.0, 1.5, 2.0, 2.0, 4.0);
    for (var i = 0; i < 5; i = i + 1) {
        if (done1 && done2) {
            break;
        }
        let s = steps[i];
        if (!done1) {
            uv1 -= off * s;
            end1 = textureSampleLevel(src_tex, linear_clamp, uv1, 0.0).a - luma_local;
            done1 = abs(end1) >= grad_scaled;
        }
        if (!done2) {
            uv2 += off * s;
            end2 = textureSampleLevel(src_tex, linear_clamp, uv2, 0.0).a - luma_local;
            done2 = abs(end2) >= grad_scaled;
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, horiz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, horiz);
    let near1 = dist1 < dist2;
    let dist_min = min(dist1, dist2);
    let span = max(dist1 + dist2, 1e-5);
    let good_span = select((end2 < 0.0) != (luma_m - luma_local < 0.0), (end1 < 0.0) != (luma_m - luma_local < 0.0), near1);
    let edge_blend = select(0.0, 0.5 - dist_min / span, good_span);
    let final_blend = max(edge_blend, subpix);

    var final_uv = uv;
    if (horiz) {
        final_uv.y += step_len * final_blend;
    } else {
        final_uv.x += step_len * final_blend;
    }
    let rgb = textureSampleLevel(src_tex, linear_clamp, final_uv, 0.0).rgb;
    return vec4<f32>(rgb, 1.0);
}

// Cinematic Classic 2003 ↔ Remastered graphics transition shader.
// Blends `src_tex` (captured previous era) into `era_curr_tex` (live new era)
// via a sleek organic expanding energy ribbon with linear-light crossfade,
// subtle glass-like refraction along the thin wavefront, and crisp era-themed
// luminous shimmer (azure-violet Lums sheen toward Remastered, warm golden
// 2003 sheen toward Classic) without washing out dark scene contrast.
// `post.params`: x = progress (0..1), y = to_modern (1 or 0), z = aspect (w/h), w = time.
@fragment
fn fs_era_transition(in: VsOut) -> @location(0) vec4<f32> {
    let t = clamp(post.params.x, 0.0, 1.0);
    let to_modern = post.params.y;
    let aspect = max(post.params.z, 0.5);
    let uv = in.uv;

    // Quintic smootherstep keeps both launch and landing completely weightless
    let ease = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);

    // Sleek organic radial sweep centered softly around the screen focal point
    let p = (uv - vec2<f32>(0.5, 0.52)) * vec2<f32>(aspect, 1.0);
    let r = length(p);
    let ang = atan2(p.y, p.x);
    let organic = (sin(ang * 3.0 + t * 2.8) * 0.52
        + cos(ang * 5.0 - t * 3.6 + r * 3.0) * 0.30
        + sin(ang * 9.0 + r * 6.2) * 0.18) * 0.026;
    let max_r = length(vec2<f32>(0.5 * aspect, 0.54)) + 0.08;
    let r_norm = clamp((r + organic) / max_r, 0.0, 1.0);

    // Clean, readable soft-feathered reveal + gentle cross-dissolve finish
    let feather = 0.12;
    let front = mix(-feather, 1.0 + feather, ease);
    let wave_mask = 1.0 - smoothstep(front - feather, front + feather, r_norm);
    let global_dissolve = smoothstep(0.18, 0.96, ease);
    let blend = clamp(mix(wave_mask, global_dissolve, 0.16), 0.0, 1.0);

    // Crisp, thin luminous filament (vanishes smoothly to exact 0 at t=0 and t=1)
    let env = sin(t * 3.14159265);
    let dist_front = r_norm - front;
    let d2 = dist_front * dist_front;
    let filament = exp(-d2 / 0.00038) * env;
    let halo = exp(-d2 / 0.0032) * env;

    // Subtle glass-ripple refraction and micro chromatic split tightly bound to the filament
    let dir = select(vec2<f32>(0.0), normalize(p) / vec2<f32>(aspect, 1.0), r > 1e-4);
    let warp = dir * (filament * 0.0065 + halo * 0.0022);
    let ca = dir * (filament * 0.0038);

    let uv_prev = clamp(uv - warp * 0.55, vec2<f32>(0.001), vec2<f32>(0.999));
    let uv_curr = clamp(uv + warp * 0.45, vec2<f32>(0.001), vec2<f32>(0.999));

    let prev_rgb = vec3<f32>(
        textureSampleLevel(src_tex, linear_clamp, clamp(uv_prev + ca, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r,
        textureSampleLevel(src_tex, linear_clamp, uv_prev, 0.0).g,
        textureSampleLevel(src_tex, linear_clamp, clamp(uv_prev - ca, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b,
    );
    let curr_rgb = vec3<f32>(
        textureSampleLevel(era_curr_tex, linear_clamp, clamp(uv_curr + ca, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r,
        textureSampleLevel(era_curr_tex, linear_clamp, uv_curr, 0.0).g,
        textureSampleLevel(era_curr_tex, linear_clamp, clamp(uv_curr - ca, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b,
    );

    // Linear-light crossfade avoids muddy dark midpoints
    var col_lin = mix(to_linear(prev_rgb), to_linear(curr_rgb), blend);

    // Subtle, crystalline energy sheen along the thin ribbon (scene-adaptive so dark
    // shadows stay rich instead of turning milky)
    let modern_rim = mix(vec3<f32>(0.36, 0.88, 1.08), vec3<f32>(0.78, 0.54, 1.12), r_norm);
    let classic_rim = mix(vec3<f32>(1.08, 0.78, 0.34), vec3<f32>(0.96, 0.56, 0.24), r_norm);
    let rim_col = mix(classic_rim, modern_rim, to_modern);
    let shimmer = 0.72 + 0.28 * sin(ang * 16.0 - t * 22.0 + r * 28.0);
    let scene_luma = clamp(luma(col_lin), 0.04, 1.0);
    let glow_boost = (0.35 + 0.65 * sqrt(scene_luma));
    col_lin *= 1.0 + halo * 0.14;
    col_lin += rim_col * (filament * 0.24 * shimmer * glow_boost + halo * 0.022 * glow_boost);

    let peak = max(col_lin.r, max(col_lin.g, col_lin.b));
    if (peak > 0.94) {
        let rolled = 0.94 + 0.06 * tanh((peak - 0.94) / 0.30);
        col_lin *= rolled / peak;
    }
    return vec4<f32>(to_gamma(col_lin), 1.0);
}
