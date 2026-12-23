// Sliding 512x512 GPU heightfield for interactive snow footprints & snowball
// trails (`render/deform.rs`).
//
// Channels stored in rgba8unorm:
//   r = carved trough depression (0..1)
//   g = displaced snow/sand raised rim lip (0..1)
//   b = disturbance recency (0..1)
//   a = 1.0

struct DeformStep {
    // xy = field world origin (min corner), z = field world span, w = dt seconds
    origin_span_dt: vec4<f32>,
    // xy = integer texel shift from previous frame, z = stamp count, w = reset (1 = clear)
    shift_count: vec4<i32>,
    // xyz = world x, world y, stamp radius; w = depth strength (0..1)
    stamps: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> step_u: DeformStep;
@group(0) @binding(1) var prev_tex: texture_2d<f32>;
@group(0) @binding(2) var next_tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(next_tex);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }

    let w = i32(dims.x);
    let h = i32(dims.y);
    var depression = 0.0;
    var rim = 0.0;
    var fresh = 0.0;

    if (step_u.shift_count.w == 0) {
        let px = i32(id.x) + step_u.shift_count.x;
        let py = i32(id.y) + step_u.shift_count.y;
        if (px >= 0 && px < w && py >= 0 && py < h) {
            let prev = textureLoad(prev_tex, vec2<i32>(px, py), 0);
            // Very slow gentle snow-drift refill / sand settle so tracks linger ~60s behind the player.
            let dt = clamp(step_u.origin_span_dt.w, 0.0, 0.1);
            depression = max(prev.r - dt * 0.0085, 0.0);
            rim = max(prev.g - dt * 0.013, 0.0);
            fresh = max(prev.b - dt * 0.08, 0.0);
        }
    }

    let span = step_u.origin_span_dt.z;
    let world_xy = step_u.origin_span_dt.xy + ((vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(dims)) * span;
    let count = clamp(step_u.shift_count.z, 0, 32);

    for (var i = 0; i < count; i = i + 1) {
        let s = step_u.stamps[i];
        let r = max(s.z, 0.18);
        let d = length(world_xy - s.xy) / r;
        if (d < 1.65) {
            // Smooth flat-bottomed boot / body trough inside d < 1.0
            let trough = (1.0 - smoothstep(0.45, 1.0, d)) * s.w;
            if (trough > depression) {
                depression = trough;
                fresh = max(fresh, trough);
            }
            // Displaced snow / sand ridge pushed up right outside the footprint edge (0.85..1.65)
            let ring = smoothstep(0.75, 1.12, d) * (1.0 - smoothstep(1.12, 1.65, d));
            let lip = ring * s.w * (1.0 - depression * 0.85);
            rim = max(rim, lip);
        }
    }

    // Soften rim slightly where a deeper overlapping footprint later stepped over it
    rim = rim * (1.0 - smoothstep(0.25, 0.72, depression));
    textureStore(next_tex, vec2<i32>(id.xy), vec4<f32>(clamp(depression, 0.0, 1.0), clamp(rim, 0.0, 1.0), clamp(fresh, 0.0, 1.0), 1.0));
}
