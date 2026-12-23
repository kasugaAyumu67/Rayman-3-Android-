// Ripples: a height field around the focus (the camera, later Rayman),
// stepped with the wave equation at 60 steps a second. Each texel holds the
// height now (x) and one step ago (y). Drops push the surface down in a
// small round area; the field scrolls with its focus.

struct Sim {
    // texels the field moved since the last step (read from p + shift)
    shift: vec2<i32>,
    size: u32,
    drop_count: u32,
    // world position of texel (0, 0)'s corner, size of a texel in units
    origin: vec2<f32>,
    cell: f32,
    // squared wave speed in texels per step (below 0.5 for stability)
    c2: f32,
    // how much of its motion a texel keeps each step
    damping: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    // xy: position, z: radius (units), w: depth pushed
    drops: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> sim: Sim;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var next: texture_storage_2d<rgba16float, write>;

fn load(p: vec2<i32>) -> vec2<f32> {
    let n = i32(sim.size);
    if (p.x < 0 || p.y < 0 || p.x >= n || p.y >= n) {
        return vec2<f32>(0.0);
    }
    return textureLoad(previous, p, 0).xy;
}

@compute @workgroup_size(8, 8)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= sim.size || id.y >= sim.size) {
        return;
    }
    let p = vec2<i32>(id.xy);
    let q = p + sim.shift;
    let c = load(q);
    // 9-point isotropic Laplacian on both current (.x) and previous (.y) heights:
    // adding Kelvin-Voigt velocity viscosity `nu * (lap.x - lap.y)` kills 2-texel
    // Nyquist checkerboard and zebra ringing within ~10 steps while keeping long
    // ripple rings crisp and smooth.
    let ortho = load(q + vec2<i32>(1, 0)) + load(q - vec2<i32>(1, 0)) + load(q + vec2<i32>(0, 1)) + load(q - vec2<i32>(0, 1));
    let diag = load(q + vec2<i32>(1, 1)) + load(q + vec2<i32>(-1, 1)) + load(q + vec2<i32>(1, -1)) + load(q + vec2<i32>(-1, -1));
    let lap = ortho * 0.6 + diag * 0.15 - 3.0 * c;
    let viscosity = 0.08;
    var h = c.x + (c.x - c.y) * sim.damping + sim.c2 * lap.x + viscosity * (lap.x - lap.y);
    let world = sim.origin + (vec2<f32>(p) + 0.5) * sim.cell;
    for (var i = 0u; i < sim.drop_count; i++) {
        let d = sim.drops[i];
        // Enforce >= 2.8 texel radius so drops stay smoothly resolved on the grid
        let rad = max(d.z, sim.cell * 2.8);
        let r = distance(world, d.xy) / rad;
        h -= d.w * exp(-r * r * 2.2);
    }
    // Absorb cleanly at the border on BOTH current and previous height so scrolling
    // the ripple field with the camera never injects parallel shockwave stripes.
    let n = f32(sim.size);
    let edge = min(min(f32(p.x), n - 1.0 - f32(p.x)), min(f32(p.y), n - 1.0 - f32(p.y)));
    let fade = smoothstep(0.0, 20.0, edge);
    h = clamp(h, -0.30, 0.30) * fade;
    let prev = clamp(c.x, -0.30, 0.30) * fade;
    textureStore(next, p, vec4<f32>(h, prev, 0.0, 1.0));
}
