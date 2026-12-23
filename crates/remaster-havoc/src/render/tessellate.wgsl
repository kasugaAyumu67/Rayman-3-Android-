// GPU Adaptive Curved PN-Triangle Character Tessellation (Phase 2).
// Expands distance-LOD character triangles (`subdiv = 2` -> 4 sub-tris,
// `subdiv = 3` -> 9 sub-tris) directly into `LevelScene::dynamic_buffer`
// before shadow, reflection, and main render passes execute.
//
// Shared UV-seam vertices use precomputed rest-pose weld groups so edge Bezier
// control points match bit-for-bit across adjacent triangles (zero cracks),
// while symmetric coherence damping keeps sharp creases (shoe soles, flat rims)
// crisp without ballooning.

struct TessInputTri {
    // xyz: posed position, w: welded surface coherence (0..1)
    p0_c0: vec4<f32>,
    p1_c1: vec4<f32>,
    p2_c2: vec4<f32>,
    // xyz: position-welded smooth normal
    wn0: vec4<f32>,
    wn1: vec4<f32>,
    wn2: vec4<f32>,
    // xyz: crease-aware shading normal
    sn0: vec4<f32>,
    sn1: vec4<f32>,
    sn2: vec4<f32>,
    // rgba: lit vertex color
    col0: vec4<f32>,
    col1: vec4<f32>,
    col2: vec4<f32>,
    // xy: uv0, zw: uv1
    uv01_0: vec4<f32>,
    uv01_1: vec4<f32>,
    uv01_2: vec4<f32>,
    // character wind/extra slot: [wetness, sss_hint, 0, 0]
    extra: vec4<f32>,
    // x: output base vertex index in dynamic_buffer, y: subdiv (2 or 3)
    info: vec4<u32>,
};

struct TessUniform {
    // x: number of input triangles, yzw: unused
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: TessUniform;
@group(0) @binding(1) var<storage, read> in_tris: array<TessInputTri>;
// Matches `render::level::GpuVertex` (14 u32s = 56 bytes per vertex).
@group(0) @binding(2) var<storage, read_write> out_verts: array<u32>;

struct Sample {
    p: vec3<f32>,
    n: vec3<f32>,
    c: vec4<f32>,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
};

fn edge_curve(na: vec3<f32>, ca: f32, nb: vec3<f32>, cb: f32) -> f32 {
    return smoothstep(0.60, 0.86, min(ca, cb)) * smoothstep(0.18, 0.62, dot(na, nb));
}

fn proj_cp(pa: vec3<f32>, na: vec3<f32>, pb: vec3<f32>, k: f32) -> vec3<f32> {
    return (2.0 * pa + pb - k * dot(pb - pa, na) * na) * (1.0 / 3.0);
}

fn write_vertex(vi: u32, s: Sample, extra: vec4<f32>) {
    let b = vi * 14u;
    out_verts[b + 0u] = bitcast<u32>(s.p.x);
    out_verts[b + 1u] = bitcast<u32>(s.p.y);
    out_verts[b + 2u] = bitcast<u32>(s.p.z);
    out_verts[b + 3u] = pack2x16float(s.c.xy);
    out_verts[b + 4u] = pack2x16float(s.c.zw);
    out_verts[b + 5u] = bitcast<u32>(s.uv0.x);
    out_verts[b + 6u] = bitcast<u32>(s.uv0.y);
    out_verts[b + 7u] = bitcast<u32>(s.uv1.x);
    out_verts[b + 8u] = bitcast<u32>(s.uv1.y);
    out_verts[b + 9u] = pack2x16float(vec2<f32>(1.0, 1.0));
    out_verts[b + 10u] = pack2x16float(extra.xy);
    out_verts[b + 11u] = pack2x16float(extra.zw);
    out_verts[b + 12u] = pack2x16snorm(s.n.xy);
    out_verts[b + 13u] = pack2x16snorm(vec2<f32>(s.n.z, 0.0));
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ti = gid.x;
    if (ti >= params.counts.x) {
        return;
    }
    let tri = in_tris[ti];
    let p0 = tri.p0_c0.xyz;
    let p1 = tri.p1_c1.xyz;
    let p2 = tri.p2_c2.xyz;
    let wn0 = tri.wn0.xyz;
    let wn1 = tri.wn1.xyz;
    let wn2 = tri.wn2.xyz;
    let sn0 = tri.sn0.xyz;
    let sn1 = tri.sn1.xyz;
    let sn2 = tri.sn2.xyz;

    let k01 = edge_curve(wn0, tri.p0_c0.w, wn1, tri.p1_c1.w);
    let k12 = edge_curve(wn1, tri.p1_c1.w, wn2, tri.p2_c2.w);
    let k20 = edge_curve(wn2, tri.p2_c2.w, wn0, tri.p0_c0.w);

    let b210 = proj_cp(p0, wn0, p1, k01);
    let b120 = proj_cp(p1, wn1, p0, k01);
    let b021 = proj_cp(p1, wn1, p2, k12);
    let b012 = proj_cp(p2, wn2, p1, k12);
    let b102 = proj_cp(p2, wn2, p0, k20);
    let b201 = proj_cp(p0, wn0, p2, k20);
    let e = (b210 + b120 + b021 + b012 + b102 + b201) * (1.0 / 6.0);
    let v_mid = (p0 + p1 + p2) * (1.0 / 3.0);
    let b111 = e + (e - v_mid) * 0.5;

    let out_base = tri.info.x;
    let subdiv = tri.info.y;

    if (subdiv == 2u) {
        // 6 sample points -> 4 sub-triangles (12 output vertices)
        let bary2 = array<vec3<f32>, 6>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.5, 0.5, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.5, 0.0, 0.5),
            vec3<f32>(0.0, 0.5, 0.5),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        var g: array<Sample, 6>;
        for (var idx = 0u; idx < 6u; idx++) {
            let b = bary2[idx];
            let w = b.x;
            let u = b.y;
            let v = b.z;
            let p = p0 * (w * w * w)
                + p1 * (u * u * u)
                + p2 * (v * v * v)
                + b210 * (3.0 * w * w * u)
                + b120 * (3.0 * w * u * u)
                + b201 * (3.0 * w * w * v)
                + b102 * (3.0 * w * v * v)
                + b021 * (3.0 * u * u * v)
                + b012 * (3.0 * u * v * v)
                + b111 * (6.0 * w * u * v);
            let n_raw = sn0 * w + sn1 * u + sn2 * v;
            let n_len = length(n_raw);
            let n = select(sn0, n_raw / n_len, n_len > 1e-6);
            let c = tri.col0 * w + tri.col1 * u + tri.col2 * v;
            let uv0 = tri.uv01_0.xy * w + tri.uv01_1.xy * u + tri.uv01_2.xy * v;
            let uv1 = tri.uv01_0.zw * w + tri.uv01_1.zw * u + tri.uv01_2.zw * v;
            g[idx] = Sample(p, n, c, uv0, uv1);
        }
        let tris2 = array<vec3<u32>, 4>(
            vec3<u32>(0u, 1u, 3u),
            vec3<u32>(1u, 4u, 3u),
            vec3<u32>(1u, 2u, 4u),
            vec3<u32>(3u, 4u, 5u),
        );
        for (var t = 0u; t < 4u; t++) {
            let id = tris2[t];
            write_vertex(out_base + t * 3u + 0u, g[id.x], tri.extra);
            write_vertex(out_base + t * 3u + 1u, g[id.y], tri.extra);
            write_vertex(out_base + t * 3u + 2u, g[id.z], tri.extra);
        }
    } else {
        // 10 sample points -> 9 sub-triangles (27 output vertices)
        let T = 1.0 / 3.0;
        let bary3 = array<vec3<f32>, 10>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(2.0 * T, T, 0.0),
            vec3<f32>(T, 2.0 * T, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(2.0 * T, 0.0, T),
            vec3<f32>(T, T, T),
            vec3<f32>(0.0, 2.0 * T, T),
            vec3<f32>(T, 0.0, 2.0 * T),
            vec3<f32>(0.0, T, 2.0 * T),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        var g: array<Sample, 10>;
        for (var idx = 0u; idx < 10u; idx++) {
            let b = bary3[idx];
            let w = b.x;
            let u = b.y;
            let v = b.z;
            let p = p0 * (w * w * w)
                + p1 * (u * u * u)
                + p2 * (v * v * v)
                + b210 * (3.0 * w * w * u)
                + b120 * (3.0 * w * u * u)
                + b201 * (3.0 * w * w * v)
                + b102 * (3.0 * w * v * v)
                + b021 * (3.0 * u * u * v)
                + b012 * (3.0 * u * v * v)
                + b111 * (6.0 * w * u * v);
            let n_raw = sn0 * w + sn1 * u + sn2 * v;
            let n_len = length(n_raw);
            let n = select(sn0, n_raw / n_len, n_len > 1e-6);
            let c = tri.col0 * w + tri.col1 * u + tri.col2 * v;
            let uv0 = tri.uv01_0.xy * w + tri.uv01_1.xy * u + tri.uv01_2.xy * v;
            let uv1 = tri.uv01_0.zw * w + tri.uv01_1.zw * u + tri.uv01_2.zw * v;
            g[idx] = Sample(p, n, c, uv0, uv1);
        }
        let tris3 = array<vec3<u32>, 9>(
            vec3<u32>(0u, 1u, 4u),
            vec3<u32>(1u, 5u, 4u),
            vec3<u32>(1u, 2u, 5u),
            vec3<u32>(2u, 6u, 5u),
            vec3<u32>(2u, 3u, 6u),
            vec3<u32>(4u, 5u, 7u),
            vec3<u32>(5u, 8u, 7u),
            vec3<u32>(5u, 6u, 8u),
            vec3<u32>(7u, 8u, 9u),
        );
        for (var t = 0u; t < 9u; t++) {
            let id = tris3[t];
            write_vertex(out_base + t * 3u + 0u, g[id.x], tri.extra);
            write_vertex(out_base + t * 3u + 1u, g[id.y], tri.extra);
            write_vertex(out_base + t * 3u + 2u, g[id.z], tri.extra);
        }
    }
}
