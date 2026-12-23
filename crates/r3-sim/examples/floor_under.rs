//! Lists the collision triangles straight above and below a point, highest
//! first, with the object they belong to and their material's flags:
//! `cargo run --release -p r3-sim --example floor_under -- <level> x,y`
use glam::{Mat4, Vec3};
use r3_data::level::collision::Collision;
use r3_data::level::Level;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(name), Some(at)) = (args.first(), args.get(1)) else { return Err("usage: floor_under <level> x,y".into()) };
    let (x, y) = at.split_once(',').ok_or("x,y")?;
    let p = glam::Vec2::new(x.parse()?, y.parse()?);
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, name)?;
    let c = Collision::read(&level)?;
    let mut hits = vec![];
    for i in &c.instances {
        let mesh = &c.meshes[&i.mesh];
        let m = Mat4::from_cols_array_2d(&i.transform);
        let v = |k: u16| m.transform_point3(Vec3::from(mesh.vertices[k as usize]));
        for t in &mesh.triangles {
            let flags = t.material.and_then(|m| c.materials.get(&m)).map_or(0, |m| m.flags());
            for tri in &t.triangles {
                let [a, b, d] = tri.map(v);
                // barycentric in xy
                let (e0, e1, e2) = ((b - a).truncate(), (d - a).truncate(), p - a.truncate());
                let den = e0.perp_dot(e1);
                if den.abs() < 1e-9 {
                    continue;
                }
                let (s, u) = (e2.perp_dot(e1) / den, e0.perp_dot(e2) / den);
                if s >= 0.0 && u >= 0.0 && s + u <= 1.0 {
                    let z = a.z + s * (b.z - a.z) + u * (d.z - a.z);
                    let n = (b - a).cross(d - a).normalize_or_zero();
                    hits.push((z, i.node, level.scene.nodes[i.node].name.clone(), flags, n));
                }
            }
        }
    }
    if hits.is_empty() {
        // nothing straight up or down: the nearest objects with collision instead
        let mut near: Vec<(f32, usize, Vec3, Vec3)> = c
            .instances
            .iter()
            .filter_map(|i| {
                let m = Mat4::from_cols_array_2d(&i.transform);
                let mesh = &c.meshes[&i.mesh];
                let pts: Vec<Vec3> = mesh.vertices.iter().map(|v| m.transform_point3(Vec3::from(*v))).collect();
                let (lo, hi) = pts.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
                let d = (p.clamp(lo.truncate(), hi.truncate()) - p).length();
                (mesh.triangle_count() > 0).then_some((d, i.node, lo, hi))
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (d, node, lo, hi) in near.into_iter().take(10) {
            println!("{d:7.2} away: node {node:5} {:?} box {lo:.1} .. {hi:.1}", level.scene.nodes[node].name);
        }
    }
    // collision triangles within a couple of units, when asked
    if let Ok(r) = std::env::var("NEAR_TRIANGLES").map(|r| r.parse::<f32>().unwrap_or(2.0)) {
        for i in &c.instances {
            let m = Mat4::from_cols_array_2d(&i.transform);
            let mesh = &c.meshes[&i.mesh];
            let v = |k: u16| m.transform_point3(Vec3::from(mesh.vertices[k as usize]));
            for t in &mesh.triangles {
                for tri in &t.triangles {
                    let [a, b, d] = tri.map(v);
                    let lo = a.min(b).min(d).truncate();
                    let hi = a.max(b).max(d).truncate();
                    if (p.clamp(lo, hi) - p).length() <= r {
                        let n = (b - a).cross(d - a).normalize_or_zero();
                        println!("near: node {} {a:.2} {b:.2} {d:.2} normal {n:.2}", i.node);
                    }
                }
            }
        }
    }
    // what is drawn there
    let g = r3_data::level::geometry::StaticGeometry::read(&level)?;
    for i in &g.instances {
        let m = Mat4::from_cols_array_2d(&i.transform);
        let mesh = &g.meshes[&i.mesh];
        let v = |k: u16| m.transform_point3(Vec3::from(mesh.vertices[k as usize]));
        for part in &mesh.parts {
            for tri in &part.triangles {
                let [a, b, d] = tri.map(v);
                let (e0, e1, e2) = ((b - a).truncate(), (d - a).truncate(), p - a.truncate());
                let den = e0.perp_dot(e1);
                if den.abs() < 1e-9 {
                    continue;
                }
                let (s, u) = (e2.perp_dot(e1) / den, e0.perp_dot(e2) / den);
                if s >= 0.0 && u >= 0.0 && s + u <= 1.0 {
                    let z = a.z + s * (b.z - a.z) + u * (d.z - a.z);
                    println!("drawn: z {z:8.2} node {:5} mesh {} ({})", i.node, i.mesh, mesh.name);
                }
            }
        }
    }
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (z, node, name, flags, n) in hits {
        println!("z {z:8.2} node {node:5} {name:?} flags {flags:#06x} normal {:.2} {:.2} {:.2}", n.x, n.y, n.z);
    }
    Ok(())
}
