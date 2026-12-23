//! Per-vertex data for plants that move in the wind.
//!
//! The levels merge many plants into one mesh, so what belongs together has
//! to be found in the data: corners that share a vertex index are one leaf or
//! clump (a *piece*), and the plants near each other are the neighbourhood a
//! plant bends as a whole. For every corner this gives
//!
//! ```text
//! x  how far up the plant it is, 0 at its base to 1 at its top (bending weight)
//! y  its height above the base, in game units (the lever of the bend);
//!    negative for plants that hang from above: there the base is the top
//! z  a random number per piece, so pieces don't move in step
//! w  its distance from its piece's centre, in game units (the lever of the flutter)
//! ```
//!
//! The shader does the rest (`level.wgsl`, `wind_offset`), from the wind in
//! `wind.rs`.

use std::collections::HashMap;

use glam::Vec3;

/// Separate small pieces closer than this horizontally (e.g. stacked leaves of
/// one tree crown) share a root; wider hillside spacing keeps each bush rooted
/// to its own base so uphill plants never detach or over-lever.
const STACK_CELL: f32 = 1.6;
/// A plant's bend lever never counts more than this height.
const MAX_LEVER: f32 = 12.0;
/// Flat things still have some height to bend over.
const MIN_HEIGHT: f32 = 2.0;
/// The flutter lever never counts more than this distance from the centre.
const MAX_FLUTTER_LEVER: f32 = 2.5;

/// Wind data for each corner of a part. `corners` gives each corner's mesh
/// vertex index and world position.
pub fn wind_data(corners: &[(u16, Vec3)], hanging: bool) -> Vec<[f32; 4]> {
    if corners.is_empty() {
        return Vec::new();
    }
    // pieces: corners that share a vertex index, through the triangles they form
    let mut parent: HashMap<u16, u16> = HashMap::new();
    fn find(parent: &mut HashMap<u16, u16>, x: u16) -> u16 {
        let mut root = x;
        while let Some(&p) = parent.get(&root) {
            if p == root {
                break;
            }
            root = p;
        }
        parent.insert(x, root);
        root
    }
    for tri in corners.chunks_exact(3) {
        let a = find(&mut parent, tri[0].0);
        for c in &tri[1..] {
            let b = find(&mut parent, c.0);
            parent.insert(b, a);
        }
    }
    let piece_of: Vec<u16> = corners.iter().map(|c| find(&mut parent, c.0)).collect();
    let mut sums: HashMap<u16, (Vec3, u32)> = HashMap::new();
    let mut piece_z: HashMap<u16, (f32, f32)> = HashMap::new();
    for (&(_, p), &piece) in corners.iter().zip(&piece_of) {
        let e = sums.entry(piece).or_insert((Vec3::ZERO, 0));
        e.0 += p;
        e.1 += 1;
        let zb = piece_z.entry(piece).or_insert((f32::MAX, f32::MIN));
        zb.0 = zb.0.min(p.z);
        zb.1 = zb.1.max(p.z);
    }
    let centre = |piece: u16| {
        let (sum, n) = sums[&piece];
        sum / n as f32
    };

    // Tight vertical column cells: only merge root/top across directly stacked
    // detached leaf cards (same tree/fern column), never across separate hillside
    // bushes sitting metres apart at different ground elevations.
    let cell = |p: Vec3| ((p.x / STACK_CELL).floor() as i32, (p.y / STACK_CELL).floor() as i32);
    let mut cells: HashMap<(i32, i32), (f32, f32)> = HashMap::new();
    for &(_, p) in corners {
        let e = cells.entry(cell(p)).or_insert((f32::MAX, f32::MIN));
        e.0 = e.0.min(p.z);
        e.1 = e.1.max(p.z);
    }
    let range_for = |p: Vec3, piece: u16| {
        let (plo, phi) = piece_z[&piece];
        // A connected plant/bush/fern with its own vertical span stays strictly
        // anchored at its own base (or top when hanging).
        if phi - plo >= 0.75 {
            return (plo, phi);
        }
        let (cx, cy) = cell(p);
        let mut range = (plo, phi);
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(&(lo, hi)) = cells.get(&(cx + dx, cy + dy)) {
                    // Only absorb closely stacked canopy leaves, not far terrain below.
                    if (plo - lo).abs() < 6.0 && (hi - phi).abs() < 6.0 {
                        range = (range.0.min(lo), range.1.max(hi));
                    }
                }
            }
        }
        range
    };

    corners
        .iter()
        .zip(&piece_of)
        .map(|(&(_, p), &piece)| {
            let (base, top) = range_for(p, piece);
            // standing plants are rooted at their lowest point, hanging ones at their highest
            let height = if hanging { top - p.z } else { p.z - base };
            let t = (height / (top - base).max(MIN_HEIGHT)).clamp(0.0, 1.0);
            let c = centre(piece);
            // a number from the piece's place, so the same piece always gets the same one
            let seed = hash01((c.x * 4.0).round() as i32, (c.y * 4.0).round() as i32, (c.z * 4.0).round() as i32);
            let lever = (p - c).length().min(MAX_FLUTTER_LEVER);
            let lever_arm = height.clamp(0.0, MAX_LEVER);
            [t, if hanging { -lever_arm } else { lever_arm }, seed, lever]
        })
        .collect()
}

fn hash01(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca6b) ^ (z as u32).wrapping_mul(0xc2b2_ae35);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertical quad of 2 × 4 units on the ground at x = `x`: two triangles
    /// over four vertices (indices from `base`).
    fn quad(base: u16, x: f32) -> Vec<(u16, Vec3)> {
        let v = |i: u16, y: f32, z: f32| (base + i, Vec3::new(x, y, z));
        vec![v(0, 0.0, 0.0), v(1, 2.0, 0.0), v(2, 2.0, 4.0), v(0, 0.0, 0.0), v(2, 2.0, 4.0), v(3, 0.0, 4.0)]
    }

    #[test]
    fn bends_more_towards_the_top() {
        let data = wind_data(&quad(0, 0.0), false);
        // corners 0, 1 on the ground; 2, 3 at the top
        assert_eq!(data[0][0], 0.0);
        assert_eq!(data[1][1], 0.0);
        assert_eq!(data[2][0], 1.0);
        assert_eq!(data[2][1], 4.0);
        assert!(data[5][0] > 0.99);
    }

    #[test]
    fn the_two_triangles_of_a_leaf_share_a_seed_other_leaves_differ() {
        let mut corners = quad(0, 0.0);
        corners.extend(quad(10, 30.0));
        let data = wind_data(&corners, false);
        assert!(data[..6].iter().all(|d| d[2] == data[0][2]));
        assert!(data[6..].iter().all(|d| d[2] == data[6][2]));
        assert_ne!(data[0][2], data[6][2]);
    }

    #[test]
    fn coincident_corners_get_the_same_data() {
        // vertex 0 appears in both triangles: no gap may open between them
        let data = wind_data(&quad(0, 0.0), false);
        assert_eq!(data[0], data[3]);
        assert_eq!(data[2], data[4]);
    }

    #[test]
    fn hanging_plants_are_rooted_at_the_top() {
        let data = wind_data(&quad(0, 0.0), true);
        // the top corners hold still, the bottom ones swing, and their lever points down
        assert_eq!(data[2][0], 0.0);
        assert_eq!(data[0][0], 1.0);
        assert_eq!(data[0][1], -4.0);
        assert_eq!(data[2][1], 0.0);
    }

    #[test]
    fn far_apart_plants_bend_on_their_own() {
        // a tall one and a short one 50 units apart: the short one's top is still its top
        let mut corners = quad(0, 0.0);
        corners.extend(quad(10, 50.0).into_iter().map(|(i, p)| (i, Vec3::new(p.x, p.y, p.z * 0.5 + 20.0))));
        let data = wind_data(&corners, false);
        assert_eq!(data[8][0], 1.0);
        assert_eq!(data[6][0], 0.0);
    }

    #[test]
    fn hillside_bushes_stay_rooted_at_their_own_base() {
        // Two 2-unit bushes 3.5u apart horizontally and 4u apart vertically on a hillside:
        // the uphill bush must remain anchored (t == 0, lever == 0) at its own base.
        let mut corners = quad(0, 0.0).into_iter().map(|(i, p)| (i, Vec3::new(p.x, p.y, p.z * 0.5))).collect::<Vec<_>>();
        corners.extend(quad(10, 3.5).into_iter().map(|(i, p)| (i, Vec3::new(p.x, p.y, p.z * 0.5 + 4.0))));
        let data = wind_data(&corners, false);
        assert_eq!(data[6][0], 0.0, "uphill bush root must stay anchored (t == 0)");
        assert_eq!(data[6][1], 0.0, "uphill bush root must have zero lever");
        assert!((data[8][1] - 2.0).abs() < 1e-4, "uphill bush top lever must match its own height (2.0)");
    }
}
