//! Waypoint networks: what scripts ask of the graphs (the kind of a waypoint,
//! the closest waypoint, the ways characters walk).
//!
//! A way is the list of waypoints a character follows, built from a graph by
//! a call and walked by index. Which arcs a walker may take is judged by
//! capabilities: an arc that asks for nothing, or for something the walker has
//! (any of its bits), can be taken.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use r3_data::level::graph::Graph;
use glam::Vec3;
use r3_data::level::memory::Ptr;

use crate::value::Value;
use crate::world::{ActorId, World};

fn node_of(graph: &Graph, wp: Ptr) -> Option<usize> {
    graph.nodes.iter().position(|n| n.waypoint == Some(wp))
}

fn passable(arc_capabilities: u32, walker: u32) -> bool {
    arc_capabilities == 0 || walker == 0 || arc_capabilities & walker != 0
}

/// The cheapest way between two nodes, as node indices.
fn cheapest(graph: &Graph, from: usize, to: usize, walker: u32) -> Option<Vec<usize>> {
    let mut best: HashMap<usize, i64> = HashMap::new();
    let mut came: HashMap<usize, usize> = HashMap::new();
    let mut open = BinaryHeap::new();
    best.insert(from, 0);
    open.push(Reverse((0i64, from)));
    while let Some(Reverse((cost, n))) = open.pop() {
        if n == to {
            let mut path = vec![n];
            let mut at = n;
            while let Some(&p) = came.get(&at) {
                path.push(p);
                at = p;
            }
            path.reverse();
            return Some(path);
        }
        if best.get(&n).is_some_and(|&b| cost > b) {
            continue;
        }
        for arc in &graph.nodes[n].arcs {
            if !passable(arc.capabilities, walker) {
                continue;
            }
            let c = cost + arc.weight.max(1) as i64;
            if best.get(&arc.to).is_none_or(|&b| c < b) {
                best.insert(arc.to, c);
                came.insert(arc.to, n);
                open.push(Reverse((c, arc.to)));
            }
        }
    }
    None
}

/// The way the ordered and random paths take (exe 0x4ce970): from the start,
/// over and over the cheapest arc to a node not yet on the way (ties to the
/// first in the graph's order, counted on from the start), until no arc
/// leads on. A random path weighs each arc by a roll of the dice instead,
/// and may close at any step where an arc leads back to the start and wins
/// the roll. A round way needs that arc back at its end, or there is none.
/// The walker's capabilities play no part.
fn ordered_walk(graph: &Graph, start: usize, circular: bool, mut roll: Option<&mut dyn FnMut() -> i32>) -> Option<Vec<usize>> {
    let n = graph.nodes.len();
    let arc = |from: usize, to: usize| graph.nodes[from].arcs.iter().find(|a| a.to == to);
    let mut visited = vec![false; n];
    visited[start] = true;
    let mut path = vec![start];
    let mut at = start;
    loop {
        let mut best: Option<(i32, usize)> = None;
        for i in (1..n).map(|k| (start + k) % n).filter(|&i| i != at && !visited[i]) {
            let Some(a) = arc(at, i) else { continue };
            let weight = roll.as_mut().map_or(a.weight, |r| r());
            if weight < best.map_or(i32::MAX, |b| b.0) {
                best = Some((weight, i));
            }
        }
        if let (Some(r), Some(_)) = (roll.as_mut(), arc(at, start)) {
            if r() < best.map_or(i32::MAX, |b| b.0) {
                break;
            }
        }
        let Some((_, next)) = best else { break };
        visited[next] = true;
        path.push(next);
        at = next;
    }
    (!circular || arc(at, start).is_some()).then_some(path)
}

impl World {
    fn graph_of(&self, v: Option<&Value>) -> Option<(Ptr, &Graph)> {
        let p = v?.ptr()?;
        self.graphs.get(&p).map(|g| (p, g))
    }

    /// The waypoint at an index of the character's way.
    fn way_waypoint(&self, a: ActorId, index: i32) -> Value {
        usize::try_from(index).ok().and_then(|i| self.actors[a].way.path.get(i)).map_or(Value::NOBODY, |p| Value::Ptr(Some(*p)))
    }

    /// The arc between two neighbours on a way.
    fn arc_between(graph: &Graph, a: Ptr, b: Ptr) -> Option<&r3_data::level::graph::Arc> {
        let (from, to) = (node_of(graph, a)?, node_of(graph, b)?);
        graph.nodes[from].arcs.iter().find(|arc| arc.to == to)
    }

    /// The conditions about waypoints. `None` when `name` isn't one of them.
    pub(crate) fn network_condition(&mut self, name: &str, args: &[Value]) -> Option<bool> {
        Some(match name {
            // standing in its zone: close enough, as the waypoint's radius tells
            "CollisionWP" => {
                let who = args.first().and_then(|v| self.actor_of_value(v));
                let wp = args.get(1).and_then(|v| v.ptr()).and_then(|p| Some((self.wp_position(p)?, self.waypoints.get(&p)?.radius)));
                matches!((who, wp), (Some(a), Some((pos, radius))) if (self.actors[a].position() - pos).length() <= radius)
            }
            _ => return None,
        })
    }

    /// The closest waypoint of a graph to `at` that fits: its kind has all the
    /// bits of `kind` (exactly `kind` when `exact`), it lies within
    /// `half_angle` degrees of `axis` (0 asks for none) and is none of the two
    /// to leave out.
    #[allow(clippy::too_many_arguments)]
    fn closest_waypoint_to(&self, at: Vec3, axis: Vec3, graph: &Graph, kind: u32, exact: bool, half_angle: f32, leave_out: [Option<Ptr>; 2], must_collide: bool) -> Value {
        let limit = half_angle.to_radians().cos();
        let axis = axis.normalize_or_zero();
        let mut best: Option<(f32, Ptr)> = None;
        for n in &graph.nodes {
            let Some(wp) = n.waypoint else { continue };
            let fits = if exact { n.kind == kind } else { n.kind & kind == kind };
            if leave_out.contains(&Some(wp)) || !fits {
                continue;
            }
            let Some(pos) = self.wp_position(wp) else { continue };
            let Some(w) = self.waypoints.get(&wp) else { continue };
            let to = pos - at;
            let d = to.length();
            if must_collide && d > w.radius {
                continue;
            }
            if half_angle > 0.0 && axis != Vec3::ZERO && to.normalize_or_zero().dot(axis) < limit {
                continue;
            }
            if best.is_none_or(|(b, _)| d < b) {
                best = Some((d, wp));
            }
        }
        Value::Ptr(best.map(|(_, p)| p))
    }

    /// The waypoint of a graph most in line with `axis` from the character:
    /// the smallest angle wins, nearer breaks ties. When `leave_out[0]` is a
    /// node in `graph` that has connected outgoing neighbours matching `kind`,
    /// prefer those connected neighbours so corridor patrollers (like
    /// `EbK_Knaaren_Simple.rule[0]`) follow graph arcs instead of cutting
    /// across walls to a distant unconnected waypoint.
    fn waypoint_in_axis(&self, at: Vec3, axis: Vec3, graph: &Graph, kind: u32, leave_out: [Option<Ptr>; 2]) -> Value {
        let axis = axis.normalize_or_zero();
        let search_indices = |indices: &[usize]| -> Option<Ptr> {
            let mut best: Option<(f32, f32, Ptr)> = None;
            for &idx in indices {
                let n = &graph.nodes[idx];
                let Some(wp) = n.waypoint else { continue };
                if leave_out.contains(&Some(wp)) || n.kind & kind != kind {
                    continue;
                }
                let Some(pos) = self.wp_position(wp) else { continue };
                let to = pos - at;
                let cos = if axis == Vec3::ZERO { 1.0 } else { to.normalize_or_zero().dot(axis) };
                let d = to.length();
                if best.is_none_or(|(bc, bd, _)| cos > bc + 1e-4 || ((cos - bc).abs() <= 1e-4 && d < bd)) {
                    best = Some((cos, d, wp));
                }
            }
            best.map(|(_, _, p)| p)
        };
        if let Some(from_idx) = leave_out[0].and_then(|w| node_of(graph, w)) {
            let connected: Vec<usize> = graph.nodes[from_idx].arcs.iter().map(|a| a.to).collect();
            if let Some(wp) = search_indices(&connected) {
                return Value::Ptr(Some(wp));
            }
        }
        let all: Vec<usize> = (0..graph.nodes.len()).collect();
        Value::Ptr(search_indices(&all))
    }

    /// The waypoint an arc from `wp` leads to whose target has (or whose arc
    /// allows) the capabilities asked for; 0 takes any.
    fn next_waypoint(graph: &Graph, wp: Option<Ptr>, caps: u32, by_arc: bool) -> Value {
        let Some(from) = wp.and_then(|w| node_of(graph, w)) else { return Value::NOBODY };
        let arc = graph.nodes[from].arcs.iter().find(|a| {
            caps == 0 || if by_arc { a.capabilities & caps != 0 } else { graph.nodes[a.to].kind & caps != 0 }
        });
        Value::Ptr(arc.and_then(|a| graph.nodes[a.to].waypoint))
    }

    /// Makes `path` (node indices of `graph`) the character's way.
    fn set_way(&mut self, me: ActorId, graph: Ptr, nodes: &[usize], circular: bool) -> Value {
        let Some(g) = self.graphs.get(&graph) else { return Value::Int(0) };
        let path: Vec<Ptr> = nodes.iter().filter_map(|&n| g.nodes[n].waypoint).collect();
        let way = &mut self.actors[me].way;
        way.graph = Some(graph);
        way.circular = circular;
        way.index = 0;
        way.path = path;
        Value::Int(way.path.len() as i32)
    }

    /// The functions about waypoints and graphs. `None` when `name` isn't one
    /// of them.
    pub(crate) fn network_function(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<Value> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let (at, facing) = (self.actors[me].position(), self.actors[me].sighting());
        Some(match name {
            "NetworkGetTypeOfWP" => match (self.graph_of(args.first()), arg(1).ptr()) {
                (Some((_, g)), Some(wp)) => node_of(g, wp).map_or(Value::Int(0), |n| Value::Int(g.nodes[n].kind as i32)),
                _ => Value::Int(0),
            },
            // (graph, 0): the waypoint of the graph nearest to the character
            "ReseauWPLePlusProche" => match self.graph_of(args.first()) {
                Some((_, g)) => self.closest_waypoint_to(at, facing, g, 0, false, 0.0, [None, None], false),
                None => Value::NOBODY,
            },
            // (graph, 0, kind, leave out, leave out)
            "NetworkCloserWPOfType" | "NetworkCloserCollisionWPOfType" | "NetworkCloserWPOfExactType" => {
                let exact = name == "NetworkCloserWPOfExactType";
                let must_collide = name == "NetworkCloserCollisionWPOfType";
                // the exact variant is asked from a point (the first argument), the others from the character
                let (from, graph) = match (exact, arg(0)) {
                    (true, Value::Vector(v)) => (v, self.actors[me].way.graph.and_then(|p| self.graphs.get(&p)).or_else(|| self.graphs.values().next())),
                    _ => (at, self.graph_of(args.first()).map(|(_, g)| g)),
                };
                match graph {
                    Some(g) => self.closest_waypoint_to(from, facing, g, arg(2).int() as u32, exact, 0.0, [arg(3).ptr(), arg(4).ptr()], must_collide),
                    None => Value::NOBODY,
                }
            }
            "NetWorkCloserCollisionWP" => {
                // Accepts either `(Vector pos, Graph, ...)` (e.g. `NIN_m_CagouCine_Intro17`)
                // or `(Graph, 0, exclude1, exclude2)`.
                let (from, graph, out_start) = match arg(0) {
                    Value::Vector(v) => (v, self.graph_of(args.get(1)).map(|(_, g)| g), 2),
                    _ => (at, self.graph_of(args.first()).map(|(_, g)| g), 2),
                };
                match graph {
                    Some(g) => self.closest_waypoint_to(from, facing, g, 0, false, 0.0, [arg(out_start).ptr(), arg(out_start + 1).ptr()], true),
                    None => Value::NOBODY,
                }
            }
            // (graph, 0, leave out, leave out, axis) and (graph, 0, kind, leave out, leave out, axis)
            "ReseauWPLePlusDansLAxe" | "ReseauWPLePlusDansLAxe2" => match self.graph_of(args.first()) {
                Some((_, g)) => {
                    let (kind, out, axis) = if name == "ReseauWPLePlusDansLAxe" { (0, [arg(2).ptr(), arg(3).ptr()], arg(4).vector()) } else { (arg(2).int() as u32, [arg(3).ptr(), arg(4).ptr()], arg(5).vector()) };
                    self.waypoint_in_axis(at, axis, g, kind, out)
                }
                None => Value::NOBODY,
            },
            // (graph, from, axis, half angle, kind, leave out, leave out)
            "ReseauWPLePlusProcheAvecAngle" => match self.graph_of(args.first()) {
                Some((_, g)) => self.closest_waypoint_to(arg(1).vector(), arg(2).vector(), g, arg(4).int() as u32, false, arg(3).float(), [arg(5).ptr(), arg(6).ptr()], false),
                None => Value::NOBODY,
            },
            "NetworkNextWPWithCapa" | "NetworkNextWPOfType" => match self.graph_of(args.first()) {
                Some((_, g)) => Self::next_waypoint(g, arg(1).ptr(), arg(2).int() as u32, name == "NetworkNextWPWithCapa"),
                None => Value::NOBODY,
            },
            // (graph, kind, waypoint, mode): gives the kind to the waypoints next to one; how many.
            // mode 2 clears `kinds` from the whole graph first so only the connected
            // neighbours carry it for the immediately following `NetworkCloserWPOfType` /
            // `ReseauWPLePlusDansLAxe2` search (used in intro_10 flight, Razoff, lums).
            "NetworkAffectTypeOfConnectedWP" => {
                let (kinds, wp, mode) = (arg(1).int() as u32, arg(2).ptr(), arg(3).int());
                let Some(g) = arg(0).ptr().and_then(|p| self.graphs.get_mut(&p)) else { return Some(Value::Int(0)) };
                let Some(from) = wp.and_then(|w| node_of(g, w)) else { return Some(Value::Int(0)) };
                let targets: Vec<usize> = g.nodes[from].arcs.iter().map(|a| a.to).collect();
                if mode == 2 {
                    for n in &mut g.nodes {
                        n.kind &= !kinds;
                    }
                }
                for &t in &targets {
                    match mode {
                        0 => g.nodes[t].kind &= !kinds,
                        1 => g.nodes[t].kind = kinds,
                        _ => g.nodes[t].kind |= kinds,
                    }
                }
                Value::Int(targets.len() as i32)
            }
            // the whole graph, in its order, becomes the way
            "NetworkAllocateGraphToMSWay" => match self.graph_of(args.first()) {
                Some((p, g)) => {
                    let nodes: Vec<usize> = (0..g.nodes.len()).collect();
                    self.set_way(me, p, &nodes, false)
                }
                None => Value::Int(0),
            },
            // (graph, start): along the cheapest arcs from the start (round to it again)
            "NetworkBuildOrderedPath" | "NetworkBuildOrderedPathCircular" => {
                let Some((p, g)) = self.graph_of(args.first()) else { return Some(Value::Int(0)) };
                let Some(start) = arg(1).ptr().and_then(|w| node_of(g, w)) else { return Some(Value::Int(0)) };
                let circular = name == "NetworkBuildOrderedPathCircular";
                match ordered_walk(g, start, circular, None) {
                    Some(nodes) => self.set_way(me, p, &nodes, circular),
                    None => Value::Int(0),
                }
            }
            // (graph, from, to): the cheapest way between two waypoints
            "ReseauCheminLePlusCourt" => {
                let Some((p, g)) = self.graph_of(args.first()) else { return Some(Value::Int(0)) };
                let walker = self.actors[me].way.capabilities;
                let found = (|| cheapest(g, node_of(g, arg(1).ptr()?)?, node_of(g, arg(2).ptr()?)?, walker))();
                match found {
                    Some(nodes) => self.set_way(me, p, &nodes, false),
                    None => Value::Int(0),
                }
            }
            // (graph, start): a random walk along the arcs (round to the start again)
            "NetworkBuildRandomPath" | "NetworkBuildRandomCircularPath" => {
                let Some((p, g)) = self.graph_of(args.first()) else { return Some(Value::Int(0)) };
                let Some(start) = arg(1).ptr().and_then(|w| node_of(g, w)) else { return Some(Value::Int(0)) };
                let circular = name == "NetworkBuildRandomCircularPath";
                let g = g.clone();
                // the C library's rand(): 0 to 32767
                let mut roll = || (self.random() % 32768) as i32;
                match ordered_walk(&g, start, circular, Some(&mut roll)) {
                    Some(nodes) => self.set_way(me, p, &nodes, circular),
                    None => Value::Int(0),
                }
            }
            "ReseauLitIndexCourant" => Value::Int(self.actors[me].way.index),
            "ReseauForceIndexCourant" => {
                let way = &mut self.actors[me].way;
                way.index = arg(0).int().clamp(0, way.path.len().max(1) as i32 - 1);
                Value::Int(way.index)
            }
            "ReseauLitPremierIndex" => Value::Int(0),
            "ReseauLitDernierIndex" => Value::Int(self.actors[me].way.path.len() as i32 - 1),
            // moves along the way; -1 past its end (a round way starts again)
            "ReseauIncrementIndex" | "ReseauDecrementIndex" => {
                let step = if args.is_empty() { 1 } else { arg(0).int() };
                let step = if name == "ReseauDecrementIndex" { -step } else { step };
                let way = &mut self.actors[me].way;
                let len = way.path.len() as i32;
                if len == 0 {
                    return Some(Value::Int(-1));
                }
                let next = way.index + step;
                if way.circular {
                    way.index = next.rem_euclid(len);
                } else if (0..len).contains(&next) {
                    way.index = next;
                } else {
                    return Some(Value::Int(-1));
                }
                Value::Int(way.index)
            }
            "ReseauLitWPAIndex" => self.way_waypoint(me, arg(0).int()),
            "NetworkGetIndexOfWPInMSWay" => {
                let wp = arg(0).ptr();
                Value::Int(wp.and_then(|w| self.actors[me].way.path.iter().position(|p| *p == w)).map_or(-1, |i| i as i32))
            }
            "NetworkForceWPToCurrent" => {
                let wp = arg(0).ptr();
                let way = &mut self.actors[me].way;
                if let Some(i) = wp.and_then(|w| way.path.iter().position(|p| *p == w)) {
                    way.index = i as i32;
                }
                Value::Int(way.index)
            }
            // the arc from the waypoint at an index to the next one
            "ReseauLitPoidsLiaisonAIndex" | "ReseauLitCapaciteLiaisonAIndex" => {
                let index = arg(0).int();
                let way = &self.actors[me].way;
                let arc = usize::try_from(index).ok().and_then(|i| Some((way.path.get(i)?, way.path.get(i + 1)?))).and_then(|(a, b)| {
                    let g = self.graphs.get(&way.graph?)?;
                    Self::arc_between(g, *a, *b)
                });
                match (arc, name == "ReseauLitPoidsLiaisonAIndex") {
                    (Some(a), true) => Value::Int(a.weight),
                    (Some(a), false) => Value::Int(a.capabilities as i32),
                    _ => Value::Int(0),
                }
            }
            "ReseauLitPoidsLiaisonDansGraph" | "ReseauLitCapaciteLiaisonDansGraph" => {
                let arc = self.graph_of(args.first()).and_then(|(_, g)| Self::arc_between(g, arg(1).ptr()?, arg(2).ptr()?));
                match (arc, name == "ReseauLitPoidsLiaisonDansGraph") {
                    (Some(a), true) => Value::Int(a.weight),
                    (Some(a), false) => Value::Int(a.capabilities as i32),
                    _ => Value::Int(0),
                }
            }
            "ReseauChangePoidsLiaisonAIndex" => {
                let index = arg(0).int();
                let weight = arg(1).int();
                let way = &self.actors[me].way;
                let pair = usize::try_from(index)
                    .ok()
                    .and_then(|i| Some((way.graph?, *way.path.get(i)?, *way.path.get(i + 1)?)));
                if let Some((graph_ptr, a, b)) = pair {
                    if let Some(g) = self.graphs.get_mut(&graph_ptr) {
                        if let (Some(from), Some(to)) = (node_of(g, a), node_of(g, b)) {
                            if let Some(arc) = g.nodes[from].arcs.iter_mut().find(|arc| arc.to == to) {
                                arc.weight = weight;
                                return Some(Value::Int(1));
                            }
                        }
                    }
                }
                Value::Int(0)
            }
            "ReseauChangeCapaciteLiaisonDansGraph" => {
                let (Some(graph_ptr), Some(a), Some(b)) = (arg(0).ptr(), arg(1).ptr(), arg(2).ptr()) else {
                    return Some(Value::Int(0));
                };
                let (caps, mode) = (arg(3).int() as u32, arg(4).int());
                if let Some(g) = self.graphs.get_mut(&graph_ptr) {
                    if let (Some(from), Some(to)) = (node_of(g, a), node_of(g, b)) {
                        if let Some(arc) = g.nodes[from].arcs.iter_mut().find(|arc| arc.to == to) {
                            // Matches `Rayman3.exe` (`0x4c6360`): 0 adds bits, 1 sets, 4 clears, 5 zeroes.
                            arc.capabilities = match mode {
                                0 => arc.capabilities | caps,
                                1 => caps,
                                4 => arc.capabilities & !caps,
                                5 => 0,
                                _ => arc.capabilities,
                            };
                            return Some(Value::Int(1));
                        }
                    }
                }
                Value::Int(0)
            }
            _ => return None,
        })
    }

    /// The procedures about waypoints and graphs. `false` when `name` isn't
    /// one of them.
    pub(crate) fn network_procedure(&mut self, name: &str, args: &[Value]) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        match name {
            // Matches `Rayman3.exe` (`0x4c6360`, jump table `0x4c6454`):
            // 0 = add bits, 1 = set bits, 2 = clear `kinds` across all graph nodes then add on `wp`,
            // 3 = zero all graph nodes then set on `wp`, 4 = clear bits, 5 = clear all bits.
            "ChangeTypeOfWP" => {
                let (Some(graph), Some(wp)) = (arg(0).ptr(), arg(1).ptr()) else { return true };
                let (kinds, mode) = (arg(2).int() as u32, arg(3).int());
                if let Some(g) = self.graphs.get_mut(&graph) {
                    if let Some(n) = node_of(g, wp) {
                        match mode {
                            0 => g.nodes[n].kind |= kinds,
                            1 => g.nodes[n].kind = kinds,
                            2 => {
                                for other in &mut g.nodes {
                                    other.kind &= !kinds;
                                }
                                g.nodes[n].kind |= kinds;
                            }
                            3 => {
                                for other in &mut g.nodes {
                                    other.kind = 0;
                                }
                                g.nodes[n].kind = kinds;
                            }
                            4 => g.nodes[n].kind &= !kinds,
                            5 => g.nodes[n].kind = 0,
                            _ => {}
                        }
                    }
                }
            }
            "ReinitGraph" => {
                if let Some(g) = arg(0).ptr().and_then(|p| self.graphs.get_mut(&p)) {
                    for n in &mut g.nodes {
                        n.kind = n.initial_kind;
                    }
                }
            }
            "SetRadiusWP" => {
                if let Some(w) = arg(0).ptr().and_then(|p| self.waypoints.get_mut(&p)) {
                    w.radius = arg(1).float();
                }
            }
            "SetPositionAbsWP" => {
                if let Some(w) = arg(0).ptr().and_then(|p| self.waypoints.get_mut(&p)) {
                    w.position = arg(1).vector();
                    w.parent = None;
                }
            }
            _ => return false,
        }
        true
    }
}
