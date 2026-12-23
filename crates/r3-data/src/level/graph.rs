//! Waypoint graphs: the networks of waypoints that characters walk along,
//! and that scripts search (the closest waypoint of a kind, the next one on a
//! way).
//!
//! A graph is the header of a double linked list of nodes. A node points to
//! its waypoint, holds the *kind* of that waypoint (a bit set; scripts change
//! it while the level runs, so the starting kind is kept too) and a list of
//! arcs, the links to other nodes, each with the capabilities a traveller needs
//! to take it and a weight (its cost).

use std::collections::HashMap;

use super::memory::{Cursor, Memory, Ptr};
use crate::{Error, Result};

/// Most nodes a graph is allowed to have, to stop a misread list from running away.
const MAX_NODES: u32 = 1 << 14;
/// Most arcs of one node.
const MAX_ARCS: u32 = 1 << 10;

#[derive(Debug, Clone)]
pub struct Arc {
    /// Index of the node it leads to, in [`Graph::nodes`].
    pub to: usize,
    /// What a traveller must be able to do to take it (a bit set).
    pub capabilities: u32,
    pub weight: i32,
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    /// Where the node is in the level's memory.
    pub at: Ptr,
    pub waypoint: Option<Ptr>,
    /// What kind of waypoint this is (a bit set), now and as the level starts.
    pub kind: u32,
    pub initial_kind: u32,
    pub arcs: Vec<Arc>,
}

#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub at: Option<Ptr>,
    pub nodes: Vec<GraphNode>,
}

/// Reads the graphs at these places. A pointer that isn't a graph is an error:
/// a misread layout fails here instead of making up a network.
pub fn read_graphs(mem: &Memory, at: impl IntoIterator<Item = Ptr>) -> Result<HashMap<Ptr, Graph>> {
    let mut out = HashMap::new();
    for p in at {
        out.insert(p, read_graph(mem, p)?);
    }
    Ok(out)
}

fn read_graph(mem: &Memory, at: Ptr) -> Result<Graph> {
    let header = mem.cursor(at).list()?;
    if header.count > MAX_NODES {
        return Err(Error::Format(format!("graph at {at}: {} nodes", header.count)));
    }
    // the nodes in list order; arcs name nodes by where they are
    let mut places = Vec::new();
    let mut next = header.head;
    while let Some(n) = next {
        if places.len() as u32 >= header.count {
            break;
        }
        places.push(n);
        next = mem.cursor(n).ptr()?;
    }
    let index: HashMap<Ptr, usize> = places.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    let mut nodes = Vec::with_capacity(places.len());
    for &n in &places {
        let mut c = mem.cursor(n);
        c.ptr()?; // next
        c.ptr()?; // previous
        c.ptr()?; // the graph
        let waypoint = c.ptr()?;
        let kind = c.u32()?;
        let initial_kind = c.u32()?;
        let arc_list = c.ptr()?;
        let arcs = match arc_list {
            Some(list) => read_arcs(mem, list, &index)?,
            None => Vec::new(),
        };
        nodes.push(GraphNode { at: n, waypoint, kind, initial_kind, arcs });
    }
    Ok(Graph { at: Some(at), nodes })
}

fn read_arcs(mem: &Memory, list: Ptr, index: &HashMap<Ptr, usize>) -> Result<Vec<Arc>> {
    let header = mem.cursor(list).list()?;
    if header.count > MAX_ARCS {
        return Err(Error::Format(format!("arc list at {list}: {} arcs", header.count)));
    }
    let mut arcs = Vec::new();
    let mut next = header.head;
    while let Some(a) = next {
        if arcs.len() as u32 >= header.count {
            break;
        }
        let mut c: Cursor = mem.cursor(a);
        next = c.ptr()?;
        c.ptr()?; // previous
        c.ptr()?; // the list
        let to = c.ptr()?;
        let capabilities = c.u32()?;
        c.u32()?;
        let weight = c.i32()?;
        // an arc to a node that isn't in this graph can't be taken
        if let Some(&to) = to.and_then(|t| index.get(&t)) {
            arcs.push(Arc { to, capabilities, weight });
        }
    }
    Ok(arcs)
}
