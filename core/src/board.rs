//! The island: 19 tiles, 54 corners ("nodes") and 72 edges, how they connect, and random set-up.
//!
//! Tiles are pointy-topped, in rows of 3, 4, 5, 4 and 3, numbered left to right, top to bottom.

use crate::rng::Rng;
use std::sync::LazyLock;

pub const TILES: usize = 19;
pub const NODES: usize = 54;
pub const EDGES: usize = 72;
pub const HARBORS: usize = 9;

/// Resources are 0..5; `DESERT` is a terrain only.
pub const BRICK: usize = 0;
pub const LUMBER: usize = 1;
pub const WOOL: usize = 2;
pub const GRAIN: usize = 3;
pub const ORE: usize = 4;
pub const DESERT: u8 = 5;
/// Harbor type for "any resource at 3:1". Types 0..5 trade that resource at 2:1.
pub const GENERIC: u8 = 5;

pub const NONE8: u8 = u8::MAX;

const ROWS: [i32; 5] = [3, 4, 5, 4, 3];

/// Number tokens in letter order A to R, from the rulebook's variable set-up.
pub const TOKENS: [u8; 18] = [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11];

/// The harbors printed on the frame: (tile, side), side 0 = NE then clockwise. Read off the
/// rulebook's Illustration R, clockwise from the top left.
const HARBOR_SIDES: [(usize, usize); HARBORS] =
    [(0, 5), (1, 0), (6, 0), (11, 1), (15, 2), (17, 2), (16, 3), (12, 4), (3, 4)];

/// Outer ring counter-clockwise from the top-left corner tile, then the inner ring, then the middle.
const OUTER: [usize; 12] = [0, 3, 7, 12, 16, 17, 18, 15, 11, 6, 2, 1];
const INNER: [usize; 6] = [4, 8, 13, 14, 10, 5];

pub struct Topology {
    /// Corners of each tile, clockwise from the top.
    pub tile_nodes: [[u8; 6]; TILES],
    pub edge_nodes: [[u8; 2]; EDGES],
    /// Up to three of each per corner; `NONE8` pads.
    pub node_tiles: [[u8; 3]; NODES],
    pub node_edges: [[u8; 3]; NODES],
    pub node_adj: [u64; NODES],
    pub tile_mask: [u64; TILES],
    pub edge_mask: [u64; EDGES],
    /// Edges touching each corner.
    pub node_edge_mask: [u128; NODES],
    pub coast: [bool; EDGES],
    pub harbor_nodes: [[u8; 2]; HARBORS],
    /// Harbor position at each corner, or `NONE8`.
    pub node_harbor: [u8; NODES],
    pub tile_adj: [u32; TILES],
}

pub static TOPO: LazyLock<Topology> = LazyLock::new(build);

fn push3(a: &mut [u8; 3], v: u8) {
    if a.contains(&v) {
        return;
    }
    let i = a.iter().position(|&x| x == NONE8).expect("a corner touches at most three");
    a[i] = v;
}

fn build() -> Topology {
    let mut t = Topology {
        tile_nodes: [[0; 6]; TILES],
        edge_nodes: [[0; 2]; EDGES],
        node_tiles: [[NONE8; 3]; NODES],
        node_edges: [[NONE8; 3]; NODES],
        node_adj: [0; NODES],
        tile_mask: [0; TILES],
        edge_mask: [0; EDGES],
        node_edge_mask: [0; NODES],
        coast: [false; EDGES],
        harbor_nodes: [[0; 2]; HARBORS],
        node_harbor: [NONE8; NODES],
        tile_adj: [0; TILES],
    };
    let mut nodes: Vec<(i32, i32)> = Vec::new();
    let mut edges: Vec<(u8, u8)> = Vec::new();
    let mut tiles_on_edge = [0u8; EDGES];
    let mut tile = 0;
    for (r, &len) in ROWS.iter().enumerate() {
        let r = r as i32;
        for c in 0..len {
            let (x, y) = (2 * c + (2 - r).abs(), 3 * r);
            let corners = [(x, y - 2), (x + 1, y - 1), (x + 1, y + 1), (x, y + 2), (x - 1, y + 1), (x - 1, y - 1)];
            for (k, xy) in corners.iter().enumerate() {
                let id = nodes.iter().position(|n| n == xy).unwrap_or_else(|| {
                    nodes.push(*xy);
                    nodes.len() - 1
                });
                t.tile_nodes[tile][k] = id as u8;
                t.tile_mask[tile] |= 1 << id;
                push3(&mut t.node_tiles[id], tile as u8);
            }
            for k in 0..6 {
                let (a, b) = (t.tile_nodes[tile][k], t.tile_nodes[tile][(k + 1) % 6]);
                let e = (a.min(b), a.max(b));
                let id = edges.iter().position(|x| *x == e).unwrap_or_else(|| {
                    edges.push(e);
                    edges.len() - 1
                });
                tiles_on_edge[id] += 1;
            }
            tile += 1;
        }
    }
    assert_eq!((nodes.len(), edges.len()), (NODES, EDGES));
    for (i, &(a, b)) in edges.iter().enumerate() {
        t.edge_nodes[i] = [a, b];
        t.edge_mask[i] = 1 << a | 1 << b;
        t.coast[i] = tiles_on_edge[i] == 1;
        for (n, m) in [(a as usize, b), (b as usize, a)] {
            push3(&mut t.node_edges[n], i as u8);
            t.node_adj[n] |= 1 << m;
            t.node_edge_mask[n] |= 1 << i;
        }
    }
    for (h, &(tile, side)) in HARBOR_SIDES.iter().enumerate() {
        let pair = [t.tile_nodes[tile][side], t.tile_nodes[tile][(side + 1) % 6]];
        t.harbor_nodes[h] = pair;
        for n in pair {
            t.node_harbor[n as usize] = h as u8;
        }
    }
    for a in 0..TILES {
        for b in 0..TILES {
            if a != b && t.tile_mask[a] & t.tile_mask[b] != 0 {
                t.tile_adj[a] |= 1 << b;
            }
        }
    }
    t
}

/// Ways to roll a number with two dice (out of 36); 0 for "no token".
pub fn pips(number: u8) -> u8 {
    if (2..=12).contains(&number) { 6 - number.abs_diff(7) } else { 0 }
}

pub fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

/// Terrain, number tokens and harbor types by the rulebook's variable set-up: shuffled tiles and
/// harbors, and tokens in letter order spiralling counter-clockwise in from a random corner.
pub fn random_board(rng: &mut Rng) -> ([u8; TILES], [u8; TILES], [u8; HARBORS]) {
    let (b, l, w, g, o) = (BRICK as u8, LUMBER as u8, WOOL as u8, GRAIN as u8, ORE as u8);
    let mut terrain = [b, b, b, l, l, l, l, w, w, w, w, g, g, g, g, o, o, o, DESERT];
    shuffle(&mut terrain, rng);
    let mut harbors = [b, l, w, g, o, GENERIC, GENERIC, GENERIC, GENERIC];
    shuffle(&mut harbors, rng);
    let corner = rng.below(6);
    let spiral = (0..12).map(|i| OUTER[(2 * corner + i) % 12]).chain((0..6).map(|i| INNER[(corner + i) % 6])).chain([9]);
    let mut number = [0u8; TILES];
    let mut next = TOKENS.iter();
    for t in spiral {
        if terrain[t] != DESERT {
            number[t] = *next.next().unwrap();
        }
    }
    (terrain, number, harbors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_counts() {
        let t = &*TOPO;
        assert_eq!(t.coast.iter().filter(|&&c| c).count(), 30);
        let deg3 = t.node_edges.iter().filter(|e| !e.contains(&NONE8)).count();
        assert_eq!(deg3, 36); // the other 18 corners stick out to sea with two edges
        assert_eq!(t.node_tiles.iter().flatten().filter(|&&x| x != NONE8).count(), 19 * 6);
        assert_eq!(t.tile_adj[9].count_ones(), 6);
        assert_eq!(t.tile_adj[0].count_ones(), 3);
    }

    #[test]
    fn harbors_are_on_the_coast_and_evenly_spread() {
        let t = &*TOPO;
        // Walk the coast and note where the harbors are.
        let coast: Vec<usize> = (0..EDGES).filter(|&e| t.coast[e]).collect();
        let mut walk = vec![coast[0]];
        let mut at = t.edge_nodes[coast[0]][1];
        while walk.len() < 30 {
            let e = *coast.iter().find(|&&e| !walk.contains(&e) && t.edge_nodes[e].contains(&at)).unwrap();
            at = if t.edge_nodes[e][0] == at { t.edge_nodes[e][1] } else { t.edge_nodes[e][0] };
            walk.push(e);
        }
        let is_harbor = |e: usize| {
            let m = t.edge_nodes[e];
            t.harbor_nodes.iter().any(|h| h.contains(&m[0]) && h.contains(&m[1]))
        };
        let pos: Vec<usize> = (0..30).filter(|&i| is_harbor(walk[i])).collect();
        assert_eq!(pos.len(), 9);
        let mut gaps: Vec<usize> = (0..9).map(|i| (pos[(i + 1) % 9] + 30 - pos[i]) % 30).collect();
        gaps.sort();
        assert_eq!(gaps, [3, 3, 3, 3, 3, 3, 4, 4, 4]);
        assert_eq!(t.node_harbor.iter().filter(|&&h| h != NONE8).count(), 18);
    }

    #[test]
    fn random_boards_follow_the_component_list() {
        for seed in 0..200 {
            let (terrain, number, harbors) = random_board(&mut Rng::new(seed));
            let count = |x: u8| terrain.iter().filter(|&&t| t == x).count();
            assert_eq!([0, 1, 2, 3, 4, 5].map(count), [3, 4, 4, 4, 3, 1]);
            assert_eq!(harbors.iter().filter(|&&h| h == GENERIC).count(), 4);
            for v in 2..=12u8 {
                let want = match v { 7 => 0, 2 | 12 => 1, _ => 2 };
                assert_eq!(number.iter().filter(|&&n| n == v).count(), want);
            }
            // The letter order keeps the red numbers apart.
            for a in 0..TILES {
                for b in 0..TILES {
                    if TOPO.tile_adj[a] >> b & 1 == 1 {
                        assert!(!(pips(number[a]) == 5 && pips(number[b]) == 5), "seed {seed}");
                    }
                }
            }
        }
    }
}
