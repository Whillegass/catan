//! Plain C ABI used from Python via ctypes. All buffers are caller-allocated.
//! Pointers must be valid and correctly sized; see czero/core.py for the Python side.
#![allow(clippy::missing_safety_doc)]

use crate::board::*;
use crate::ck;
use crate::encode;
use crate::game::{self, Chance, Rules, PLAYERS};
use crate::mcts::{Pool, PoolConfig, Position, RESULT_LEN};
use crate::rng::Rng;
use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};

/// A position with its own dice.
pub struct Table<G> {
    state: G,
    chance: Chance,
}

/// Either game, chosen when made: 0 is the base game and 1 is Cities & Knights.
pub enum Game {
    Base(Table<game::State>),
    Ck(Table<ck::State>),
}

pub enum AnyPool {
    Base(Pool<game::State>),
    Ck(Pool<ck::State>),
}

/// Run the same code on whichever game it is.
macro_rules! with {
    ($kind:ident, $x:expr, $v:ident => $body:expr) => {
        match $x {
            $kind::Base($v) => $body,
            $kind::Ck($v) => $body,
        }
    };
}

/// out[11] = actions, input length, result length, features per tile, corner, edge, player and
/// global, the size of the pool settings (to catch a library that doesn't match the Python code),
/// and how many kinds of action there are on edges and on corners. Actions are numbered by edge,
/// then corner, then tile, and then the rest.
#[no_mangle]
pub unsafe extern "C" fn ct_sizes(game: u32, out: *mut u32) {
    let cfg = std::mem::size_of::<PoolConfig>();
    let v = if game == 0 {
        use encode::*;
        [game::N_ACTIONS, ENC_LEN, RESULT_LEN, TILE_F, NODE_F, EDGE_F, PLAYER_F, GLOBAL_F, cfg, 1, 2]
    } else {
        use ck::view::*;
        [ck::N_ACTIONS, ENC_LEN, RESULT_LEN, TILE_F, NODE_F, EDGE_F, PLAYER_F, GLOBAL_F, cfg, EDGE_ACTIONS, NODE_ACTIONS]
    };
    view_mut(out, 11).copy_from_slice(&v.map(|x| x as u32));
}

/// Corners of each tile [19 * 6] and ends of each edge [72 * 2].
#[no_mangle]
pub unsafe extern "C" fn ct_topology(tiles: *mut u8, edges: *mut u8) {
    view_mut(tiles, TILES * 6).copy_from_slice(TOPO.tile_nodes.as_flattened());
    view_mut(edges, EDGES * 2).copy_from_slice(TOPO.edge_nodes.as_flattened());
}

// ---------------------------------------------------------------- single game

#[no_mangle]
pub extern "C" fn ct_game_new(game: u32, players: u32, target: u32, max_turns: u32, offers: u32, seed: u64) -> *mut Game {
    let rules = Rules { players: players as u8, target: target as u8, max_turns: max_turns as u16, offers: offers as u8 };
    fn table<G: Position>(rules: Rules, seed: u64) -> Table<G> {
        Table { state: G::deal(rules, &mut Rng::new(seed)), chance: Chance::new(seed) }
    }
    Box::into_raw(Box::new(if game == 0 { Game::Base(table(rules, seed)) } else { Game::Ck(table(rules, seed)) }))
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_free(g: *mut Game) {
    if !g.is_null() {
        drop(Box::from_raw(g));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_legal(g: *const Game, out: *mut u16) -> u32 {
    let mut v = Vec::new();
    with!(Game, &*g, t => t.state.legal(&mut v));
    view_mut(out, v.len()).copy_from_slice(&v);
    v.len() as u32
}

/// Returns 0, or -1 if the move isn't legal.
#[no_mangle]
pub unsafe extern "C" fn ct_game_apply(g: *mut Game, a: u32) -> i32 {
    with!(Game, &mut *g, t => {
        let mut v = Vec::new();
        t.state.legal(&mut v);
        if !v.iter().any(|&x| x as u32 == a) {
            return -1;
        }
        t.state.apply(a as u16, &mut t.chance);
    });
    0
}

/// out[9] = [players, player to act, whose turn, turn, winner (-1 = playing, 4 = undecided), points * 4]
#[no_mangle]
pub unsafe extern "C" fn ct_game_info(g: *const Game, out: *mut i32) {
    let o = view_mut(out, 9);
    with!(Game, &*g, t => {
        let s = &t.state;
        o[..5].copy_from_slice(&[s.np() as i32, s.actor() as i32, s.cur() as i32, s.turn() as i32, s.winner() as i32]);
        (0..PLAYERS).for_each(|p| o[5 + p] = s.points(p) as i32);
    });
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_encode(g: *const Game, out: *mut f32) {
    fn len<G: Position>(_: &G) -> usize {
        G::ENC_LEN
    }
    with!(Game, &*g, t => t.state.encode(view_mut(out, len(&t.state))));
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_bot_move(g: *const Game, kind: u32, seed: u64) -> u32 {
    with!(Game, &*g, t => t.state.bot_move(kind as u8, &mut Rng::new(seed)) as u32)
}

// ---------------------------------------------------------------- search pool

#[no_mangle]
pub unsafe extern "C" fn ct_pool_new(game: u32, cfg: *const PoolConfig) -> *mut AnyPool {
    Box::into_raw(Box::new(if game == 0 { AnyPool::Base(Pool::new(*cfg)) } else { AnyPool::Ck(Pool::new(*cfg)) }))
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_free(p: *mut AnyPool) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_set_game(p: *mut AnyPool, g: u32, seed: u64, kinds: *const u8) {
    with!(AnyPool, &mut *p, p => p.set_game(g as usize, seed, view(kinds, PLAYERS).try_into().unwrap()));
}

/// Returns 0, or -1 if the position is from the other game.
#[no_mangle]
pub unsafe extern "C" fn ct_pool_set_state(p: *mut AnyPool, g: u32, game: *const Game) -> i32 {
    match (&mut *p, &*game) {
        (AnyPool::Base(p), Game::Base(t)) => p.set_state(g as usize, &t.state),
        (AnyPool::Ck(p), Game::Ck(t)) => p.set_state(g as usize, &t.state),
        _ => return -1,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_select(p: *mut AnyPool, enc: *mut f32, needs: *mut u8, net: *mut u8) -> u32 {
    with!(AnyPool, &mut *p, p => {
        let n = p.n_games();
        p.select(view_mut(enc, n * p.enc_len()), view_mut(needs, n), view_mut(net, n))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_backup(p: *mut AnyPool, policy: *const f32, value: *const f32) {
    with!(AnyPool, &mut *p, p => {
        let n = p.n_games();
        p.backup(view(policy, n * p.n_actions()), view(value, n * PLAYERS));
    })
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_num_samples(p: *const AnyPool) -> u64 {
    with!(AnyPool, &*p, p => p.num_samples()) as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_take_samples(p: *mut AnyPool, enc: *mut f32, pi: *mut f32, z: *mut f32, max: u64) -> u64 {
    let n = max as usize;
    with!(AnyPool, &mut *p, p => {
        let (e, a) = (n * p.enc_len(), n * p.n_actions());
        p.take_samples(view_mut(enc, e), view_mut(pi, a), view_mut(z, n * PLAYERS), n) as u64
    })
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_num_results(p: *const AnyPool) -> u64 {
    with!(AnyPool, &*p, p => p.num_results()) as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_take_results(p: *mut AnyPool, out: *mut i32, max: u64) -> u64 {
    with!(AnyPool, &mut *p, p => p.take_results(view_mut(out, max as usize * RESULT_LEN), max as usize)) as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_stats(p: *const AnyPool, out: *mut u64) {
    view_mut(out, 5).copy_from_slice(&with!(AnyPool, &*p, p => p.stats()));
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_forget_evals(p: *mut AnyPool) {
    with!(AnyPool, &mut *p, p => p.forget_evals());
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_root_stats(p: *const AnyPool, g: u32, visits: *mut f32, values: *mut f32) -> f32 {
    with!(AnyPool, &*p, p => p.root_stats(g as usize, view_mut(visits, p.n_actions()), view_mut(values, p.n_actions())))
}
