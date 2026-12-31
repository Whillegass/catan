//! Plain C ABI used from Python via ctypes. All buffers are caller-allocated.
//! Pointers must be valid and correctly sized; see czero/core.py for the Python side.
#![allow(clippy::missing_safety_doc)]

use crate::board::*;
use crate::bot::bot_move;
use crate::encode::*;
use crate::game::*;
use crate::mcts::{Pool, PoolConfig, RESULT_LEN};
use crate::rng::Rng;
use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};

/// A game with its own dice.
pub struct Game {
    state: State,
    chance: Chance,
}

/// out[10] = actions, input length, result length, features per tile, corner, edge, player and
/// global, and the size of the pool settings (to catch a library that doesn't match the Python code).
#[no_mangle]
pub unsafe extern "C" fn ct_sizes(out: *mut u32) {
    let v = [N_ACTIONS, ENC_LEN, RESULT_LEN, TILE_F, NODE_F, EDGE_F, PLAYER_F, GLOBAL_F, std::mem::size_of::<PoolConfig>(), 0];
    view_mut(out, 10).copy_from_slice(&v.map(|x| x as u32));
}

/// Corners of each tile [19 * 6] and ends of each edge [72 * 2].
#[no_mangle]
pub unsafe extern "C" fn ct_topology(tiles: *mut u8, edges: *mut u8) {
    view_mut(tiles, TILES * 6).copy_from_slice(TOPO.tile_nodes.as_flattened());
    view_mut(edges, EDGES * 2).copy_from_slice(TOPO.edge_nodes.as_flattened());
}

// ---------------------------------------------------------------- single game

#[no_mangle]
pub extern "C" fn ct_game_new(players: u32, target: u32, max_turns: u32, offers: u32, seed: u64) -> *mut Game {
    let rules = Rules { players: players as u8, target: target as u8, max_turns: max_turns as u16, offers: offers as u8 };
    Box::into_raw(Box::new(Game { state: State::new(rules, &mut Rng::new(seed)), chance: Chance::new(seed) }))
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
    (*g).state.legal(&mut v);
    view_mut(out, v.len()).copy_from_slice(&v);
    v.len() as u32
}

/// Returns 0, or -1 if the move isn't legal.
#[no_mangle]
pub unsafe extern "C" fn ct_game_apply(g: *mut Game, a: u32) -> i32 {
    let g = &mut *g;
    if a >= N_ACTIONS as u32 || !g.state.is_legal(a as u16) {
        return -1;
    }
    g.state.apply(a as u16, &mut g.chance);
    0
}

/// out[9] = [players, player to act, whose turn, turn, winner (-1 = playing, 4 = undecided), points * 4]
#[no_mangle]
pub unsafe extern "C" fn ct_game_info(g: *const Game, out: *mut i32) {
    let s = &(*g).state;
    let o = view_mut(out, 9);
    o[..5].copy_from_slice(&[s.np() as i32, s.actor as i32, s.cur as i32, s.turn as i32, s.winner as i32]);
    (0..PLAYERS).for_each(|p| o[5 + p] = s.points(p) as i32);
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_encode(g: *const Game, out: *mut f32) {
    (*g).state.encode(view_mut(out, ENC_LEN));
}

#[no_mangle]
pub unsafe extern "C" fn ct_game_bot_move(g: *const Game, kind: u32, seed: u64) -> u32 {
    bot_move(kind as u8, &(*g).state, &mut Rng::new(seed)) as u32
}

// ---------------------------------------------------------------- search pool

#[no_mangle]
pub unsafe extern "C" fn ct_pool_new(cfg: *const PoolConfig) -> *mut Pool {
    Box::into_raw(Box::new(Pool::new(*cfg)))
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_free(p: *mut Pool) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_set_game(p: *mut Pool, g: u32, seed: u64, kinds: *const u8) {
    (*p).set_game(g as usize, seed, view(kinds, PLAYERS).try_into().unwrap());
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_set_state(p: *mut Pool, g: u32, game: *const Game) {
    (*p).set_state(g as usize, &(*game).state);
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_select(p: *mut Pool, enc: *mut f32, needs: *mut u8, net: *mut u8) -> u32 {
    let p = &mut *p;
    let n = p.n_games();
    p.select(view_mut(enc, n * ENC_LEN), view_mut(needs, n), view_mut(net, n))
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_backup(p: *mut Pool, policy: *const f32, value: *const f32) {
    let p = &mut *p;
    let n = p.n_games();
    p.backup(view(policy, n * N_ACTIONS), view(value, n * PLAYERS));
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_num_samples(p: *const Pool) -> u64 {
    (*p).num_samples() as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_take_samples(p: *mut Pool, enc: *mut f32, pi: *mut f32, z: *mut f32, max: u64) -> u64 {
    let n = max as usize;
    (*p).take_samples(view_mut(enc, n * ENC_LEN), view_mut(pi, n * N_ACTIONS), view_mut(z, n * PLAYERS), n) as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_num_results(p: *const Pool) -> u64 {
    (*p).num_results() as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_take_results(p: *mut Pool, out: *mut i32, max: u64) -> u64 {
    (*p).take_results(view_mut(out, max as usize * RESULT_LEN), max as usize) as u64
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_stats(p: *const Pool, out: *mut u64) {
    view_mut(out, 5).copy_from_slice(&(*p).stats());
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_forget_evals(p: *mut Pool) {
    (*p).forget_evals();
}

#[no_mangle]
pub unsafe extern "C" fn ct_pool_root_stats(p: *const Pool, g: u32, visits: *mut f32, values: *mut f32) -> f32 {
    (*p).root_stats(g as usize, view_mut(visits, N_ACTIONS), view_mut(values, N_ACTIONS))
}
