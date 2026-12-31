//! Baseline players that need no network. They use only what their seat can see.

use crate::board::*;
use crate::game::*;
use crate::rng::Rng;

pub const KIND_RANDOM: u8 = 100;
pub const KIND_GREEDY: u8 = 101;

pub fn bot_move(kind: u8, s: &State, rng: &mut Rng) -> u16 {
    let mut legal = Vec::new();
    s.legal(&mut legal);
    if legal.len() == 1 {
        return legal[0];
    }
    match kind {
        KIND_RANDOM => legal[rng.below(legal.len())],
        _ => greedy(s, &legal, rng),
    }
}

/// Pick the highest score, breaking ties at random.
fn best<T: Copy>(items: impl Iterator<Item = T>, rng: &mut Rng, score: impl Fn(T) -> f32) -> Option<T> {
    items.map(|x| (score(x) + rng.f64() as f32 * 1e-3, x)).max_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
}

fn income(s: &State, p: usize) -> [f32; RES] {
    let mut y = [0.0; RES];
    for t in (0..TILES).filter(|&t| s.terrain[t] != DESERT) {
        let m = TOPO.tile_mask[t];
        let k = (s.settle[p] & m).count_ones() + 2 * (s.city[p] & m).count_ones();
        y[s.terrain[t] as usize] += k as f32 * pips(s.number[t]) as f32;
    }
    y
}

/// Worth of a corner: dice odds, a bonus for resources p doesn't make yet, and harbors.
fn site_value(s: &State, p: usize, n: usize) -> f32 {
    let have = income(s, p);
    let mut v = 0.0;
    let mut fresh = [false; RES];
    for t in TOPO.node_tiles[n].into_iter().filter(|&t| t != NONE8) {
        let r = s.terrain[t as usize];
        if r == DESERT {
            continue;
        }
        let odds = pips(s.number[t as usize]) as f32;
        v += odds;
        if have[r as usize] == 0.0 && !fresh[r as usize] {
            fresh[r as usize] = true;
            v += 1.0 + 0.4 * odds;
        }
    }
    if TOPO.node_harbor[n] != NONE8 {
        v += 1.0;
    }
    v
}

/// Worth of building road e: the best free corner it reaches, or gets one step closer to.
fn road_value(s: &State, p: usize, e: usize) -> f32 {
    let open = s.open_nodes();
    let mut mine = s.buildings(p);
    for r in bits128(s.road[p]) {
        mine |= TOPO.edge_mask[r];
    }
    let mut v: f32 = 0.0;
    for n in bits64(TOPO.edge_mask[e] & !mine) {
        if open >> n & 1 == 1 {
            v = v.max(site_value(s, p, n));
        }
        if s.all_buildings() >> n & 1 == 0 {
            for m in bits64(TOPO.node_adj[n] & open & !mine) {
                v = v.max(0.6 * site_value(s, p, m));
            }
        }
    }
    v
}

fn missing(hand: &[u8; RES], cost: &[u8; RES]) -> u8 {
    hand.iter().zip(cost).map(|(h, c)| c.saturating_sub(*h)).sum()
}

/// What p saves for: the affordable-soonest of city, settlement (if a place is reachable), road
/// (if not) and development card.
fn goal(s: &State, p: usize) -> [u8; RES] {
    let h = &s.hand[p];
    let site = s.settle_spots(p) != 0;
    let mut goals: Vec<([u8; RES], f32)> = vec![(COST_DEV, 1.5)];
    if s.settle[p] != 0 && s.city[p].count_ones() < MAX_CITIES {
        goals.push((COST_CITY, 0.0));
    }
    if site {
        goals.push((COST_SETTLEMENT, 0.0));
    } else if s.road_spots(p) != 0 && s.settle[p].count_ones() < MAX_SETTLEMENTS {
        goals.push((COST_ROAD, 0.7));
    }
    goals.into_iter().min_by(|a, b| (missing(h, &a.0) as f32 + a.1).total_cmp(&(missing(h, &b.0) as f32 + b.1))).unwrap().0
}

fn greedy(s: &State, legal: &[u16], rng: &mut Rng) -> u16 {
    let p = s.actor as usize;
    let can = |a: u16| legal.contains(&a);
    let within = |lo: u16, hi: u16| legal.iter().copied().filter(move |&a| a >= lo && a < hi);
    match s.phase {
        Phase::SetupSettle => return best(legal.iter().copied(), rng, |a| site_value(s, p, (a - A_SETTLE) as usize)).unwrap(),
        Phase::SetupRoad | Phase::FreeRoad => return best(legal.iter().copied(), rng, |a| road_value(s, p, a as usize)).unwrap(),
        Phase::Discard => {
            let want = goal(s, p);
            return best(legal.iter().copied(), rng, |a| {
                let r = (a - A_DISCARD) as usize;
                s.hand[p][r] as f32 - 2.0 * want[r] as f32
            })
            .unwrap();
        }
        Phase::Robber => {
            return best(legal.iter().copied(), rng, |a| {
                let t = (a - A_ROBBER) as usize;
                let m = TOPO.tile_mask[t];
                let odds = pips(s.number[t]) as f32;
                (0..s.np())
                    .map(|q| {
                        let k = ((s.settle[q] & m).count_ones() + 2 * (s.city[q] & m).count_ones()) as f32;
                        let steal = 0.5 * (k > 0.0 && s.hand_total(q) > 0) as u8 as f32;
                        if q == p { -2.0 * k * odds } else { (k * odds + steal) * (1.0 + 0.1 * s.public_points(q) as f32) }
                    })
                    .sum()
            })
            .unwrap();
        }
        Phase::Steal => {
            return best(legal.iter().copied(), rng, |a| {
                let q = s.seat((a - A_STEAL) as usize + 1);
                s.public_points(q) as f32 + 0.1 * s.hand_total(q) as f32
            })
            .unwrap();
        }
        Phase::Respond => {
            let want = goal(s, p);
            let mut after = s.hand[p];
            let (gives, gets) = ((s.get.0 as usize, s.get.1), (s.give.0 as usize, s.give.1));
            if can(A_ACCEPT) && s.public_points(s.cur as usize) + 2 < s.rules.target {
                after[gives.0] -= gives.1;
                after[gets.0] += gets.1;
                if missing(&after, &want) < missing(&s.hand[p], &want) {
                    return A_ACCEPT;
                }
            }
            return A_DECLINE;
        }
        Phase::Confirm => {
            return best(within(A_CONFIRM, A_CANCEL), rng, |a| -(s.public_points(s.seat((a - A_CONFIRM) as usize + 1)) as f32)).unwrap();
        }
        Phase::Turn => {}
    }

    let robbed = s.buildings(p) & TOPO.tile_mask[s.robber as usize] != 0;
    if can(A_KNIGHT) && (robbed || s.rolled) {
        return A_KNIGHT;
    }
    if !s.rolled {
        return A_ROLL;
    }
    if let Some(a) = best(within(A_CITY, A_ROBBER), rng, |a| {
        let n = (a - A_CITY) as usize;
        TOPO.node_tiles[n].iter().filter(|&&t| t != NONE8).map(|&t| pips(s.number[t as usize]) as f32).sum()
    }) {
        return a;
    }
    if let Some(a) = best(within(A_SETTLE, A_CITY), rng, |a| site_value(s, p, (a - A_SETTLE) as usize)) {
        return a;
    }
    if can(A_ROADS) {
        return A_ROADS;
    }
    let want = goal(s, p);
    let short = |r: usize| want[r].saturating_sub(s.hand[p][r]);
    if let Some(a) = best(within(A_PLENTY, A_MONOPOLY), rng, |a| {
        let (x, y) = plenty_from(a - A_PLENTY);
        let mut h = s.hand[p];
        h[x] += 1;
        h[y] += 1;
        -(missing(&h, &want) as f32)
    }) {
        return a;
    }
    if can(A_MONOPOLY) {
        // Cards of a type outside the bank and this hand are in the others' hands.
        let others = |r: usize| BANK_EACH - s.bank[r] - s.hand[p][r];
        let r = (0..RES).max_by_key(|&r| others(r) + 2 * short(r).min(1)).unwrap();
        if others(r) >= 3 {
            return A_MONOPOLY + r as u16;
        }
    }
    // Swap spare cards for missing ones, at the bank or with another player.
    let useful = |give: usize, n: u8, get: usize| short(get) > 0 && s.hand[p][give] >= n + want[give];
    if let Some(a) = within(A_BANK, A_DISCARD).find(|&a| {
        let (give, get) = pair_from(a - A_BANK);
        useful(give, s.ratio(p, give), get)
    }) {
        return a;
    }
    if let Some(a) = best(
        within(A_OFFER, A_ACCEPT).filter(|&a| {
            let k = a - A_OFFER;
            let (give, get) = pair_from(k % 20);
            k < 40 && useful(give, OFFER_KINDS[k as usize / 20].0, get)
        }),
        rng,
        |_| 0.0,
    ) {
        return a;
    }
    let need_road = s.settle_spots(p) == 0 && s.settle[p].count_ones() < MAX_SETTLEMENTS;
    if need_road {
        if let Some(a) = best(within(A_ROAD, A_SETTLE), rng, |a| road_value(s, p, a as usize)) {
            if road_value(s, p, a as usize) > 0.0 {
                return a;
            }
        }
    }
    if can(A_BUY) {
        return A_BUY;
    }
    A_END
}
