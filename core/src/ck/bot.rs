//! Hand-written Cities & Knights player that needs no network. It uses only what its seat can see.

use super::*;
use crate::bot::KIND_RANDOM;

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
fn best(items: impl Iterator<Item = u16>, rng: &mut Rng, score: impl Fn(u16) -> f32) -> Option<u16> {
    items.map(|x| (score(x) + rng.f64() as f32 * 1e-3, x)).max_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
}

fn tiles_at(n: usize) -> impl Iterator<Item = usize> {
    TOPO.node_tiles[n].into_iter().filter(|&t| t != NONE8).map(|t| t as usize)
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
    for t in tiles_at(n) {
        let r = s.terrain[t] as usize;
        if r == DESERT as usize {
            continue;
        }
        let odds = pips(s.number[t]) as f32;
        v += odds;
        if have[r] == 0.0 && !fresh[r] {
            fresh[r] = true;
            v += 1.0 + 0.4 * odds;
        }
    }
    v + (TOPO.node_harbor[n] != NONE8) as u8 as f32
}

/// Worth of a city on corner n: dice odds, more where it makes commodities.
fn city_value(s: &State, n: usize) -> f32 {
    tiles_at(n).filter(|&t| s.terrain[t] != DESERT).map(|t| pips(s.number[t]) as f32 * if city_extra(s.terrain[t] as usize) >= RES { 1.5 } else { 1.0 }).sum()
}

/// Worth of building road e: the best free corner it reaches, or gets one step closer to.
fn road_value(s: &State, p: usize, e: usize) -> f32 {
    let open = s.open_nodes();
    let mine = s.buildings(p) | s.road_nodes(p);
    let blocked = s.all_buildings() | s.all_knights() & !s.knights(p);
    let mut v: f32 = 0.0;
    for n in bits64(TOPO.edge_mask[e] & !mine & !blocked) {
        if open >> n & 1 == 1 {
            v = v.max(site_value(s, p, n));
        }
        for m in bits64(TOPO.node_adj[n] & open & !mine & !blocked) {
            v = v.max(0.6 * site_value(s, p, m));
        }
    }
    v
}

fn missing(hand: &Cards, cost: &Cards) -> u8 {
    hand.iter().zip(cost).map(|(h, c)| c.saturating_sub(*h)).sum()
}

fn improve_price(s: &State, p: usize, t: usize) -> Cards {
    let mut c = [0; CARDS];
    c[RES + t] = s.improve_cost(p, t, s.crane);
    c
}

/// Whether p should put more into knights: their active strength is short of their share of the
/// defence. The share grows as the ship comes closer.
fn needs_knights(s: &State, p: usize) -> bool {
    let strength: u32 = (0..3).map(|k| (k as u32 + 1) * s.knight[p][k].count_ones()).sum();
    let share = s.city[p].count_ones().max(1) + (s.ship >= 4) as u32;
    s.plain_cities(p) != 0 && strength < share
}

/// What p saves for: whichever of its plans is closest.
fn goal(s: &State, p: usize) -> Cards {
    let h = &s.hand[p];
    let mut goals: Vec<(Cards, f32)> = vec![];
    if s.city_spots(p) != 0 {
        goals.push((COST_CITY, 0.0));
    }
    if s.settle_spots(p) != 0 {
        goals.push((COST_SETTLEMENT, 0.0));
    } else if s.road_spots(p) != 0 && s.settle[p].count_ones() < MAX_SETTLEMENTS {
        goals.push((COST_ROAD, 0.7));
    }
    if s.city[p] != 0 {
        for t in (0..TRACKS).filter(|&t| s.level[p][t] < TOP_LEVEL && (s.level[p][t] < 3 || s.metro_owner[t] == p as u8 || s.plain_cities(p) != 0)) {
            goals.push((improve_price(s, p, t), 0.5));
        }
    }
    if s.can_raise(p, 0) && s.knight_spots(p) != 0 {
        goals.push((COST_KNIGHT, if needs_knights(s, p) { -0.5 } else { 1.5 }));
    }
    goals.into_iter().min_by(|a, b| (missing(h, &a.0) as f32 + a.1).total_cmp(&(missing(h, &b.0) as f32 + b.1))).map_or(COST_CITY, |g| g.0)
}

/// How much the robber on tile t hurts others, and p itself.
fn robber_value(s: &State, p: usize, t: usize) -> f32 {
    let m = TOPO.tile_mask[t];
    let odds = pips(s.number[t]) as f32;
    (0..s.np())
        .map(|q| {
            let k = ((s.settle[q] & m).count_ones() + 2 * (s.city[q] & m).count_ones()) as f32;
            let steal = 0.5 * (k > 0.0 && s.hand_total(q) > 0) as u8 as f32;
            if q == p { -2.0 * k * odds } else { (k * odds + steal) * (1.0 + 0.1 * s.points(q) as f32) }
        })
        .sum()
}

/// Worth of keeping a progress card.
fn card_value(k: usize) -> f32 {
    match k {
        MERCHANT | SPY | WARLORD | DESERTER | WEDDING => 3.0,
        MASTER_MERCHANT | RESOURCE_MONOPOLY | MEDICINE | SMITH | ROAD_BUILDING | SABOTEUR => 2.5,
        IRRIGATION | MINING | BISHOP | CRANE | TRADE_MONOPOLY => 2.0,
        ENGINEER | COMMERCIAL_HARBOR | INTRIGUE => 1.5,
        _ => 1.0,
    }
}

fn greedy(s: &State, legal: &[u16], rng: &mut Rng) -> u16 {
    let p = s.actor as usize;
    let can = |a: u16| legal.contains(&a);
    let within = |lo: u16, hi: u16| legal.iter().copied().filter(move |&a| a >= lo && a < hi);
    let all = || legal.iter().copied();
    let spare = |r: usize| s.hand[p][r] as f32 - 2.0 * goal(s, p)[r] as f32;
    let seat = |a: u16| s.seat((a - A_SEAT) as usize + 1);
    let lead = |q: usize| s.points(q) as f32 + 0.1 * s.hand_total(q) as f32;
    // How the corner of a knight suits it: close to the robber's tile is good, and so is the coast
    // of the road network, but not a corner wanted for a settlement.
    let post = |n: usize| {
        let near = TOPO.tile_mask[s.robber as usize] >> n & 1 == 1;
        near as u8 as f32 - 0.1 * (s.settle_spots(p) >> n & 1) as f32 * site_value(s, p, n)
    };
    let pick = match s.phase {
        Phase::Turn => None,
        Phase::SetupSettle => best(all(), rng, |a| match a {
            A_CITY.. => {
                let n = (a - A_CITY) as usize;
                site_value(s, p, n) + 0.5 * city_value(s, n)
            }
            _ => site_value(s, p, (a - A_SETTLE) as usize),
        }),
        Phase::SetupRoad | Phase::FreeRoad => best(all().filter(|&a| a < A_UNROAD), rng, |a| road_value(s, p, a as usize)),
        Phase::Discard | Phase::Gift | Phase::HarborGive | Phase::HarborReturn => best(within(A_CARD, A_SEAT), rng, |a| spare((a - A_CARD) as usize)),
        Phase::Robber | Phase::Bishop => best(all(), rng, |a| robber_value(s, p, (a - A_TILE) as usize)),
        Phase::Steal | Phase::MasterSeat => best(all(), rng, |a| lead(seat(a))),
        Phase::SpySeat => best(all(), rng, |a| s.prog_total(seat(a)) as f32),
        Phase::DeserterSeat => best(all(), rng, |a| {
            // The victim gives up their weakest, so look for somebody whose weakest is strong.
            let q = seat(a);
            (0..3).find(|&k| s.knight[q][k] != 0).unwrap() as f32 + 0.1 * s.points(q) as f32
        }),
        Phase::Respond => {
            let want = goal(s, p);
            let mut after = s.hand[p];
            if can(A_ACCEPT) && s.points(s.cur as usize) + 2 < s.rules.target {
                after[s.get.0 as usize] -= s.get.1;
                after[s.give.0 as usize] += s.give.1;
                if missing(&after, &want) < missing(&s.hand[p], &want) {
                    return A_ACCEPT;
                }
            }
            return A_DECLINE;
        }
        Phase::Confirm => best(within(A_CONFIRM, A_CANCEL), rng, |a| -(s.points(s.seat((a - A_CONFIRM) as usize + 1)) as f32)),
        Phase::ProgDiscard => best(all(), rng, |a| -card_value((a - A_PROG) as usize)),
        Phase::SpyTake => best(all(), rng, |a| card_value((a - A_PROG) as usize)),
        Phase::Relocate | Phase::MoveKnight => best(all(), rng, |a| {
            let n = (a - A_PICK) as usize;
            post(n) + 2.0 * (s.all_knights() >> n & 1) as f32
        }),
        Phase::LoseCity => best(all(), rng, |a| {
            let n = (a - A_PICK) as usize;
            -city_value(s, n) - 2.0 * (s.wall[p] >> n & 1) as f32
        }),
        Phase::Metropolis | Phase::FreeWall => None,
        Phase::PickStack => best(all(), rng, |a| s.level[p][(a - A_STACK) as usize] as f32),
        Phase::Aqueduct | Phase::NameResource | Phase::NameCommodity => {
            let (want, left) = (goal(s, p), s.unplaced(p));
            best(all(), rng, |a| {
                let r = (a - A_CARD) as usize;
                let short = want[r].saturating_sub(s.hand[p][r]).min(1) as f32;
                let others: u8 = s.others(p).map(|q| s.lo[p][q][r].min(2)).sum::<u8>() + left[r].min(1);
                let rare = 0.1 / (1.0 + s.hand[p][r] as f32);
                if s.phase == Phase::Aqueduct { short + rare } else { others as f32 + 1.5 * short }
            })
        }
        Phase::Fleet => best(all(), rng, |a| spare((a - A_CARD) as usize)),
        Phase::InventorFirst => best(all(), rng, |a| {
            // Improve this player's weakest tile...
            let t = (a - A_TILE) as usize;
            let k = (s.buildings(p) & TOPO.tile_mask[t]).count_ones() as f32;
            k * (5.0 - pips(s.number[t]) as f32)
        }),
        Phase::InventorSecond => best(all(), rng, |a| {
            // ...with the best token that isn't on one of its own tiles.
            let t = (a - A_TILE) as usize;
            let k = (s.buildings(p) & TOPO.tile_mask[t]).count_ones() as f32;
            pips(s.number[t]) as f32 * (1.0 - k)
        }),
        Phase::Medicine => best(all(), rng, |a| city_value(s, (a - A_CITY) as usize)),
        Phase::Promote => best(within(A_PROMOTE, A_MOVE), rng, |a| s.strength(p, (a - A_PROMOTE) as usize) as f32),
        Phase::PlaceMerchant => best(all(), rng, |a| match s.terrain[(a - A_TILE) as usize] {
            DESERT => -1.0,
            r => income(s, p)[r as usize],
        }),
        Phase::DeserterPick => best(all(), rng, |a| {
            let n = (a - A_PICK) as usize;
            -2.0 * s.strength(p, n) as f32 - (s.active[p] >> n & 1) as f32
        }),
        Phase::PlaceKnight => best(within(A_KNIGHT, A_ACTIVATE), rng, |a| post((a - A_KNIGHT) as usize)),
        Phase::Diplomat => best(all(), rng, |a| {
            let e = (a - A_UNROAD) as usize;
            let q = (0..s.np()).find(|&q| s.road[q] >> e & 1 == 1).unwrap();
            if q == p { -5.0 } else { s.road_len[q] as f32 + 5.0 * (s.longest == q as u8) as u8 as f32 }
        }),
        Phase::Intrigue => best(all(), rng, |a| {
            let n = (a - A_PICK) as usize;
            let q = s.knight_owner(n).unwrap();
            s.strength(q, n) as f32 + 3.0 * (s.travel(q, n).0 == 0) as u8 as f32
        }),
        Phase::MasterTake => best(all(), rng, |a| {
            let r = (a - A_CARD) as usize;
            goal(s, p)[r].saturating_sub(s.hand[p][r]) as f32 + 0.5 * (r >= RES) as u8 as f32
        }),
    };
    if let Some(a) = pick {
        return a;
    }
    if s.phase != Phase::Turn {
        return legal[rng.below(legal.len())];
    }
    if !s.rolled {
        if can(A_ALCHEMIST) {
            // The roll that brings this player the most cards, and a low red die to draw with.
            let gain = |d: u8| -> f32 {
                (0..TILES).filter(|&t| s.number[t] == d && t != s.robber as usize).map(|t| ((s.settle[p] | s.city[p]) & TOPO.tile_mask[t]).count_ones() as f32 + (s.city[p] & TOPO.tile_mask[t]).count_ones() as f32).sum()
            };
            return best(within(A_ALCHEMIST, A_IMPROVE), rng, |a| {
                let (red, yellow) = ((a - A_ALCHEMIST) as u8 / 6 + 1, (a - A_ALCHEMIST) as u8 % 6 + 1);
                let draws = (0..TRACKS).filter(|&t| s.level[p][t] > 0 && red <= s.level[p][t] + 1).count();
                gain(red + yellow) + 0.3 * draws as f32
            })
            .unwrap();
        }
        return A_ROLL;
    }

    // Improvements: the highest track first, which leads to a metropolis.
    if let Some(a) = best(within(A_IMPROVE, A_STACK), rng, |a| s.level[p][(a - A_IMPROVE) as usize] as f32) {
        return a;
    }
    if let Some(a) = best(within(A_CITY, A_WALL), rng, |a| city_value(s, (a - A_CITY) as usize)) {
        return a;
    }
    if let Some(a) = best(within(A_SETTLE, A_CITY), rng, |a| site_value(s, p, (a - A_SETTLE) as usize)) {
        return a;
    }
    if let Some(a) = play(s, p, &can) {
        return a;
    }
    // Chase the robber off its own tile, or to hurt others while the ship is far away.
    let robbed = s.buildings(p) & TOPO.tile_mask[s.robber as usize] != 0;
    if robbed || s.ship < 3 {
        if let Some(a) = best(within(A_CHASE, A_PICK), rng, |a| -(s.strength(p, (a - A_CHASE) as usize) as f32)) {
            return a;
        }
    }
    // Knights: enough to keep up with the cities, and awake when the barbarians are near.
    let threat = s.ship >= 3 && s.plain_cities(p) != 0 || s.hand[p][GRAIN] > 2 || robbed && s.attacked;
    if threat {
        if let Some(a) = best(within(A_ACTIVATE, A_PROMOTE), rng, |a| s.strength(p, (a - A_ACTIVATE) as usize) as f32) {
            return a;
        }
    }
    if needs_knights(s, p) {
        if let Some(a) = best(within(A_KNIGHT, A_ACTIVATE), rng, |a| post((a - A_KNIGHT) as usize)) {
            return a;
        }
        if let Some(a) = best(within(A_PROMOTE, A_MOVE), rng, |a| (s.active[p] >> (a - A_PROMOTE) & 1) as f32) {
            return a;
        }
    }
    let want = goal(s, p);
    let short = |r: usize| want[r].saturating_sub(s.hand[p][r]);
    // Swap spare cards for missing ones, at the bank or with another player.
    let useful = |give: usize, n: u8, get: usize| short(get) > 0 && s.hand[p][give] >= n + want[give];
    if let Some(a) = within(A_BANK, A_OFFER).find(|&a| {
        let (give, get) = pair_from(a - A_BANK);
        useful(give, s.ratio(p, give), get)
    }) {
        return a;
    }
    let offers = within(A_OFFER, A_ACCEPT).filter(|&a| {
        let (k, (give, get)) = ((a - A_OFFER) / PAIRS, pair_from((a - A_OFFER) % PAIRS));
        k < 2 && useful(give, OFFER_KINDS[k as usize].0, get)
    });
    if let Some(a) = best(offers, rng, |_| 0.0) {
        return a;
    }
    if s.settle_spots(p) == 0 && s.settle[p].count_ones() < MAX_SETTLEMENTS {
        if let Some(a) = best(within(A_ROAD, A_UNROAD), rng, |a| road_value(s, p, a as usize)) {
            if road_value(s, p, a as usize) > 0.0 {
                return a;
            }
        }
    }
    if s.hand_total(p) > s.safe_hand(p) {
        if let Some(a) = within(A_WALL, A_KNIGHT).chain(within(A_KNIGHT, A_ACTIVATE)).chain(within(A_PROMOTE, A_MOVE)).next() {
            return a;
        }
    }
    A_END
}

/// A progress card worth playing now.
fn play(s: &State, p: usize, can: &dyn Fn(u16) -> bool) -> Option<u16> {
    let full = s.prog_total(p) >= HAND_LIMIT;
    (0..KINDS).filter(|&k| can(A_PLAY + k as u16)).find(|&k| match k {
        MERCHANT => s.merchant_owner != p as u8,
        // Only with something to unload.
        MERCHANT_FLEET => (0..CARDS).any(|r| s.hand[p][r] >= 4 && s.ratio(p, r) > 2) || full,
        COMMERCIAL_HARBOR => s.hand[p][..RES].iter().sum::<u8>() >= 3 || full,
        WARLORD => s.ship >= 4 || full,
        BISHOP => (0..TILES).any(|t| t != s.robber as usize && robber_value(s, p, t) > 4.0) || full,
        INVENTOR => {
            let mine = |t: usize| s.buildings(p) & TOPO.tile_mask[t] != 0;
            let worst = s.swappable().filter(|&t| mine(t)).map(|t| pips(s.number[t])).min();
            let token = s.swappable().filter(|&t| !mine(t)).map(|t| pips(s.number[t])).max();
            matches!((worst, token), (Some(a), Some(b)) if b > a + 1)
        }
        DIPLOMAT => s.longest != NONE8 && s.longest != p as u8 && s.open_roads(s.longest as usize) != 0 || full && s.others(p).any(|q| s.open_roads(q) != 0),
        ROAD_BUILDING => s.settle_spots(p) == 0 || full,
        _ => true,
    }).map(|k| A_PLAY + k as u16)
}
