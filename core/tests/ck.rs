//! Cities & Knights: rule checks on small set positions, then invariants over many random games.
use ccore::board::*;
use ccore::bot::{KIND_GREEDY, KIND_RANDOM};
use ccore::ck::bot::bot_move;
use ccore::ck::view::ENC_LEN;
use ccore::ck::*;
use ccore::mcts::{Pool, PoolConfig, Position, RESULT_LEN};
use ccore::rng::Rng;

fn rules(players: u8) -> Rules {
    Rules { players, target: 13, max_turns: 300, offers: if players > 2 { 2 } else { 0 } }
}

/// A board past set-up with nothing on it, first player to act after rolling.
fn blank(players: u8) -> State {
    let mut s = State::new(rules(players), &mut Rng::new(1));
    s.phase = Phase::Turn;
    s.rolled = true;
    s
}

fn give(s: &mut State, p: usize, cards: [u8; CARDS]) {
    for r in 0..CARDS {
        s.hand[p][r] += cards[r];
        s.bank[r] -= cards[r];
        for o in 0..PLAYERS {
            s.lo[o][p][r] += cards[r];
        }
    }
}

/// Move a progress card from the undrawn ones to p's hand, seen only by p.
fn deal(s: &mut State, p: usize, kind: usize) {
    s.fresh[kind] -= 1;
    s.prog[p][kind] += 1;
    s.plo[p][p][kind] += 1;
}

fn legal(s: &State) -> Vec<u16> {
    let mut v = Vec::new();
    s.legal(&mut v);
    v
}

fn legal_in(s: &State, lo: u16, hi: u16) -> Vec<usize> {
    legal(s).into_iter().filter(|a| (lo..hi).contains(a)).map(|a| (a - lo) as usize).collect()
}

fn sorted(mut v: Vec<usize>) -> Vec<usize> {
    v.sort();
    v
}

fn edge(a: u8, b: u8) -> usize {
    (0..EDGES).find(|&e| TOPO.edge_nodes[e].contains(&a) && TOPO.edge_nodes[e].contains(&b)).unwrap()
}

/// Put `n` roads for p along the corners of a tile, from corner `from`.
fn ring(s: &mut State, p: usize, tile: usize, from: usize, n: usize) {
    let c = TOPO.tile_nodes[tile];
    for k in 0..n {
        s.road[p] |= 1 << edge(c[(from + k) % 6], c[(from + k + 1) % 6]);
    }
}

fn corner(tile: usize, k: usize) -> usize {
    TOPO.tile_nodes[tile][k] as usize
}

fn knight(s: &mut State, p: usize, n: usize, strength: usize, active: bool) {
    s.knight[p][strength - 1] |= 1 << n;
    s.active[p] |= (active as u64) << n;
}

fn play(s: &mut State, acts: &[u16]) {
    let mut ch = Chance::new(3);
    for &a in acts {
        assert!(s.is_legal(a), "{a} isn't legal in {:?}: {:?}", s.phase, legal(s));
        s.apply(a, &mut ch);
    }
}

const TILE: usize = 9;

#[test]
fn setup_ends_with_a_city() {
    let mut s = State::new(rules(3), &mut Rng::new(5));
    let mut ch = Chance::new(5);
    while matches!(s.phase, Phase::SetupSettle | Phase::SetupRoad) {
        let a = legal(&s)[0];
        s.apply(a, &mut ch);
    }
    assert_eq!((s.cur, s.rolled), (0, false));
    for p in 0..3 {
        assert_eq!((s.settle[p].count_ones(), s.city[p].count_ones(), s.road[p].count_ones(), s.points(p)), (1, 1, 2, 3));
        assert!(s.hand_total(p) <= 3 && s.hand[p][RES..] == [0; 3]);
    }
}

#[test]
fn cities_make_commodities() {
    for (terrain, want) in [(BRICK, [2, 0, 0, 0, 0, 0, 0, 0]), (LUMBER, [0, 1, 0, 0, 0, 0, 1, 0]), (WOOL, [0, 0, 1, 0, 0, 1, 0, 0]),
                            (GRAIN, [0, 0, 0, 2, 0, 0, 0, 0]), (ORE, [0, 0, 0, 0, 1, 0, 0, 1])] {
        let mut s = blank(2);
        let t = (0..TILES).find(|&t| s.terrain[t] == terrain as u8).unwrap();
        s.number = [0; TILES];
        s.number[t] = 5;
        s.city[0] = 1 << corner(t, 0);
        s.settle[1] = 1 << corner(t, 3);
        s.roll(2, 3, Some(TRADE), &mut Chance::new(0));
        assert_eq!(s.hand[0], want);
        assert_eq!((s.hand[1][terrain], s.hand_total(1)), (1, 1));
    }
}

#[test]
fn aqueduct_helps_when_nothing_comes() {
    let mut s = blank(2);
    s.number = [0; TILES];
    s.level[1][SCIENCE] = 3;
    s.roll(6, 2, Some(TRADE), &mut Chance::new(0));
    assert_eq!((s.phase, s.actor), (Phase::Aqueduct, 1));
    play(&mut s, &[A_CARD + ORE as u16]);
    assert_eq!((s.phase, s.actor, s.hand[1][ORE]), (Phase::Turn, 0, 1));
    s.roll(1, 6, Some(TRADE), &mut Chance::new(0)); // never on a 7
    assert_eq!(s.phase, Phase::Turn);
}

#[test]
fn red_die_decides_who_draws() {
    for (level, red, draws) in [(0, 1, false), (1, 1, true), (1, 2, true), (1, 3, false), (4, 5, true), (4, 6, false), (5, 6, true)] {
        let mut s = blank(2);
        s.number = [0; TILES];
        s.level[1][POLITICS] = level;
        s.fresh[CONSTITUTION] = 0;
        s.roll(red, 1, Some(POLITICS), &mut Chance::new(0));
        assert_eq!(s.prog_by_track(1), [0, 0, draws as u8], "level {level}, red {red}");
        assert_eq!(s.plo[0][1], [0; KINDS]); // the other player doesn't know which card it is
    }
}

#[test]
fn a_fifth_card_goes_back() {
    let mut s = blank(2);
    s.number = [0; TILES];
    for k in [SPY, WEDDING, WARLORD, BISHOP] {
        deal(&mut s, 0, k);
        deal(&mut s, 1, if k == BISHOP { SPY } else { k });
    }
    s.level[0][POLITICS] = 5;
    s.level[1][POLITICS] = 5;
    s.fresh[CONSTITUTION] = 0;
    s.roll(6, 2, Some(POLITICS), &mut Chance::new(0));
    assert_eq!((s.phase, s.actor), (Phase::ProgDiscard, 1)); // not their turn: at once
    play(&mut s, &[A_PROG + WARLORD as u16]);
    assert_eq!((s.phase, s.actor, s.prog_total(0), s.prog_total(1)), (Phase::Turn, 0, 5, 4));
    assert_eq!((s.under_n[POLITICS], s.under[POLITICS][0]), (1, WARLORD as u8));
    play(&mut s, &[A_END]);
    assert_eq!((s.phase, s.actor), (Phase::ProgDiscard, 0)); // on their turn: by the end of it
    play(&mut s, &[A_PROG + SPY as u16]);
    assert_eq!((s.phase, s.cur, s.prog_total(0)), (Phase::Turn, 1, 4));
}

#[test]
fn points_are_revealed_and_empty_stacks_recycle() {
    let mut s = blank(2);
    s.number = [0; TILES];
    s.level[1][SCIENCE] = 1;
    for k in 6..16 {
        s.fresh[k] = (k == PRINTER) as u8;
    }
    s.under[SCIENCE][0] = SMITH as u8;
    s.under_n[SCIENCE] = 1;
    s.roll(1, 1, Some(SCIENCE), &mut Chance::new(0));
    assert_eq!((s.points(1), s.prog_total(1)), (1, 0));
    s.roll(1, 1, Some(SCIENCE), &mut Chance::new(0));
    assert_eq!((s.prog[1][SMITH], s.plo[0][1][SMITH], s.under_n[SCIENCE]), (1, 1, 0)); // everyone saw it go back
    s.roll(1, 1, Some(SCIENCE), &mut Chance::new(0));
    assert_eq!(s.prog_total(1), 1); // nothing left to draw
}

fn ship(s: &mut State) {
    s.ship = SHIP_STEPS - 1;
    s.number = [0; TILES];
    s.roll(1, 1, None, &mut Chance::new(0));
}

#[test]
fn barbarians_pillage_the_weakest() {
    let mut s = blank(3);
    s.city = [1 << 0, 1 << 10, 1 << 20 | 1 << 30, 0];
    s.wall[0] = 1;
    knight(&mut s, 1, 5, 1, true);
    knight(&mut s, 2, 6, 2, false); // asleep: doesn't count
    ship(&mut s);
    // Strength 4 against 1. Players 0 and 2 both gave nothing.
    assert_eq!((s.phase, s.actor), (Phase::LoseCity, 0));
    play(&mut s, &[A_PICK]);
    assert_eq!((s.phase, s.actor), (Phase::LoseCity, 2));
    play(&mut s, &[A_PICK + 30]);
    assert_eq!((s.city[0], s.settle[0], s.wall[0]), (0, 1, 0));
    assert_eq!((s.city[2], s.settle[2]), (1 << 20, 1 << 30));
    assert_eq!((s.phase, s.ship, s.attacked, s.active), (Phase::Turn, 0, true, [0; 4]));
}

#[test]
fn metropolises_are_safe_but_count() {
    let mut s = blank(2);
    s.city = [1, 1 << 10, 0, 0];
    s.metro_owner[TRADE] = 0;
    s.metro_node[TRADE] = 0;
    knight(&mut s, 1, 5, 1, true);
    ship(&mut s); // player 0 is weakest, but has only a metropolis
    assert_eq!((s.phase, s.actor), (Phase::LoseCity, 1));
    assert_eq!(s.points(0), 4);
}

#[test]
fn best_defender_scores_and_ties_draw_cards() {
    let mut s = blank(3);
    s.city = [1, 1 << 10, 0, 0];
    knight(&mut s, 2, 5, 2, true);
    let mut tied = s;
    ship(&mut s);
    assert_eq!((s.defender, s.phase, s.points(2)), ([0, 0, 1, 0], Phase::Turn, 1));
    knight(&mut tied, 1, 6, 2, true);
    ship(&mut tied);
    assert_eq!((tied.defender, tied.phase, tied.actor), ([0; 4], Phase::PickStack, 1));
    tied.fresh[PRINTER] = 0;
    play(&mut tied, &[A_STACK + SCIENCE as u16]);
    assert_eq!((tied.phase, tied.actor), (Phase::PickStack, 2));
    play(&mut tied, &[A_STACK]);
    assert_eq!((tied.prog_by_track(1), tied.prog_by_track(2)), ([0, 1, 0], [1, 0, 0]));
}

#[test]
fn a_pillaged_city_without_a_settlement_piece() {
    let mut s = blank(2);
    s.settle[0] = 0b11111 << 10;
    s.city[0] = 0b111;
    ship(&mut s);
    play(&mut s, &[A_PICK + 1]);
    assert_eq!((s.settle[0].count_ones(), s.tilted[0]), (6, 2));
    give(&mut s, 0, [2, 2, 2, 4, 6, 0, 0, 0]);
    assert_eq!(legal_in(&s, A_CITY, A_WALL), [1]); // it must be rebuilt first
    play(&mut s, &[A_CITY + 1]);
    assert_eq!((s.settle[0].count_ones(), s.city[0], s.tilted[0]), (5, 0b111, 0));
    assert_eq!(legal_in(&s, A_CITY, A_WALL).len(), 5);
}

#[test]
fn robber_waits_for_the_barbarians() {
    let mut s = blank(2);
    s.settle[0] = 1 << corner(s.robber as usize, 0);
    let post = corner(s.robber as usize, 2);
    knight(&mut s, 0, post, 1, true);
    deal(&mut s, 0, BISHOP);
    give(&mut s, 0, [10, 0, 0, 0, 0, 0, 0, 0]);
    assert!(legal_in(&s, A_CHASE, A_PICK).is_empty() && !legal(&s).contains(&(A_PLAY + BISHOP as u16)));
    s.roll(3, 4, Some(TRADE), &mut Chance::new(0));
    assert_eq!((s.phase, s.discard[0]), (Phase::Discard, 5)); // still have to discard
    play(&mut s, &[A_CARD; 5]);
    assert_eq!(s.phase, Phase::Turn);
    s.attacked = true;
    assert!(legal(&s).contains(&(A_PLAY + BISHOP as u16)));
    let at = corner(s.robber as usize, 2) as u16;
    play(&mut s, &[A_CHASE + at]);
    assert_eq!((s.phase, s.active[0]), (Phase::Robber, 0));
    s.roll(3, 4, Some(TRADE), &mut Chance::new(0));
    assert_eq!(s.phase, Phase::Robber);
}

#[test]
fn walls_raise_the_limit() {
    let mut s = blank(2);
    s.city[0] = 0b1111;
    give(&mut s, 0, [8, 3, 0, 0, 0, 0, 0, 0]);
    play(&mut s, &[A_WALL, A_WALL + 1]);
    assert_eq!((s.hand_total(0), s.safe_hand(0)), (7, 11));
    give(&mut s, 0, [0, 0, 0, 0, 4, 0, 0, 0]);
    s.roll(3, 4, Some(TRADE), &mut Chance::new(0));
    assert_eq!(s.phase, Phase::Turn);
    give(&mut s, 0, [0, 0, 0, 0, 0, 0, 0, 1]); // commodities count too
    s.roll(3, 4, Some(TRADE), &mut Chance::new(0));
    assert_eq!(s.discard[0], 6);
    play(&mut s, &[A_CARD + COIN as u16]);
}

#[test]
fn knights_are_built_woken_and_raised() {
    let mut s = blank(2);
    ring(&mut s, 0, TILE, 0, 2);
    let c = corner(TILE, 1) as u16;
    give(&mut s, 0, [0, 0, 5, 2, 5, 0, 0, 0]);
    assert_eq!(legal_in(&s, A_KNIGHT, A_ACTIVATE), sorted((0..3).map(|k| corner(TILE, k)).collect()));
    play(&mut s, &[A_KNIGHT + c, A_ACTIVATE + c, A_PROMOTE + c]);
    assert_eq!((s.strength(0, c as usize), s.defence(0)), (2, 2));
    assert!(legal_in(&s, A_MOVE, A_CHASE).is_empty()); // woken this turn
    assert!(legal_in(&s, A_PROMOTE, A_MOVE).is_empty()); // once per turn
    play(&mut s, &[A_END]);
    s.cur = 0;
    s.actor = 0;
    s.rolled = true;
    assert_eq!(legal_in(&s, A_MOVE, A_CHASE), [c as usize]);
    assert!(legal_in(&s, A_PROMOTE, A_MOVE).is_empty()); // strong to mighty needs the Fortress
    s.level[0][POLITICS] = 3;
    play(&mut s, &[A_PROMOTE + c]);
    assert_eq!(s.strength(0, c as usize), 3);
    play(&mut s, &[A_MOVE + c, A_PICK + corner(TILE, 0) as u16]);
    assert_eq!((s.strength(0, corner(TILE, 0)), s.active[0]), (3, 0));
}

#[test]
fn knights_block_and_push() {
    let mut s = blank(2);
    ring(&mut s, 0, TILE, 0, 3);
    ring(&mut s, 1, TILE, 3, 1);
    ring(&mut s, 0, TILE, 4, 2);
    let c: Vec<usize> = (0..6).map(|k| corner(TILE, k)).collect();
    s.update_longest();
    assert_eq!(s.road_len[0], 5);
    // Player 1's knight in the middle of player 0's road cuts it and stops building there.
    knight(&mut s, 1, c[3], 1, true);
    knight(&mut s, 0, c[1], 2, true);
    knight(&mut s, 1, c[0], 2, false);
    s.update_longest();
    assert_eq!(s.road_len[0], 3);
    assert_eq!(legal_in(&s, A_MOVE, A_CHASE), [c[1]]);
    play(&mut s, &[A_MOVE + c[1] as u16]);
    // c[0] holds an equal knight, c[3] a weaker one.
    assert_eq!(legal_in(&s, A_PICK, A_TILE), sorted(vec![c[2], c[3]]));
    play(&mut s, &[A_PICK + c[3] as u16]);
    assert_eq!((s.phase, s.actor, legal_in(&s, A_PICK, A_TILE)), (Phase::Relocate, 1, vec![c[4]]));
    play(&mut s, &[A_PICK + c[4] as u16]);
    assert_eq!((s.phase, s.actor, s.strength(1, c[4]), s.strength(0, c[3])), (Phase::Turn, 0, 1, 2));
    assert!(s.active[1] >> c[4] & 1 == 1 && s.active[0] == 0); // the pushed knight stays awake
    // Nowhere to go: back to the supply.
    s.road[1] = 0;
    knight(&mut s, 0, c[5], 2, true);
    play(&mut s, &[A_MOVE + c[5] as u16, A_PICK + c[4] as u16]);
    assert_eq!((s.phase, s.strength(1, c[4]), s.strength(0, c[4])), (Phase::Turn, 0, 2));
}

#[test]
fn no_settling_on_a_knight() {
    let mut s = blank(2);
    ring(&mut s, 0, TILE, 0, 2);
    give(&mut s, 0, [1, 1, 1, 1, 0, 0, 0, 0]);
    let c = corner(TILE, 1);
    assert!(s.settle_spots(0) >> c & 1 == 1);
    knight(&mut s, 0, c, 1, true);
    assert!(s.settle_spots(0) >> c & 1 == 0);
}

#[test]
fn improvements_and_metropolises() {
    let mut s = blank(2);
    give(&mut s, 0, [0, 0, 0, 0, 0, 12, 0, 0]);
    assert!(legal_in(&s, A_IMPROVE, A_STACK).is_empty()); // no city
    s.city[0] = 1;
    play(&mut s, &[A_IMPROVE, A_IMPROVE]);
    assert_eq!((s.ratio(0, CLOTH), s.ratio(0, COIN)), (4, 4));
    play(&mut s, &[A_IMPROVE]);
    assert_eq!((s.hand[0][CLOTH], s.ratio(0, CLOTH), s.ratio(0, COIN), s.ratio(0, ORE)), (6, 2, 2, 4));
    play(&mut s, &[A_IMPROVE]);
    assert_eq!(s.phase, Phase::Metropolis);
    play(&mut s, &[A_PICK]);
    assert_eq!((s.points(0), s.metro_owner[TRADE], s.hand[0][CLOTH]), (4, 0, 2));
    // Its only city is taken, so another track stops at level 3.
    s.level[0][SCIENCE] = 3;
    give(&mut s, 0, [0, 0, 0, 0, 0, 0, 9, 0]);
    assert!(!legal(&s).contains(&(A_IMPROVE + SCIENCE as u16)));
    // Level 5 takes the metropolis from someone at level 4; level 4 doesn't.
    s.level[1][TRADE] = 3;
    s.city[1] = 1 << 20;
    give(&mut s, 1, [0, 0, 0, 0, 0, 10, 0, 0]);
    (s.cur, s.actor) = (1, 1);
    play(&mut s, &[A_IMPROVE]);
    assert_eq!((s.phase, s.metro_owner[TRADE]), (Phase::Turn, 0));
    play(&mut s, &[A_IMPROVE, A_PICK + 20]);
    assert_eq!((s.points(0), s.points(1), s.metro_owner[TRADE]), (2, 4, 1));
}

#[test]
fn science_cards() {
    let mut s = blank(2);
    for k in [CRANE, ENGINEER, MEDICINE, SMITH, IRRIGATION, MINING, INVENTOR, ALCHEMIST] {
        deal(&mut s, 0, k);
    }
    let card = |k: usize| A_PLAY + k as u16;
    s.city[0] = 1;
    play(&mut s, &[card(ENGINEER), A_WALL, card(CRANE), A_IMPROVE + SCIENCE as u16]);
    assert_eq!((s.wall[0], s.level[0], s.crane), (1, [0, 1, 0], false));
    s.settle[0] = 1 << 30;
    give(&mut s, 0, COST_MEDICINE);
    play(&mut s, &[card(MEDICINE), A_CITY + 30]);
    assert_eq!((s.city[0], s.hand_total(0)), (1 | 1 << 30, 0));
    knight(&mut s, 0, 40, 1, false);
    knight(&mut s, 0, 45, 2, true);
    play(&mut s, &[card(SMITH)]);
    assert_eq!(legal(&s), [A_PROMOTE + 40, A_SKIP]); // no Fortress
    play(&mut s, &[A_PROMOTE + 40]);
    assert_eq!((s.strength(0, 40), s.phase), (2, Phase::Turn));
    // Two grain per field and two ore per mountain, settlement or city.
    let count = |t: u8| (0..TILES).filter(|&x| s.terrain[x] == t && TOPO.tile_mask[x] & s.buildings(0) != 0).count() as u8;
    let (g, o) = (count(GRAIN as u8), count(ORE as u8));
    for (k, r, n) in [(IRRIGATION, GRAIN, g), (MINING, ORE, o)] {
        if n > 0 {
            play(&mut s, &[card(k)]);
        }
        assert_eq!(s.hand[0][r], 2 * n);
    }
    play(&mut s, &[card(INVENTOR)]);
    let l = legal_in(&s, A_TILE, A_ROLL);
    assert!(l.iter().all(|&t| ![0, 2, 6, 8, 12].contains(&s.number[t])));
    let (a, b) = (l[0], *l.iter().find(|&&t| s.number[t] != s.number[l[0]]).unwrap());
    let (x, y) = (s.number[a], s.number[b]);
    play(&mut s, &[A_TILE + a as u16, A_TILE + b as u16]);
    assert_eq!((s.number[a], s.number[b]), (y, x));
    assert!(!legal(&s).iter().any(|a| (A_ALCHEMIST..A_IMPROVE).contains(a)));
    s.rolled = false;
    s.attacked = true;
    play(&mut s, &[A_ALCHEMIST + 6 * 2 + 3]); // 3 and 4
    assert_eq!((s.phase, s.prog[0][ALCHEMIST]), (Phase::Robber, 0));
}

#[test]
fn politics_cards() {
    let card = |k: usize| A_PLAY + k as u16;
    let mut s = blank(3);
    for k in [WARLORD, WEDDING, SABOTEUR, SPY, DESERTER, INTRIGUE, DIPLOMAT, BISHOP] {
        deal(&mut s, 0, k);
    }
    s.settle = [1 << 50, 1 << 20 | 1 << 22, 1 << 30, 0];
    // Wedding: two cards from players with more points only.
    give(&mut s, 1, [1, 0, 0, 0, 0, 0, 0, 3]);
    give(&mut s, 2, [0, 5, 0, 0, 0, 0, 0, 0]);
    play(&mut s, &[card(WEDDING)]);
    assert_eq!((s.phase, s.actor), (Phase::Gift, 1));
    play(&mut s, &[A_CARD, A_CARD + COIN as u16]);
    assert_eq!((s.hand[0], s.phase), ([1, 0, 0, 0, 0, 0, 0, 1], Phase::Turn));
    assert_eq!((s.lo[1][0][COIN], s.lo[2][0][COIN], s.unknown(2, 0)), (1, 0, 2)); // only player 1 saw them
    // Saboteur: half the cards of those with as many points or more.
    play(&mut s, &[card(SABOTEUR)]);
    assert_eq!(s.discard, [0, 1, 2, 0]);
    play(&mut s, &[A_CARD + COIN as u16, A_CARD + LUMBER as u16, A_CARD + LUMBER as u16]);
    assert_eq!((s.phase, s.actor), (Phase::Turn, 0)); // and the robber doesn't move
    // Spy.
    deal(&mut s, 2, CRANE);
    deal(&mut s, 2, MERCHANT);
    play(&mut s, &[card(SPY), A_SEAT + 1]); // only player 2 has any
    assert_eq!(legal(&s), [A_PROG + MERCHANT as u16, A_PROG + CRANE as u16]);
    play(&mut s, &[A_PROG + CRANE as u16]);
    assert_eq!((s.prog[0][CRANE], s.prog_total(2), s.plo[0][2][MERCHANT]), (1, 1, 1));
    // Deserter: player 1 gives up a mighty knight and player 0 puts one up without a Fortress.
    knight(&mut s, 1, 10, 3, true);
    ring(&mut s, 0, TILE, 0, 2);
    let c: Vec<usize> = (0..6).map(|k| corner(TILE, k)).collect();
    play(&mut s, &[card(DESERTER), A_SEAT, A_PICK + 10, A_KNIGHT + c[0] as u16]);
    assert_eq!((s.knights(1), s.strength(0, c[0]), s.active[0]), (0, 3, 1 << c[0]));
    // Warlord.
    knight(&mut s, 0, c[2], 1, false);
    play(&mut s, &[card(WARLORD)]);
    assert_eq!((s.defence(0), s.woke), (4, 1 << c[2]));
    // Intrigue: a knight next to player 0's road, with nowhere to go.
    knight(&mut s, 2, c[1], 3, true);
    play(&mut s, &[card(INTRIGUE), A_PICK + c[1] as u16]);
    assert_eq!((s.knights(2), s.phase), (0, Phase::Turn));
    // Diplomat: both of player 0's roads end in knights, so only player 2's are open.
    ring(&mut s, 2, 0, 0, 3);
    let d: Vec<u8> = TOPO.tile_nodes[0].to_vec();
    play(&mut s, &[card(DIPLOMAT)]);
    assert_eq!(legal_in(&s, A_UNROAD, A_SETTLE), sorted(vec![edge(d[0], d[1]), edge(d[2], d[3])]));
    let mut own = s;
    play(&mut s, &[A_UNROAD + edge(d[0], d[1]) as u16]);
    assert_eq!((s.road[2].count_ones(), s.phase), (2, Phase::Turn));
    // One of player 0's own can go somewhere else, or nowhere.
    own.knight[0] = [0; 3];
    let e = edge(c[0] as u8, c[1] as u8);
    play(&mut own, &[A_UNROAD + e as u16]);
    assert_eq!(own.phase, Phase::FreeRoad);
    assert!(legal(&own).contains(&A_SKIP) && !legal(&own).contains(&(e as u16)));
    let first = legal(&own)[0];
    play(&mut own, &[first]);
    assert_eq!((own.phase, own.road[0].count_ones()), (Phase::Turn, 2));
    // Bishop: one card from each neighbour of the robber's new tile.
    s.attacked = true;
    let t = (0..TILES).find(|&t| t != s.robber as usize && t != TILE).unwrap();
    s.settle = [0, 1 << corner(t, 0) | 1 << corner(t, 2), 1 << corner(t, 4), 0];
    let before = s.hand_total(0);
    play(&mut s, &[card(BISHOP), A_TILE + t as u16]);
    assert_eq!((s.hand_total(0), s.phase), (before + 2, Phase::Turn));
}

#[test]
fn trade_cards() {
    let card = |k: usize| A_PLAY + k as u16;
    let mut s = blank(3);
    for k in [MERCHANT, MERCHANT_FLEET, RESOURCE_MONOPOLY, TRADE_MONOPOLY, COMMERCIAL_HARBOR, MASTER_MERCHANT] {
        deal(&mut s, 0, k);
    }
    s.harbor = [GRAIN as u8; HARBORS]; // out of the way
    let t = (0..TILES).find(|&t| s.terrain[t] == WOOL as u8).unwrap();
    s.settle = [1 << corner(t, 0), 0b11 << 50, 0, 0];
    play(&mut s, &[card(MERCHANT), A_TILE + t as u16]);
    assert_eq!((s.points(0), s.ratio(0, WOOL), s.ratio(1, WOOL)), (2, 2, 4));
    give(&mut s, 1, [3, 0, 0, 0, 0, 2, 0, 0]);
    give(&mut s, 2, [1, 0, 0, 0, 0, 0, 0, 0]);
    play(&mut s, &[card(RESOURCE_MONOPOLY), A_CARD]);
    assert_eq!((s.hand[0][BRICK], s.hand[1][BRICK], s.hand[2][BRICK]), (3, 1, 0));
    play(&mut s, &[card(TRADE_MONOPOLY), A_CARD + CLOTH as u16]);
    assert_eq!((s.hand[0][CLOTH], s.hand[1][CLOTH]), (1, 1));
    // Commercial Harbor: player 1 has to give their cloth, player 2 has none and keeps nothing.
    give(&mut s, 2, [0, 0, 0, 0, 1, 0, 0, 0]);
    play(&mut s, &[card(COMMERCIAL_HARBOR), A_CARD]);
    assert_eq!((s.phase, s.actor, legal(&s)), (Phase::HarborReturn, 1, vec![A_CARD + CLOTH as u16]));
    play(&mut s, &[A_CARD + CLOTH as u16]);
    assert_eq!((s.phase, s.actor, s.victim), (Phase::HarborGive, 0, 2));
    play(&mut s, &[A_CARD]);
    assert_eq!((s.phase, s.hand[0][BRICK], s.hand[0][CLOTH], s.hand[2]), (Phase::Turn, 2, 2, [0, 0, 0, 0, 1, 0, 0, 0]));
    // Merchant Fleet: brick at 2:1 for the rest of the turn.
    play(&mut s, &[card(MERCHANT_FLEET), A_CARD, A_BANK + pair_index(BRICK, COIN)]);
    assert_eq!((s.hand[0][BRICK], s.hand[0][COIN]), (0, 1));
    // Master Merchant: two cards from someone with more points.
    assert!(!legal(&s).contains(&card(MASTER_MERCHANT))); // player 1 has as many, not more
    s.settle[1] |= 1 << 20;
    play(&mut s, &[card(MASTER_MERCHANT), A_SEAT, A_CARD, A_CARD]);
    assert_eq!((s.hand[0][BRICK], s.hand_total(1), s.phase), (2, 0, Phase::Turn));
}

#[test]
fn harbors_take_commodities() {
    let mut s = blank(2);
    s.harbor = [ORE as u8, GENERIC, LUMBER as u8, WOOL as u8, GRAIN as u8, BRICK as u8, GENERIC, GENERIC, GENERIC];
    s.settle[0] = 1 << TOPO.harbor_nodes[0][0];
    assert_eq!((s.ratio(0, ORE), s.ratio(0, COIN)), (2, 4));
    s.settle[0] |= 1 << TOPO.harbor_nodes[1][0];
    assert_eq!((s.ratio(0, ORE), s.ratio(0, COIN)), (2, 3));
}

/// Card counts, piece limits and what each player can be sure of, at every step of many games.
#[test]
fn random_games_keep_the_books_straight() {
    let mut seen = std::collections::HashSet::new();
    let mut acts = vec![false; N_ACTIONS];
    for g in 0..300u64 {
        let np = 2 + (g % 3) as u8;
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let mut s = State::new(rules(np), &mut rng);
        while !s.is_terminal() {
            seen.insert(s.phase);
            let l = legal(&s);
            assert!(!l.is_empty(), "game {g}: stuck in {:?}", s.phase);
            let unique: std::collections::HashSet<_> = l.iter().collect();
            assert_eq!(unique.len(), l.len(), "{:?}", s.phase);
            // Mostly sensible play, so that games get far, with random moves for variety.
            let kind = if rng.below(4) == 0 { KIND_RANDOM } else { KIND_GREEDY };
            let a = bot_move(kind, &s, &mut rng);
            assert!(l.contains(&a), "game {g}: {a} in {:?}", s.phase);
            acts[a as usize] = true;
            s.apply(a, &mut ch);
            let n = np as usize;
            for r in 0..CARDS {
                assert_eq!(s.bank[r] + s.hand.iter().map(|h| h[r]).sum::<u8>(), SUPPLY[r]);
            }
            for k in 0..KINDS {
                let under = (0..TRACKS).map(|t| s.under[t][..s.under_n[t] as usize].iter().filter(|&&x| x as usize == k).count() as u8).sum::<u8>();
                let out = (k == PRINTER && s.vp_card[0] != NONE8 || k == CONSTITUTION && s.vp_card[1] != NONE8) as u8;
                assert_eq!(s.fresh[k] + under + out + s.prog.iter().map(|h| h[k]).sum::<u8>(), DECK[k]);
            }
            let mut taken = 0u64;
            for p in 0..n {
                assert!(s.road[p].count_ones() <= 15 && s.wall[p].count_ones() <= 3 && s.wall[p] & !s.city[p] == 0);
                assert!(s.settle[p].count_ones() <= 5 + s.tilted[p].count_ones() && s.tilted[p] & !s.settle[p] == 0);
                assert!(s.city[p].count_ones() + s.tilted[p].count_ones() <= 4);
                assert!(s.knight[p].iter().all(|k| k.count_ones() <= 2) && s.active[p] & !s.knights(p) == 0);
                assert_eq!(s.metros(p) & !s.city[p], 0);
                for m in [s.buildings(p), s.knights(p)] {
                    assert_eq!(taken & m, 0);
                    taken |= m;
                }
                assert!(s.prog_total(p) <= 5 || p == s.cur as usize);
                assert_eq!((s.lo[p][p], s.plo[p][p]), (s.hand[p], s.prog[p]));
                for q in 0..n {
                    assert!((0..CARDS).all(|r| s.lo[p][q][r] <= s.hand[q][r]), "game {g}: sure of a card that isn't there");
                    assert!((0..KINDS).all(|k| s.plo[p][q][k] <= s.prog[q][k]), "game {g}: sure of a progress card that isn't there");
                    if np == 2 {
                        assert_eq!(s.lo[p][q], s.hand[q]);
                    }
                }
                let unknown: u8 = (0..n).filter(|&q| q != p).map(|q| s.unknown(p, q)).sum();
                assert_eq!(unknown, s.unplaced(p).iter().sum::<u8>());
            }
            if s.phase == Phase::Turn {
                assert_eq!((s.actor, s.chosen, s.dice, s.discard, s.gift), (s.cur, 0, 0, [0; 4], [0; 4]));
            }
        }
    }
    assert_eq!(seen.len(), PHASES, "some phases were never reached");
    for base in [A_UNROAD, A_WALL, A_ACTIVATE, A_PROMOTE, A_MOVE, A_CHASE] {
        assert!(acts[base as usize..base as usize + 54].iter().any(|&x| x));
    }
}

/// Swapping the cards a player can't see must not change anything that player is shown or may do,
/// nor what the hand-written player does.
#[test]
fn nothing_hidden_leaks() {
    let (mut a, mut b) = (vec![0.0; ENC_LEN], vec![0.0; ENC_LEN]);
    let mut really_different = [0; 2];
    for g in 0..90u64 {
        let np = 2 + (g % 3) as u8;
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let mut s = State::new(rules(np), &mut rng);
        while !s.is_terminal() {
            let me = s.actor as usize;
            let t = s.guess_hidden(me, &mut rng);
            really_different[0] += (t.hand != s.hand) as u32;
            really_different[1] += (t.prog != s.prog) as u32;
            s.encode(&mut a);
            t.encode(&mut b);
            assert!(a == b && a.iter().all(|x| x.is_finite()));
            assert_eq!(s.info_key(), t.info_key());
            assert_eq!(legal(&s), legal(&t));
            assert_eq!((t.hand[me], t.prog[me]), (s.hand[me], s.prog[me]));
            for p in 0..np as usize {
                assert_eq!((t.hand_total(p), t.prog_by_track(p)), (s.hand_total(p), s.prog_by_track(p)));
                assert_eq!((t.prog[p][PRINTER], t.prog[p][CONSTITUTION]), (0, 0));
            }
            for r in 0..CARDS {
                assert_eq!(t.bank[r] + t.hand.iter().map(|h| h[r]).sum::<u8>(), SUPPLY[r]);
            }
            for k in 0..KINDS {
                let held = |s: &State| s.fresh[k] + s.prog.iter().map(|h| h[k]).sum::<u8>();
                assert_eq!(held(&t), held(&s));
            }
            let seed = rng.next_u64();
            let m = bot_move(KIND_GREEDY, &s, &mut Rng::new(seed));
            assert_eq!(m, bot_move(KIND_GREEDY, &t, &mut Rng::new(seed)));
            let m = if rng.below(5) == 0 { bot_move(KIND_RANDOM, &s, &mut rng) } else { m };
            s.apply(m, &mut ch);
        }
    }
    assert!(really_different.iter().all(|&n| n > 1000), "{really_different:?}");
}

/// Different knowledge gives different fingerprints: no two inputs share a key.
#[test]
fn keys_separate_positions() {
    let mut seen = std::collections::HashMap::new();
    for g in 0..20u64 {
        seen.clear();
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let mut s = State::new(rules(2 + (g % 3) as u8), &mut rng);
        while !s.is_terminal() {
            let mut enc = vec![0.0f32; ENC_LEN];
            s.encode(&mut enc);
            if let Some(old) = seen.insert(s.info_key(), enc.clone()) {
                assert_eq!(old, enc);
            }
            let kind = if rng.below(2) == 0 { KIND_RANDOM } else { KIND_GREEDY };
            let a = bot_move(kind, &s, &mut rng);
            s.apply(a, &mut ch);
        }
    }
}

#[test]
fn numbering_round_trips() {
    for i in 0..56 {
        let (a, b) = pair_from(i);
        assert!(a != b && b < CARDS);
        assert_eq!(pair_index(a, b), i);
    }
    for t in 0..TRACKS {
        assert_eq!(DECK[kinds_of(t)].iter().sum::<u8>() as usize, DECK_SIZE);
        assert!(kinds_of(t).all(|k| track_of(k) == t));
    }
}

// ---------------------------------------------------------------- search

fn pool_config(players: u32) -> PoolConfig {
    PoolConfig {
        n_games: 1, players, target: 13, max_turns: 300, offers: 2, sims: 150, fast_sims: 0, full_frac: 1.0,
        cpuct: 1.0, fpu_reduction: 0.1, dirichlet_eps: 0.0, dirichlet_total: 10.0, temp_moves: 0, q_mix: 0.0, bot_random: 0.0,
        max_games: 0, record_samples: 0, auto_play: 0, n_threads: 1, reuse_evals: 1, seed: 1,
    }
}

/// Search with a made-up network: even priors and even win chances.
fn run(pool: &mut Pool<State>) {
    let n = pool.n_games();
    let (mut enc, mut needs, mut net) = (vec![0.0; n * ENC_LEN], vec![0; n], vec![0; n]);
    let policy = vec![0.0; n * N_ACTIONS];
    let players = pool.cfg.players as usize;
    let value: Vec<f32> = (0..n * PLAYERS).map(|i| if i % PLAYERS < players { 1.0 / players as f32 } else { 0.0 }).collect();
    while pool.select(&mut enc, &mut needs, &mut net) > 0 {
        pool.backup(&policy, &value);
    }
}

fn visits(s: &State) -> (Vec<f32>, f32) {
    let mut pool = Pool::new(pool_config(s.rules.players as u32));
    pool.set_state(0, s);
    run(&mut pool);
    let (mut n, mut q) = (vec![0.0; N_ACTIONS], vec![0.0; N_ACTIONS]);
    let v = pool.root_stats(0, &mut n, &mut q);
    (n, v)
}

#[test]
fn search_takes_a_winning_metropolis() {
    let mut s = blank(2);
    s.city[0] = 0b1111;
    s.defender[0] = 3; // 11 points
    s.level[0][TRADE] = 3;
    give(&mut s, 0, [0, 0, 0, 0, 0, 4, 0, 0]); // nothing else that leads to the win this turn
    let (n, v) = visits(&s);
    let best = (0..N_ACTIONS).max_by(|&a, &b| n[a].total_cmp(&n[b])).unwrap();
    assert!(best == A_IMPROVE as usize && v > 0.8, "{best} {v}");
}

/// Two states the searching player can't tell apart must give the same search, move for move.
#[test]
fn search_does_not_peek() {
    for (g, players) in [(1, 2), (2, 2), (3, 3), (4, 4)] {
        let (mut rng, mut ch) = (Rng::new(g), Chance::new(g));
        let mut s = State::new(rules(players), &mut rng);
        let t = loop {
            let t = s.guess_hidden(s.actor as usize, &mut rng);
            if s.turn > 20 && t.prog != s.prog && (players == 2 || t.hand != s.hand) && legal(&s).len() > 5 {
                break t;
            }
            let a = bot_move(KIND_GREEDY, &s, &mut rng);
            s.apply(a, &mut ch);
            assert!(!s.is_terminal());
        };
        assert_eq!(visits(&s), visits(&t));
    }
}

/// Self-play gives the same games however many threads run them, and its samples are sane.
#[test]
fn selfplay_samples() {
    for players in [2, 4] {
        let play = |threads| {
            let mut pool: Pool<State> = Pool::new(PoolConfig {
                n_games: 6, max_games: 6, sims: 10, fast_sims: 4, full_frac: 0.5, auto_play: 1, record_samples: 1,
                dirichlet_eps: 0.25, temp_moves: 20, max_turns: 40, n_threads: threads, ..pool_config(players)
            });
            run(&mut pool);
            let k = pool.num_samples();
            let (mut e, mut p, mut z) = (vec![0.0; k * ENC_LEN], vec![0.0; k * N_ACTIONS], vec![0.0; k * PLAYERS]);
            pool.take_samples(&mut e, &mut p, &mut z, k);
            let mut r = vec![0; 6 * RESULT_LEN];
            assert_eq!(pool.take_results(&mut r, 100), 6);
            let mut r: Vec<Vec<i32>> = r.chunks(RESULT_LEN).map(<[i32]>::to_vec).collect();
            r.sort();
            (k, r, p, z)
        };
        let (a, b) = (play(1), play(4));
        assert!(a.0 > 50);
        assert_eq!((a.0, a.1), (b.0, b.1));
        for (pi, z) in a.2.chunks(N_ACTIONS).zip(a.3.chunks(PLAYERS)) {
            assert!((pi.iter().filter(|&&x| x >= 0.0).sum::<f32>() - 1.0).abs() < 1e-4);
            assert!((z.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
    }
}
