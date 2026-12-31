//! Rule checks on small set positions, then invariants over many random games.
use ccore::board::*;
use ccore::bot::*;
use ccore::encode::ENC_LEN;
use ccore::game::*;
use ccore::rng::Rng;

fn rules(players: u8) -> Rules {
    Rules { players, target: 10, max_turns: 300, offers: if players > 2 { 2 } else { 0 } }
}

/// A board past set-up with nothing on it, first player to act after rolling.
fn blank(players: u8) -> State {
    let mut s = State::new(rules(players), &mut Rng::new(1));
    s.phase = Phase::Turn;
    s.rolled = true;
    s
}

fn give(s: &mut State, p: usize, cards: [u8; 5]) {
    for r in 0..5 {
        s.hand[p][r] += cards[r];
        s.bank[r] -= cards[r];
        for o in 0..PLAYERS {
            s.lo[o][p][r] += cards[r];
        }
    }
}

fn legal(s: &State) -> Vec<u16> {
    let mut v = Vec::new();
    s.legal(&mut v);
    v
}

fn edge(a: u8, b: u8) -> usize {
    (0..EDGES).find(|&e| TOPO.edge_nodes[e].contains(&a) && TOPO.edge_nodes[e].contains(&b)).unwrap()
}

/// Put roads for p along the corners of a tile, `n` of them, from corner `from`.
fn ring(s: &mut State, p: usize, tile: usize, from: usize, n: usize) {
    let c = TOPO.tile_nodes[tile];
    for k in 0..n {
        s.road[p] |= 1 << edge(c[(from + k) % 6], c[(from + k + 1) % 6]);
    }
}

#[test]
fn setup_order_and_starting_cards() {
    let mut s = State::new(rules(3), &mut Rng::new(5));
    let mut ch = Chance::new(5);
    let mut order = vec![];
    while matches!(s.phase, Phase::SetupSettle | Phase::SetupRoad) {
        if s.phase == Phase::SetupSettle {
            order.push(s.actor);
        }
        let a = legal(&s)[0];
        s.apply(a, &mut ch);
    }
    assert_eq!(order, [0, 1, 2, 2, 1, 0]);
    assert_eq!((s.cur, s.rolled), (0, false));
    for p in 0..3 {
        assert_eq!((s.settle[p].count_ones(), s.road[p].count_ones()), (2, 2));
        assert!((1..=3).contains(&s.hand_total(p)));
    }
}

#[test]
fn distance_rule_and_connection() {
    let mut s = blank(2);
    let c = TOPO.tile_nodes[9];
    s.settle[0] = 1 << c[0];
    ring(&mut s, 0, 9, 0, 2);
    give(&mut s, 0, [1, 1, 1, 1, 0]);
    let spots: Vec<u16> = legal(&s).into_iter().filter(|a| (A_SETTLE..A_CITY).contains(a)).collect();
    assert_eq!(spots, [A_SETTLE + c[2] as u16]); // c[1] is next to the settlement
    s.settle[1] = 1 << c[3];
    assert_eq!(s.settle_spots(0), 0); // now c[2] is next to one too
}

#[test]
fn roads_stop_at_other_buildings() {
    let mut s = blank(2);
    let c = TOPO.tile_nodes[9];
    ring(&mut s, 0, 9, 0, 2);
    let beyond = edge(c[2], c[3]);
    assert!(s.road_spots(0) >> beyond & 1 == 1);
    s.settle[1] = 1 << c[2];
    assert!(s.road_spots(0) >> beyond & 1 == 0);
}

#[test]
fn longest_road_shapes_ties_and_breaks() {
    let mut s = blank(3);
    ring(&mut s, 0, 9, 0, 4);
    s.update_longest();
    assert_eq!((s.road_len[0], s.longest), (4, NONE8));
    ring(&mut s, 0, 9, 0, 6);
    s.update_longest();
    assert_eq!((s.road_len[0], s.longest), (6, 0)); // a full loop counts every road
    ring(&mut s, 1, 0, 0, 6);
    s.update_longest();
    assert_eq!((s.road_len[1], s.longest), (6, 0)); // tied: the holder keeps it
    // A branch off the loop makes 7.
    let c = TOPO.tile_nodes[0];
    let spur = TOPO.node_edges[c[3] as usize].into_iter().find(|&e| s.road[1] >> e & 1 == 0).unwrap();
    s.road[1] |= 1 << spur;
    s.update_longest();
    assert_eq!((s.road_len[1], s.longest), (7, 1));
    // Player 2 builds on the junction, which leaves a loop of 6 that can't be passed through there.
    s.settle[2] = 1 << c[3];
    s.update_longest();
    assert_eq!(s.road_len[1], 6);
    assert_eq!(s.longest, 1); // tied with player 0, so player 1 keeps it
    // Drop the holder below a tie of the others: nobody has it.
    s.road[1] = 0;
    ring(&mut s, 2, 18, 0, 6);
    s.update_longest();
    assert_eq!((s.road_len[0], s.road_len[2], s.longest), (6, 6, NONE8));
}

#[test]
fn production_and_bank_shortage() {
    let mut s = blank(2);
    let t = (0..TILES).find(|&t| s.number[t] == 8).unwrap();
    let r = s.terrain[t] as usize;
    let other = (0..TILES).find(|&u| u != t && s.number[u] == 8).unwrap();
    let c = TOPO.tile_nodes[t];
    s.settle[0] = 1 << c[0];
    s.city[1] = 1 << c[2];
    s.city[0] = 0;
    // Take away whatever the other 8 would add.
    s.number[other] = 0;
    s.roll(8);
    assert_eq!((s.hand[0][r], s.hand[1][r]), (1, 2));
    s.bank[r] = 2; // three are due
    s.roll(8);
    assert_eq!((s.hand[0][r], s.hand[1][r], s.bank[r]), (1, 2, 2));
    s.settle[0] = 0;
    s.bank[r] = 1; // only one player is due any: they take what is left
    s.roll(8);
    assert_eq!((s.hand[1][r], s.bank[r]), (3, 0));
    s.bank[r] = 5;
    s.robber = t as u8;
    s.roll(8);
    assert_eq!(s.hand[1][r], 3);
}

#[test]
fn seven_makes_players_discard_half_rounded_down() {
    let mut s = blank(2);
    let mut ch = Chance::new(0);
    s.rolled = false;
    give(&mut s, 0, [7, 0, 0, 0, 0]);
    give(&mut s, 1, [0, 5, 4, 0, 0]);
    s.roll(7);
    assert_eq!((s.phase, s.actor, s.discard), (Phase::Discard, 1, [0, 4, 0, 0]));
    for _ in 0..4 {
        s.apply(A_DISCARD + LUMBER as u16, &mut ch);
    }
    assert_eq!((s.phase, s.actor, s.hand[1]), (Phase::Robber, 0, [0, 1, 4, 0, 0]));
    let l = legal(&s);
    assert_eq!(l.len(), 18);
    assert!(!l.contains(&(A_ROBBER + s.robber as u16)));
}

#[test]
fn robber_steals_from_neighbours_with_cards() {
    let mut s = blank(3);
    let mut ch = Chance::new(0);
    let t = (0..TILES).find(|&t| t != s.robber as usize).unwrap();
    let c = TOPO.tile_nodes[t];
    s.settle = [1 << c[0], 1 << c[2], 1 << c[4], 0];
    give(&mut s, 1, [0, 0, 0, 0, 2]);
    s.phase = Phase::Robber;
    let mut one = s;
    one.apply(A_ROBBER + t as u16, &mut ch);
    assert_eq!((one.phase, one.hand[0][ORE], one.hand[1][ORE]), (Phase::Turn, 1, 1));
    give(&mut s, 2, [1, 0, 0, 0, 0]);
    s.apply(A_ROBBER + t as u16, &mut ch);
    assert_eq!((s.phase, legal(&s)), (Phase::Steal, vec![A_STEAL, A_STEAL + 1]));
    s.apply(A_STEAL + 1, &mut ch);
    assert_eq!(s.hand[0], [1, 0, 0, 0, 0]);
}

#[test]
fn development_cards() {
    let mut s = blank(3);
    let mut ch = Chance::new(0);
    give(&mut s, 0, COST_DEV);
    s.deck = [1, 0, 0, 0, 0];
    s.apply(A_BUY, &mut ch);
    assert_eq!(s.dev[0][KNIGHT], 1);
    assert!(!legal(&s).contains(&A_KNIGHT)); // bought this turn
    s.dev[0] = [2, 0, 1, 1, 0];
    s.dev_new = [0; 5];
    s.rolled = false;
    assert!(legal(&s).contains(&A_KNIGHT)); // allowed before the dice
    give(&mut s, 1, [3, 0, 0, 0, 0]);
    give(&mut s, 2, [2, 1, 0, 0, 0]);
    s.apply(A_MONOPOLY + BRICK as u16, &mut ch);
    assert_eq!((s.hand[0][BRICK], s.hand[1], s.hand[2]), (5, [0; 5], [0, 1, 0, 0, 0]));
    assert_eq!(legal(&s), [A_ROLL]); // one per turn
    s.dev_played = false;
    s.apply(A_PLENTY + 14, &mut ch);
    assert_eq!(s.hand[0][ORE], 2);
}

#[test]
fn largest_army_needs_three_then_more() {
    let mut s = blank(2);
    let mut ch = Chance::new(0);
    s.knights = [2, 3, 0, 0];
    s.army = 1;
    s.dev[0][KNIGHT] = 2;
    for want in [1, 0] {
        s.phase = Phase::Turn;
        s.dev_played = false;
        s.apply(A_KNIGHT, &mut ch);
        assert_eq!(s.army, want);
    }
    let mut s = blank(2);
    s.dev[0][KNIGHT] = 3;
    for want in [NONE8, NONE8, 0] {
        s.phase = Phase::Turn;
        s.dev_played = false;
        s.apply(A_KNIGHT, &mut ch);
        assert_eq!(s.army, want);
    }
}

#[test]
fn road_building_places_what_it_can() {
    let mut s = blank(2);
    let mut ch = Chance::new(0);
    s.dev[0][ROAD_BUILDING] = 1;
    assert!(!legal(&s).contains(&A_ROADS)); // nowhere to build
    // 14 roads down: one piece left.
    let mut n = 0;
    let mut at = s.road[0];
    s.settle[0] = 1 << TOPO.tile_nodes[9][0];
    while n < 14 {
        s.road[0] = at;
        at |= 1 << s.road_spots(0).trailing_zeros();
        n += 1;
    }
    s.road[0] = at;
    assert_eq!(s.road[0].count_ones(), 14);
    s.apply(A_ROADS, &mut ch);
    let a = legal(&s)[0];
    s.apply(a, &mut ch);
    assert_eq!((s.phase, s.road[0].count_ones()), (Phase::Turn, 15));
    assert_eq!(s.road_spots(0), 0);
}

#[test]
fn bank_and_harbor_trades() {
    let mut s = blank(2);
    let mut ch = Chance::new(0);
    s.harbor = [BRICK as u8, GENERIC, LUMBER as u8, WOOL as u8, GRAIN as u8, ORE as u8, GENERIC, GENERIC, GENERIC];
    give(&mut s, 0, [3, 4, 0, 0, 0]);
    let brick_for_ore = A_BANK + pair_index(BRICK, ORE);
    assert!(!legal(&s).contains(&brick_for_ore));
    s.settle[0] = 1 << TOPO.harbor_nodes[1][0];
    assert_eq!((s.ratio(0, BRICK), s.ratio(0, ORE)), (3, 3));
    s.city[0] = 1 << TOPO.harbor_nodes[0][1];
    assert_eq!((s.ratio(0, BRICK), s.ratio(0, ORE)), (2, 3));
    s.apply(brick_for_ore, &mut ch);
    assert_eq!(s.hand[0], [1, 4, 0, 0, 1]);
}

#[test]
fn player_trades() {
    let mut s = blank(4);
    let mut ch = Chance::new(0);
    give(&mut s, 0, [2, 0, 0, 0, 0]);
    give(&mut s, 2, [0, 0, 0, 0, 1]);
    give(&mut s, 3, [0, 0, 0, 0, 1]);
    s.apply(A_OFFER + 20 + pair_index(BRICK, ORE), &mut ch); // two brick for one ore
    assert_eq!((s.phase, s.actor), (Phase::Respond, 1));
    assert_eq!(legal(&s), [A_DECLINE]);
    s.apply(A_DECLINE, &mut ch);
    s.apply(A_ACCEPT, &mut ch);
    s.apply(A_ACCEPT, &mut ch);
    assert_eq!((s.phase, s.actor), (Phase::Confirm, 0));
    assert_eq!(legal(&s), [A_CONFIRM + 1, A_CONFIRM + 2, A_CANCEL]);
    s.apply(A_CONFIRM + 2, &mut ch);
    assert_eq!((s.hand[0], s.hand[3], s.hand[2]), ([0, 0, 0, 0, 1], [2, 0, 0, 0, 0], [0, 0, 0, 0, 1]));
    assert_eq!((s.phase, s.actor), (Phase::Turn, 0));
}

#[test]
fn win_only_on_own_turn() {
    let mut s = blank(2);
    let mut ch = Chance::new(0);
    s.city[1] = 0b1111; // positions don't matter here
    s.dev[1][VICTORY] = 2;
    s.apply(A_END, &mut ch);
    assert_eq!(s.winner, 1); // already there when the turn starts
    let mut s = blank(2);
    s.city[1] = 0b1111;
    s.dev[1][VICTORY] = 2;
    s.settle[0] = 1 << 40;
    give(&mut s, 0, COST_CITY);
    s.apply(A_CITY + 40, &mut ch);
    assert_eq!(s.winner, ONGOING);
}

/// Card counts, piece limits and what each player can be sure of, at every step of many games.
#[test]
fn random_games_keep_the_books_straight() {
    for g in 0..400u64 {
        let np = 2 + (g % 3) as u8;
        let kind = if g % 2 == 0 { KIND_RANDOM } else { KIND_GREEDY };
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let mut s = State::new(rules(np), &mut rng);
        while !s.is_terminal() {
            let a = bot_move(kind, &s, &mut rng);
            assert!(s.is_legal(a), "game {g}: {a} in {:?}", s.phase);
            s.apply(a, &mut ch);
            for r in 0..5 {
                assert_eq!(s.bank[r] + s.hand.iter().map(|h| h[r]).sum::<u8>(), BANK_EACH);
                assert_eq!(s.deck[r] + s.played[r] + s.dev.iter().map(|h| h[r]).sum::<u8>(), DEV_TOTAL[r]);
            }
            for p in 0..np as usize {
                assert!(s.road[p].count_ones() <= 15 && s.settle[p].count_ones() <= 5 && s.city[p].count_ones() <= 4);
                assert_eq!(s.lo[p][p], s.hand[p]);
                for q in 0..np as usize {
                    assert!((0..5).all(|r| s.lo[p][q][r] <= s.hand[q][r]), "game {g}: sure of a card that isn't there");
                    if np == 2 {
                        assert_eq!(s.lo[p][q], s.hand[q]); // with two players every card is seen
                    }
                }
                let unknown: u8 = (0..np as usize).filter(|&q| q != p).map(|q| s.unknown(p, q)).sum();
                assert_eq!(unknown, s.unplaced(p).iter().sum::<u8>());
            }
            for x in 0..NODES {
                if s.all_buildings() >> x & 1 == 1 {
                    assert_eq!(s.all_buildings() & TOPO.node_adj[x], 0);
                }
            }
        }
    }
}

/// Swapping the cards a player can't see must not change anything that player is shown or may do,
/// nor what a baseline bot does.
#[test]
fn nothing_hidden_leaks() {
    let (mut a, mut b) = (vec![0.0; ENC_LEN], vec![0.0; ENC_LEN]);
    let mut really_different = 0;
    for g in 0..150u64 {
        let np = 2 + (g % 3) as u8;
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let mut s = State::new(rules(np), &mut rng);
        while !s.is_terminal() {
            let me = s.actor as usize;
            let t = s.guess_hidden(me, &mut rng);
            really_different += (t.hand != s.hand || t.dev != s.dev) as u32;
            s.encode(&mut a);
            t.encode(&mut b);
            assert_eq!(a, b);
            assert_eq!(s.info_key(), t.info_key());
            assert_eq!(legal(&s), legal(&t));
            assert_eq!((t.hand[me], t.dev[me]), (s.hand[me], s.dev[me]));
            for p in 0..np as usize {
                assert_eq!((t.hand_total(p), t.dev_total(p)), (s.hand_total(p), s.dev_total(p)));
            }
            for r in 0..5 {
                assert_eq!(t.bank[r] + t.hand.iter().map(|h| h[r]).sum::<u8>(), BANK_EACH);
                assert_eq!(t.deck[r] + t.played[r] + t.dev.iter().map(|h| h[r]).sum::<u8>(), DEV_TOTAL[r]);
            }
            let seed = rng.next_u64();
            let m = bot_move(KIND_GREEDY, &s, &mut Rng::new(seed));
            assert_eq!(m, bot_move(KIND_GREEDY, &t, &mut Rng::new(seed)));
            s.apply(m, &mut ch);
        }
    }
    assert!(really_different > 1000, "{really_different}");
}

/// Different knowledge gives different fingerprints: no two inputs share a key.
#[test]
fn keys_separate_positions() {
    let mut seen = std::collections::HashMap::new();
    for g in 0..40u64 {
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
            let a = bot_move(KIND_RANDOM, &s, &mut rng);
            s.apply(a, &mut ch);
        }
    }
}

#[test]
fn trade_numbering_round_trips() {
    for i in 0..20 {
        let (a, b) = pair_from(i);
        assert!(a != b && b < 5);
        assert_eq!(pair_index(a, b), i);
    }
    let pairs: std::collections::HashSet<_> = (0..15).map(plenty_from).collect();
    assert_eq!(pairs.len(), 15);
    assert!(pairs.iter().all(|&(a, b)| a <= b && b < 5));
}
