//! What one player can know in Cities & Knights: the network's input, a fingerprint of that
//! knowledge, and random full states that fit it. The rules of `encode.rs` apply: nothing here may
//! depend on cards the player hasn't seen.

use super::*;
use crate::encode::{Hash, Writer};
use crate::mcts::Position;

pub const TILE_F: usize = 21;
pub const NODE_F: usize = 42;
pub const EDGE_F: usize = 6;
pub const PLAYER_F: usize = 101;
pub const GLOBAL_F: usize = 149;
pub const ENC_LEN: usize = TILES * TILE_F + NODES * NODE_F + EDGES * EDGE_F + PLAYERS * PLAYER_F + GLOBAL_F;

/// Every kind of action on corners, in order, and then on edges: the network has an output for each.
pub const NODE_ACTIONS: usize = ((A_TILE - A_SETTLE) / NODES as u16) as usize;
pub const EDGE_ACTIONS: usize = (A_SETTLE / EDGES as u16) as usize;

impl State {
    /// Cards of each type that o can't place: some opponent holds them, but o doesn't know who.
    pub fn unplaced(&self, o: usize) -> Cards {
        std::array::from_fn(|r| {
            let placed: u8 = (0..self.np()).filter(|&p| p != o).map(|p| self.lo[o][p][r]).sum();
            SUPPLY[r] - self.bank[r] - self.hand[o][r] - placed
        })
    }

    /// How many of p's cards o can't name.
    pub fn unknown(&self, o: usize, p: usize) -> u8 {
        self.hand_total(p) - total(&self.lo[o][p])
    }

    /// Progress cards of each colour in p's hand, which the card backs show to everyone.
    pub fn prog_by_track(&self, p: usize) -> [u8; TRACKS] {
        std::array::from_fn(|t| total(&self.prog[p][kinds_of(t)]))
    }

    /// Progress cards o can't place: never drawn, or in an opponent's hand.
    pub fn unseen_prog(&self, o: usize) -> [u8; KINDS] {
        let mut left = DECK;
        for (k, x) in left.iter_mut().enumerate() {
            *x -= self.prog[o][k] + (0..self.np()).filter(|&p| p != o).map(|p| self.plo[o][p][k]).sum::<u8>();
        }
        for t in 0..TRACKS {
            self.under[t][..self.under_n[t] as usize].iter().for_each(|&k| left[k as usize] -= 1);
        }
        left[PRINTER] -= (self.vp_card[0] != NONE8) as u8;
        left[CONSTITUTION] -= (self.vp_card[1] != NONE8) as u8;
        left
    }

    /// The position as the player to act sees it. Seats are counted from that player.
    fn write(&self, out: &mut [f32]) {
        let topo = &*TOPO;
        let (np, me) = (self.np(), self.actor as usize);
        let seats: Vec<usize> = (0..np).map(|k| self.seat(k)).collect();
        let mut w = Writer { out, at: 0 };
        let chosen = self.chosen as usize;

        for t in 0..TILES {
            w.one_hot(self.terrain[t] as usize, 6);
            for n in (2..=12).filter(|&n| n != 7) {
                w.flag(self.number[t] == n);
            }
            w.put(pips(self.number[t]) as f32 / 5.0);
            w.flag(self.robber as usize == t);
            w.flag(self.merchant as usize == t);
            w.flag(self.merchant as usize == t && self.merchant_owner as usize == me);
            w.flag(self.phase == Phase::InventorSecond && chosen == t);
        }

        // Expected yield per corner and resource, in 36ths of a card per roll.
        let mut yields = [[0u8; RES]; NODES];
        for t in (0..TILES).filter(|&t| self.terrain[t] != DESERT && t != self.robber as usize) {
            for n in topo.tile_nodes[t] {
                yields[n as usize][self.terrain[t] as usize] += pips(self.number[t]);
            }
        }
        let open = self.open_nodes();
        for n in 0..NODES {
            let on = |m: u64| m >> n & 1 == 1;
            let who = |w: &mut Writer, of: &dyn Fn(usize) -> u64| (0..PLAYERS).for_each(|k| w.flag(k < np && on(of(seats[k]))));
            who(&mut w, &|p| self.settle[p]);
            who(&mut w, &|p| self.city[p]);
            who(&mut w, &|p| self.knights(p));
            who(&mut w, &|p| self.active[p]);
            for s in 0..3 {
                w.flag((0..np).any(|p| on(self.knight[p][s])));
            }
            w.flag(on(self.woke));
            w.flag(on(self.promoted));
            w.flag((0..np).any(|p| on(self.wall[p])));
            w.flag((0..np).any(|p| on(self.tilted[p])));
            for t in 0..TRACKS {
                w.flag(self.metro_node[t] as usize == n);
            }
            let h = topo.node_harbor[n];
            w.one_hot(if h == NONE8 { usize::MAX } else { self.harbor[h as usize] as usize }, 6);
            w.flag(on(open));
            w.flag(self.phase == Phase::MoveKnight && chosen == n);
            w.flag(self.displaced.is_some_and(|d| d.from as usize == n));
            w.flag(topo.tile_mask[self.robber as usize] >> n & 1 == 1);
            w.counts(&yields[n], 5.0);
            w.flag(self.phase == Phase::SetupRoad && self.last_node as usize == n);
        }

        let open_roads = (0..np).fold(0, |m, p| m | self.open_roads(p));
        for e in 0..EDGES {
            for k in 0..PLAYERS {
                w.flag(k < np && self.road[seats[k]] >> e & 1 == 1);
            }
            w.flag(topo.coast[e]);
            w.flag(open_roads >> e & 1 == 1);
        }

        let unplaced = self.unplaced(me);
        let unplaced_sum = total(&unplaced).max(1) as f32;
        for k in 0..PLAYERS {
            if k >= np {
                (0..PLAYER_F).for_each(|_| w.put(0.0));
                continue;
            }
            let p = seats[k];
            let own = p == me;
            let known = if own { self.hand[p] } else { self.lo[me][p] };
            let unknown = if own { 0.0 } else { self.unknown(me, p) as f32 };
            w.flag(true);
            w.flag(self.cur as usize == p);
            w.put(self.points(p) as f32 / 10.0);
            w.put(self.hand_total(p) as f32 / 10.0);
            w.flag(self.hand_total(p) > self.safe_hand(p));
            w.put(self.safe_hand(p) as f32 / 10.0);
            w.counts(&known, 5.0);
            for r in 0..CARDS {
                w.put((known[r] as f32 + unknown * unplaced[r] as f32 / unplaced_sum) / 5.0);
            }
            w.counts(&self.prog_by_track(p), 2.0);
            w.counts(if own { &self.prog[p] } else { &self.plo[me][p] }, 2.0);
            w.counts(&self.level[p], 5.0);
            for t in 0..TRACKS {
                w.flag(self.level[p][t] >= 3);
                w.flag(self.metro_owner[t] as usize == p);
            }
            w.put(self.defender[p] as f32 / 3.0);
            w.flag(self.merchant_owner as usize == p);
            for c in self.vp_card {
                w.flag(c as usize == p);
            }
            w.put(self.road_len[p] as f32 / 10.0);
            w.flag(self.longest as usize == p);
            w.put((MAX_ROADS - self.road[p].count_ones()) as f32 / 15.0);
            w.put((MAX_SETTLEMENTS.saturating_sub(self.settle[p].count_ones())) as f32 / 5.0);
            w.put((MAX_CITIES - self.city[p].count_ones()) as f32 / 4.0);
            w.put((MAX_WALLS - self.wall[p].count_ones()) as f32 / 3.0);
            w.put(self.plain_cities(p).count_ones() as f32 / 4.0);
            for s in 0..3 {
                w.put((PER_STRENGTH - self.knight[p][s].count_ones()) as f32 / 2.0);
            }
            w.put(self.defence(p) as f32 / 6.0);
            w.put((0..3).map(|s| (s as u32 + 1) * self.knight[p][s].count_ones()).sum::<u32>() as f32 / 6.0);
            for r in 0..CARDS {
                w.put(self.ratio(p, r) as f32 / 4.0);
            }
            let mut income = [0u32; CARDS];
            for r in 0..RES {
                let sum = |m: u64| bits64(m).map(|n| yields[n][r] as u32).sum::<u32>();
                let cities = sum(self.city[p]);
                income[r] += sum(self.settle[p]) + cities;
                income[city_extra(r)] += cities;
            }
            for x in income {
                w.put(x as f32 / 10.0);
            }
            w.put(self.discard[p] as f32 / 5.0);
            w.put(self.gift[p] as f32 / 2.0);
            for m in [self.lose_city, self.reward, self.aqueduct] {
                w.flag(m >> p & 1 == 1);
            }
            w.flag(matches!(self.phase, Phase::SpyTake | Phase::MasterTake | Phase::HarborGive) && self.victim as usize == p);
            w.flag(self.displaced.is_some_and(|d| d.owner as usize == p));
            // Progress cards this player can expect to draw, in 36ths per roll.
            for t in 0..TRACKS {
                w.put(if self.level[p][t] > 0 { (self.level[p][t] + 1) as f32 / 6.0 } else { 0.0 });
            }
        }

        w.one_hot(self.phase as usize, PHASES);
        w.flag(self.rolled);
        w.one_hot(np - 2, 3);
        w.counts(&self.bank, 19.0);
        for t in 0..TRACKS {
            w.put(self.stack_size(t) as f32 / DECK_SIZE as f32);
        }
        w.counts(&self.unseen_prog(me), 4.0);
        // The next card of each stack, once the cards never drawn have run out.
        for t in 0..TRACKS {
            let known = self.under_n[t] > 0 && total(&self.fresh[kinds_of(t)]) == 0;
            w.put(if known { (self.under[t][0] as usize - kinds_of(t).start + 1) as f32 / 10.0 } else { 0.0 });
        }
        w.one_hot(self.ship as usize, SHIP_STEPS as usize);
        w.flag(self.attacked);
        let defence: u8 = (0..np).map(|p| self.defence(p)).sum();
        w.put(self.barbarians() as f32 / 10.0);
        w.put(defence as f32 / 10.0);
        w.flag(self.barbarians() > defence);
        w.put(self.turn as f32 / 100.0);
        w.put(self.rules.target as f32 / 10.0);
        w.put(self.free_roads as f32 / 2.0);
        w.put(self.promotes as f32 / 2.0);
        w.flag(self.crane);
        w.put(self.take as f32 / 2.0);
        for r in 0..CARDS {
            w.flag(self.fleet >> r & 1 == 1);
        }
        w.one_hot(if self.dice == 0 { usize::MAX } else { self.dice as usize - 2 }, 11);
        w.one_hot(if self.phase == Phase::Metropolis { chosen } else { usize::MAX }, TRACKS);
        // The knight a Deserter's player puts up, or the one that was pushed away.
        let knight = match (self.phase, self.displaced) {
            (Phase::PlaceKnight, _) => Some((chosen, self.chosen_active)),
            (_, Some(d)) => Some((d.strength as usize, d.active)),
            _ => None,
        };
        w.one_hot(knight.map_or(usize::MAX, |k| k.0), 3);
        w.flag(knight.is_some_and(|k| k.1));
        w.flag(self.robber_due);
        w.flag(self.ending);
        w.put((self.rules.offers - self.offers_made) as f32 / 3.0);
        for (r, n) in [self.give, self.get] {
            for x in 0..CARDS as u8 {
                w.put(if x == r { n as f32 / 2.0 } else { 0.0 });
            }
        }
        for k in 1..PLAYERS {
            w.flag(k < np && self.accepted >> seats[k] & 1 == 1);
        }
        // Level 5 in a track settles its metropolis for good.
        for t in 0..TRACKS {
            let o = self.metro_owner[t];
            w.flag(o != NONE8 && self.level[o as usize][t] == TOP_LEVEL);
        }
        assert_eq!(w.at, ENC_LEN);
    }
}

impl Position for State {
    const N_ACTIONS: usize = super::N_ACTIONS;
    const ENC_LEN: usize = ENC_LEN;

    fn deal(rules: Rules, rng: &mut Rng) -> State {
        State::new(rules, rng)
    }
    fn rules(&self) -> &Rules {
        &self.rules
    }
    fn actor(&self) -> usize {
        self.actor as usize
    }
    fn cur(&self) -> usize {
        self.cur as usize
    }
    fn turn(&self) -> usize {
        self.turn as usize
    }
    fn winner(&self) -> i8 {
        self.winner
    }
    fn points(&self, p: usize) -> u8 {
        State::points(self, p)
    }
    fn legal(&self, out: &mut Vec<u16>) {
        State::legal(self, out)
    }
    fn apply(&mut self, a: u16, ch: &mut Chance) {
        State::apply(self, a, ch)
    }
    fn encode(&self, out: &mut [f32]) {
        self.write(out)
    }

    fn info_key(&self) -> u64 {
        let me = self.actor as usize;
        let mut h = Hash(0x9E37_79B9_7F4A_7C15);
        for p in 0..self.np() {
            for m in [self.settle[p], self.city[p], self.tilted[p], self.wall[p], self.active[p]] {
                h.add(m);
            }
            self.knight[p].iter().for_each(|&k| h.add(k));
            h.add(self.road[p] as u64);
            h.add((self.road[p] >> 64) as u64);
            h.bytes(if p == me { &self.hand[p] } else { &self.lo[me][p] });
            h.bytes(if p == me { &self.prog[p] } else { &self.plo[me][p] });
            h.bytes(&self.prog_by_track(p));
            h.bytes(&self.level[p]);
            h.bytes(&[self.hand_total(p), self.defender[p], self.discard[p], self.gift[p]]);
        }
        h.add(self.woke);
        h.add(self.promoted);
        h.bytes(&self.number); // the Inventor moves them
        h.bytes(&self.bank);
        for t in 0..TRACKS {
            h.bytes(&self.under[t][..self.under_n[t] as usize]);
        }
        h.bytes(&[self.under_n, self.metro_owner, self.metro_node].concat());
        h.bytes(&[self.vp_card[0], self.vp_card[1], self.merchant, self.merchant_owner, self.longest, self.robber, self.ship]);
        h.bytes(&[self.attacked as u8, self.phase as u8, self.cur, self.actor, self.rolled as u8, self.setup_i, self.last_node]);
        h.bytes(&[self.dice, self.lose_city, self.reward, self.aqueduct, self.robber_due as u8, self.ending as u8]);
        if let Some(d) = self.displaced {
            h.bytes(&[1, d.owner, d.from, d.strength, d.active as u8]);
        }
        h.bytes(&[self.free_roads, self.promotes, self.crane as u8, self.fleet]);
        h.bytes(&[self.chosen, self.chosen_active as u8, self.victim, self.take]);
        h.bytes(&[self.offers_made, self.give.0, self.give.1, self.get.0, self.get.1, self.accepted]);
        h.add(self.turn as u64);
        h.0
    }

    fn guess_hidden(&self, o: usize, rng: &mut Rng) -> State {
        let mut s = *self;
        let mut cards = self.unplaced(o);
        let mut unseen = self.unseen_prog(o);
        // Points are revealed when drawn, so nobody holds them.
        let points = [unseen[PRINTER], unseen[CONSTITUTION]];
        (unseen[PRINTER], unseen[CONSTITUTION]) = (0, 0);
        for p in (0..self.np()).filter(|&p| p != o) {
            s.hand[p] = self.lo[o][p];
            for _ in 0..self.unknown(o, p) {
                let r = draw(&cards, rng);
                cards[r] -= 1;
                s.hand[p][r] += 1;
            }
            s.prog[p] = self.plo[o][p];
            for (t, n) in self.prog_by_track(p).into_iter().enumerate() {
                let kinds = kinds_of(t);
                for _ in total(&self.plo[o][p][kinds.clone()])..n {
                    let k = kinds.start + draw(&unseen[kinds.clone()], rng);
                    unseen[k] -= 1;
                    s.prog[p][k] += 1;
                }
            }
            // For other observers, a guessed hand can't hold fewer than they are sure of.
            for q in 0..PLAYERS {
                for r in 0..CARDS {
                    s.lo[q][p][r] = s.lo[q][p][r].min(s.hand[p][r]);
                }
                for k in 0..KINDS {
                    s.plo[q][p][k] = s.plo[q][p][k].min(s.prog[p][k]);
                }
            }
            s.lo[p][p] = s.hand[p];
            s.plo[p][p] = s.prog[p];
        }
        (unseen[PRINTER], unseen[CONSTITUTION]) = (points[0], points[1]);
        s.fresh = unseen;
        s
    }

    fn bot_move(&self, kind: u8, rng: &mut Rng) -> u16 {
        bot::bot_move(kind, self, rng)
    }
}
