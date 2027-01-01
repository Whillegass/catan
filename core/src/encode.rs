//! What one player can know: the network's input, a fingerprint of that knowledge, and random
//! full states that fit it.
//!
//! Nothing here may depend on cards the player hasn't seen. The tests check that by swapping the
//! hidden cards around and comparing.

use crate::board::*;
use crate::game::*;
use crate::rng::Rng;

pub const TILE_F: usize = 18;
pub const NODE_F: usize = 20;
pub const EDGE_F: usize = 5;
pub const PLAYER_F: usize = 45;
pub const GLOBAL_F: usize = 43;
pub const ENC_LEN: usize = TILES * TILE_F + NODES * NODE_F + EDGES * EDGE_F + PLAYERS * PLAYER_F + GLOBAL_F;

pub(crate) struct Writer<'a> {
    pub out: &'a mut [f32],
    pub at: usize,
}

impl Writer<'_> {
    pub fn put(&mut self, v: f32) {
        self.out[self.at] = v;
        self.at += 1;
    }
    pub fn flag(&mut self, b: bool) {
        self.put(b as u8 as f32);
    }
    pub fn one_hot(&mut self, i: usize, n: usize) {
        (0..n).for_each(|k| self.flag(k == i));
    }
    pub fn counts(&mut self, c: &[u8], scale: f32) {
        c.iter().for_each(|&x| self.put(x as f32 / scale));
    }
}

impl State {
    /// Cards of each type that o can't place: they are in some opponent's hand, but o doesn't
    /// know whose.
    pub fn unplaced(&self, o: usize) -> [u8; RES] {
        std::array::from_fn(|r| {
            let placed: u8 = (0..self.np()).filter(|&p| p != o).map(|p| self.lo[o][p][r]).sum();
            BANK_EACH - self.bank[r] - self.hand[o][r] - placed
        })
    }

    /// How many of p's cards o can't name.
    pub fn unknown(&self, o: usize, p: usize) -> u8 {
        self.hand_total(p) - self.lo[o][p].iter().sum::<u8>()
    }

    /// Development cards o hasn't seen: in the deck or in opponents' hands.
    pub fn unseen_dev(&self, o: usize) -> [u8; 5] {
        std::array::from_fn(|t| DEV_TOTAL[t] - self.played[t] - self.dev[o][t])
    }

    /// The position as the player to act sees it. Seats are counted from that player.
    pub fn encode(&self, out: &mut [f32]) {
        let topo = &*TOPO;
        let (np, me) = (self.np(), self.actor as usize);
        let seats: Vec<usize> = (0..np).map(|k| self.seat(k)).collect();
        let mut w = Writer { out, at: 0 };

        for t in 0..TILES {
            w.one_hot(self.terrain[t] as usize, 6);
            for n in (2..=12).filter(|&n| n != 7) {
                w.flag(self.number[t] == n);
            }
            w.put(pips(self.number[t]) as f32 / 5.0);
            w.flag(self.robber as usize == t);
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
            for k in 0..PLAYERS {
                w.flag(k < np && self.settle[seats[k]] >> n & 1 == 1);
            }
            for k in 0..PLAYERS {
                w.flag(k < np && self.city[seats[k]] >> n & 1 == 1);
            }
            let h = topo.node_harbor[n];
            w.one_hot(if h == NONE8 { usize::MAX } else { self.harbor[h as usize] as usize }, 6);
            w.flag(open >> n & 1 == 1);
            w.counts(&yields[n], 5.0);
        }

        for e in 0..EDGES {
            for k in 0..PLAYERS {
                w.flag(k < np && self.road[seats[k]] >> e & 1 == 1);
            }
            w.flag(topo.coast[e]);
        }

        let unplaced = self.unplaced(me);
        let unplaced_sum = unplaced.iter().sum::<u8>().max(1) as f32;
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
            w.put(self.public_points(p) as f32 / 10.0);
            w.put(if own { self.points(p) } else { self.public_points(p) } as f32 / 10.0);
            w.put(self.hand_total(p) as f32 / 10.0);
            w.flag(self.hand_total(p) > 7);
            w.counts(&known, 5.0);
            for r in 0..RES {
                w.put((known[r] as f32 + unknown * unplaced[r] as f32 / unplaced_sum) / 5.0);
            }
            w.put(self.dev_total(p) as f32 / 5.0);
            w.counts(&if own { self.dev[p] } else { [0; 5] }, 3.0);
            w.counts(&if own && self.cur as usize == p { self.dev_new } else { [0; 5] }, 3.0);
            w.put(self.knights[p] as f32 / 5.0);
            w.put(self.road_len[p] as f32 / 10.0);
            w.flag(self.longest as usize == p);
            w.flag(self.army as usize == p);
            w.put((MAX_ROADS - self.road[p].count_ones()) as f32 / 15.0);
            w.put((MAX_SETTLEMENTS - self.settle[p].count_ones()) as f32 / 5.0);
            w.put((MAX_CITIES - self.city[p].count_ones()) as f32 / 4.0);
            for r in 0..RES {
                w.put(self.ratio(p, r) as f32 / 4.0);
            }
            let mut income = [0u32; RES];
            for (r, x) in income.iter_mut().enumerate() {
                *x = bits64(self.settle[p]).map(|n| yields[n][r] as u32).sum::<u32>()
                    + bits64(self.city[p]).map(|n| 2 * yields[n][r] as u32).sum::<u32>();
            }
            for x in income {
                w.put(x as f32 / 10.0);
            }
            w.put(self.discard[p] as f32 / 5.0);
        }

        let phase = match self.phase {
            Phase::SetupSettle => 0,
            Phase::SetupRoad => 1,
            Phase::Turn => 2 + self.rolled as usize,
            Phase::Discard => 4,
            Phase::Robber => 5,
            Phase::Steal => 6,
            Phase::FreeRoad => 7,
            Phase::Respond => 8,
            Phase::Confirm => 9,
        };
        w.one_hot(phase, 10);
        w.one_hot(np - 2, 3);
        w.counts(&self.bank, 19.0);
        w.put(self.deck.iter().sum::<u8>() as f32 / 25.0);
        w.counts(&self.unseen_dev(me), 14.0);
        w.flag(self.dev_played);
        w.put(self.turn as f32 / 100.0);
        w.put(self.rules.target as f32 / 10.0);
        w.put(self.free_roads as f32 / 2.0);
        w.put((self.rules.offers - self.offers_made) as f32 / 3.0);
        for (r, n) in [self.give, self.get] {
            for x in 0..RES as u8 {
                w.put(if x == r { n as f32 / 2.0 } else { 0.0 });
            }
        }
        for k in 1..PLAYERS {
            w.flag(k < np && self.accepted >> seats[k] & 1 == 1);
        }
        w.flag(self.phase == Phase::SetupSettle && self.setup_i as usize >= np);
        assert_eq!(w.at, ENC_LEN);
    }

    /// Fingerprint of everything the player to act knows. Positions that player can't tell apart
    /// get the same number. Only meaningful within one game, since the board itself is left out.
    pub fn info_key(&self) -> u64 {
        let me = self.actor as usize;
        let mut h = Hash(0x9E37_79B9_7F4A_7C15);
        for p in 0..self.np() {
            h.add(self.settle[p]);
            h.add(self.city[p]);
            h.add(self.road[p] as u64);
            h.add((self.road[p] >> 64) as u64);
            let known = if p == me { &self.hand[p] } else { &self.lo[me][p] };
            h.bytes(known);
            h.bytes(&[self.hand_total(p), self.dev_total(p), self.knights[p], self.discard[p]]);
        }
        h.bytes(&self.dev[me]);
        h.bytes(&if self.cur == self.actor { self.dev_new } else { [0; 5] });
        h.bytes(&self.played);
        h.bytes(&self.bank);
        h.bytes(&[self.longest, self.army, self.robber, self.phase as u8, self.cur, self.actor]);
        h.bytes(&[self.rolled as u8, self.dev_played as u8, self.setup_i, self.free_roads, self.offers_made, self.accepted]);
        h.bytes(&[self.give.0, self.give.1, self.get.0, self.get.1]);
        h.add(self.turn as u64 | (if self.phase == Phase::SetupRoad { self.last_node } else { 0 } as u64) << 16);
        h.0
    }

    /// A full state that player o could be in: the same public facts and the same cards for o, with
    /// the cards o can't see dealt out at random.
    pub fn guess_hidden(&self, o: usize, rng: &mut Rng) -> State {
        let mut s = *self;
        for _ in 0..8 {
            s = self.deal_hidden(o, rng);
            // An opponent who could already have won on their own turn would have.
            if s.points(s.cur as usize) < s.rules.target || s.cur as usize == o {
                break;
            }
        }
        s
    }

    fn deal_hidden(&self, o: usize, rng: &mut Rng) -> State {
        let mut s = *self;
        let mut cards = self.unplaced(o);
        let mut unseen = self.unseen_dev(o);
        for p in (0..self.np()).filter(|&p| p != o) {
            s.hand[p] = self.lo[o][p];
            for _ in 0..self.unknown(o, p) {
                let r = draw(&cards, rng);
                cards[r] -= 1;
                s.hand[p][r] += 1;
            }
            // For other observers, a guessed hand can't hold fewer than they are sure of.
            for q in 0..PLAYERS {
                for r in 0..RES {
                    s.lo[q][p][r] = s.lo[q][p][r].min(s.hand[p][r]);
                }
            }
            s.lo[p][p] = s.hand[p];
            let fresh: u8 = if p == self.cur as usize { self.dev_new.iter().sum() } else { 0 };
            s.dev[p] = [0; 5];
            if p == self.cur as usize {
                s.dev_new = [0; 5];
            }
            for i in 0..self.dev_total(p) {
                let t = draw(&unseen, rng);
                unseen[t] -= 1;
                s.dev[p][t] += 1;
                if i < fresh {
                    s.dev_new[t] += 1;
                }
            }
        }
        s.deck = unseen;
        s
    }
}

pub(crate) struct Hash(pub u64);

impl Hash {
    pub fn add(&mut self, x: u64) {
        let mut z = (self.0 ^ x).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
    pub fn bytes(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(w));
        }
    }
}
