//! Catan base-game rules for 2 to 4 players. RULES.md lists the rule choices and their sources.
//!
//! `State` holds the whole truth, including hidden cards. What one player may know is worked out
//! from it in `encode.rs`; `lo` below is the bookkeeping that makes that possible.

use crate::board::*;
use crate::rng::Rng;

pub const PLAYERS: usize = 4;
pub const RES: usize = 5;
pub const BANK_EACH: u8 = 19;
pub const MAX_ROADS: u32 = 15;
pub const MAX_SETTLEMENTS: u32 = 5;
pub const MAX_CITIES: u32 = 4;

/// Development card types.
pub const KNIGHT: usize = 0;
pub const ROAD_BUILDING: usize = 1;
pub const PLENTY: usize = 2;
pub const MONOPOLY: usize = 3;
pub const VICTORY: usize = 4;
pub const DEV_TOTAL: [u8; 5] = [14, 2, 2, 2, 5];

/// Costs in the order brick, lumber, wool, grain, ore.
pub const COST_ROAD: [u8; RES] = [1, 1, 0, 0, 0];
pub const COST_SETTLEMENT: [u8; RES] = [1, 1, 1, 1, 0];
pub const COST_CITY: [u8; RES] = [0, 0, 0, 2, 3];
pub const COST_DEV: [u8; RES] = [0, 0, 1, 1, 1];

// ---- actions: one fixed numbering for every phase of the game
pub const A_ROAD: u16 = 0; // + edge
pub const A_SETTLE: u16 = 72; // + corner
pub const A_CITY: u16 = 126; // + corner
pub const A_ROBBER: u16 = 180; // + tile
pub const A_ROLL: u16 = 199;
pub const A_END: u16 = 200;
pub const A_BUY: u16 = 201;
pub const A_KNIGHT: u16 = 202;
pub const A_ROADS: u16 = 203;
pub const A_PLENTY: u16 = 204; // + unordered resource pair (15)
pub const A_MONOPOLY: u16 = 219; // + resource
pub const A_STEAL: u16 = 224; // + seats after the player to act, minus 1
pub const A_BANK: u16 = 227; // + ordered resource pair (20): give, get
pub const A_DISCARD: u16 = 247; // + resource
pub const A_OFFER: u16 = 252; // + 20 * kind + ordered resource pair; kinds: 1 for 1, 2 for 1, 1 for 2
pub const A_ACCEPT: u16 = 312;
pub const A_DECLINE: u16 = 313;
pub const A_CONFIRM: u16 = 314; // + seats after the player to act, minus 1
pub const A_CANCEL: u16 = 317;
pub const N_ACTIONS: usize = 318;

/// (give, get) counts of each kind of offer.
pub const OFFER_KINDS: [(u8, u8); 3] = [(1, 1), (2, 1), (1, 2)];

pub fn pair_index(give: usize, get: usize) -> u16 {
    (give * 4 + get - (get > give) as usize) as u16
}

pub fn pair_from(i: u16) -> (usize, usize) {
    let (give, k) = (i as usize / 4, i as usize % 4);
    (give, k + (k >= give) as usize)
}

/// Unordered pairs with repeats: (0,0), (0,1) .. (0,4), (1,1) ..
pub fn plenty_from(i: u16) -> (usize, usize) {
    let mut i = i as usize;
    for a in 0..RES {
        if i < RES - a {
            return (a, a + i);
        }
        i -= RES - a;
    }
    unreachable!("plenty index out of range")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Phase {
    SetupSettle,
    SetupRoad,
    /// The normal part of a turn, before or after the dice (`rolled`).
    Turn,
    Discard,
    Robber,
    Steal,
    FreeRoad,
    /// Answering another player's trade offer.
    Respond,
    /// Choosing whom to trade with among those who accepted.
    Confirm,
}

pub const ONGOING: i8 = -1;
/// The game hit the turn limit.
pub const DRAW: i8 = 4;

/// Separate streams, so two games with the same seed roll the same dice whatever else happens.
#[derive(Clone, Debug)]
pub struct Chance {
    pub dice: Rng,
    pub cards: Rng,
}

impl Chance {
    pub fn new(seed: u64) -> Chance {
        Chance { dice: Rng::new(seed ^ 0xD1CE), cards: Rng::new(seed ^ 0xCA2D_5000) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub players: u8,
    pub target: u8,
    pub max_turns: u16,
    /// Trade offers a player may make per turn; 0 turns trading between players off.
    pub offers: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub rules: Rules,
    pub terrain: [u8; TILES],
    pub number: [u8; TILES],
    pub harbor: [u8; HARBORS],
    pub settle: [u64; PLAYERS],
    pub city: [u64; PLAYERS],
    pub road: [u128; PLAYERS],
    pub hand: [[u8; RES]; PLAYERS],
    /// Unplayed development cards by type, including those bought this turn.
    pub dev: [[u8; 5]; PLAYERS],
    /// The part of `dev[cur]` bought this turn.
    pub dev_new: [u8; 5],
    pub knights: [u8; PLAYERS],
    /// Development cards played so far by all players, by type.
    pub played: [u8; 5],
    /// Development cards left in the deck, by type. Draws are random, so no order is stored.
    pub deck: [u8; 5],
    pub bank: [u8; RES],
    /// `lo[o][p][r]`: cards of type r that player o can be sure player p holds. The rest of p's
    /// hand is unknown to o. Only a steal between two other players makes cards unknown.
    pub lo: [[[u8; RES]; PLAYERS]; PLAYERS],
    pub road_len: [u8; PLAYERS],
    pub longest: u8,
    pub army: u8,
    pub robber: u8,
    pub phase: Phase,
    /// Whose turn it is.
    pub cur: u8,
    /// Who decides now. Differs from `cur` while discarding and answering offers.
    pub actor: u8,
    pub rolled: bool,
    pub dev_played: bool,
    pub turn: u16,
    pub setup_i: u8,
    pub last_node: u8,
    pub discard: [u8; PLAYERS],
    pub free_roads: u8,
    pub offers_made: u8,
    pub give: (u8, u8),
    pub get: (u8, u8),
    /// Bit per seat that accepted the current offer.
    pub accepted: u8,
    pub winner: i8,
}

fn total(h: &[u8; 5]) -> u8 {
    h.iter().sum()
}

/// A random card out of `counts`, which must not be empty.
pub fn draw(counts: &[u8; 5], rng: &mut Rng) -> usize {
    let mut k = rng.below(total(counts) as usize) as u8;
    for (i, &c) in counts.iter().enumerate() {
        if k < c {
            return i;
        }
        k -= c;
    }
    unreachable!("drew from an empty pile")
}

pub fn bits64(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            i
        })
    })
}

pub fn bits128(mut m: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            i
        })
    })
}

impl State {
    pub fn new(rules: Rules, rng: &mut Rng) -> State {
        let (terrain, number, harbor) = random_board(rng);
        State::on_board(rules, terrain, number, harbor)
    }

    pub fn on_board(rules: Rules, terrain: [u8; TILES], number: [u8; TILES], harbor: [u8; HARBORS]) -> State {
        assert!((2..=4).contains(&rules.players), "2 to 4 players");
        State {
            rules,
            terrain,
            number,
            harbor,
            settle: [0; PLAYERS],
            city: [0; PLAYERS],
            road: [0; PLAYERS],
            hand: [[0; RES]; PLAYERS],
            dev: [[0; 5]; PLAYERS],
            dev_new: [0; 5],
            knights: [0; PLAYERS],
            played: [0; 5],
            deck: DEV_TOTAL,
            bank: [BANK_EACH; RES],
            lo: [[[0; RES]; PLAYERS]; PLAYERS],
            road_len: [0; PLAYERS],
            longest: NONE8,
            army: NONE8,
            robber: terrain.iter().position(|&t| t == DESERT).expect("a desert") as u8,
            phase: Phase::SetupSettle,
            cur: 0,
            actor: 0,
            rolled: false,
            dev_played: false,
            turn: 0,
            setup_i: 0,
            last_node: 0,
            discard: [0; PLAYERS],
            free_roads: 0,
            offers_made: 0,
            give: (0, 0),
            get: (0, 0),
            accepted: 0,
            winner: ONGOING,
        }
    }

    // ------------------------------------------------------------ simple facts

    pub fn np(&self) -> usize {
        self.rules.players as usize
    }

    pub fn is_terminal(&self) -> bool {
        self.winner != ONGOING
    }

    /// The seat `k` places after the player to act.
    pub fn seat(&self, k: usize) -> usize {
        (self.actor as usize + k) % self.np()
    }

    pub fn hand_total(&self, p: usize) -> u8 {
        total(&self.hand[p])
    }

    pub fn dev_total(&self, p: usize) -> u8 {
        total(&self.dev[p])
    }

    /// Points everyone can see.
    pub fn public_points(&self, p: usize) -> u8 {
        self.settle[p].count_ones() as u8
            + 2 * self.city[p].count_ones() as u8
            + 2 * (self.longest == p as u8) as u8
            + 2 * (self.army == p as u8) as u8
    }

    /// All points, including unrevealed victory point cards.
    pub fn points(&self, p: usize) -> u8 {
        self.public_points(p) + self.dev[p][VICTORY]
    }

    pub fn buildings(&self, p: usize) -> u64 {
        self.settle[p] | self.city[p]
    }

    pub fn all_buildings(&self) -> u64 {
        (0..self.np()).fold(0, |m, p| m | self.buildings(p))
    }

    fn all_roads(&self) -> u128 {
        self.road.iter().fold(0, |m, r| m | r)
    }

    /// Empty corners with no building next to them.
    pub fn open_nodes(&self) -> u64 {
        let built = self.all_buildings();
        let mut open = !built & ((1u64 << NODES) - 1);
        for n in bits64(built) {
            open &= !TOPO.node_adj[n];
        }
        open
    }

    /// Cards of resource r the bank wants for one of anything else.
    pub fn ratio(&self, p: usize, r: usize) -> u8 {
        let mut best = 4;
        for (h, nodes) in TOPO.harbor_nodes.iter().enumerate() {
            if self.buildings(p) & (1 << nodes[0] | 1 << nodes[1]) != 0 {
                if self.harbor[h] == r as u8 {
                    return 2;
                }
                if self.harbor[h] == GENERIC {
                    best = 3;
                }
            }
        }
        best
    }

    pub fn can_pay(&self, p: usize, cost: &[u8; RES]) -> bool {
        self.hand[p].iter().zip(cost).all(|(h, c)| h >= c)
    }

    /// Corners p's roads and buildings can grow from: not blocked by another player's building.
    fn reach(&self, p: usize) -> u64 {
        let mut m = self.buildings(p);
        for e in bits128(self.road[p]) {
            m |= TOPO.edge_mask[e];
        }
        m & !(self.all_buildings() & !self.buildings(p))
    }

    pub fn road_spots(&self, p: usize) -> u128 {
        if self.road[p].count_ones() >= MAX_ROADS {
            return 0;
        }
        let taken = self.all_roads();
        bits64(self.reach(p)).fold(0, |m, n| m | TOPO.node_edge_mask[n]) & !taken
    }

    pub fn settle_spots(&self, p: usize) -> u64 {
        if self.settle[p].count_ones() >= MAX_SETTLEMENTS {
            return 0;
        }
        self.reach(p) & self.open_nodes()
    }

    /// Players a thief on `tile` could rob: neighbours of the tile with at least one card.
    fn victims(&self, tile: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.np()).filter(move |&p| {
            p != self.cur as usize && self.buildings(p) & TOPO.tile_mask[tile] != 0 && self.hand_total(p) > 0
        })
    }

    // ------------------------------------------------------------ legal moves

    /// Everything here depends only on public facts and the acting player's own cards.
    pub fn legal(&self, out: &mut Vec<u16>) {
        out.clear();
        if self.is_terminal() {
            return;
        }
        let p = self.actor as usize;
        match self.phase {
            Phase::SetupSettle => out.extend(bits64(self.open_nodes()).map(|n| A_SETTLE + n as u16)),
            Phase::SetupRoad => {
                let m = TOPO.node_edge_mask[self.last_node as usize] & !self.all_roads();
                out.extend(bits128(m).map(|e| A_ROAD + e as u16));
            }
            Phase::Turn => self.legal_turn(p, out),
            Phase::Discard => {
                out.extend((0..RES).filter(|&r| self.hand[p][r] > 0).map(|r| A_DISCARD + r as u16));
            }
            Phase::Robber => {
                out.extend((0..TILES).filter(|&t| t != self.robber as usize).map(|t| A_ROBBER + t as u16));
            }
            Phase::Steal => {
                let np = self.np();
                out.extend(self.victims(self.robber as usize).map(|v| A_STEAL + ((v + np - p) % np - 1) as u16));
                out.sort_unstable();
            }
            Phase::FreeRoad => out.extend(bits128(self.road_spots(p)).map(|e| A_ROAD + e as u16)),
            Phase::Respond => {
                if self.hand[p][self.get.0 as usize] >= self.get.1 {
                    out.push(A_ACCEPT);
                }
                out.push(A_DECLINE);
            }
            Phase::Confirm => {
                out.extend((1..self.np()).filter(|&k| self.accepted >> self.seat(k) & 1 == 1).map(|k| A_CONFIRM + k as u16 - 1));
                out.push(A_CANCEL);
            }
        }
    }

    fn legal_turn(&self, p: usize, out: &mut Vec<u16>) {
        if !self.rolled {
            out.push(A_ROLL);
        } else {
            if self.can_pay(p, &COST_ROAD) {
                out.extend(bits128(self.road_spots(p)).map(|e| A_ROAD + e as u16));
            }
            if self.can_pay(p, &COST_SETTLEMENT) {
                out.extend(bits64(self.settle_spots(p)).map(|n| A_SETTLE + n as u16));
            }
            if self.can_pay(p, &COST_CITY) && self.city[p].count_ones() < MAX_CITIES {
                out.extend(bits64(self.settle[p]).map(|n| A_CITY + n as u16));
            }
            out.push(A_END);
            if self.can_pay(p, &COST_DEV) && total(&self.deck) > 0 {
                out.push(A_BUY);
            }
        }
        if !self.dev_played {
            let has = |t: usize| self.dev[p][t] > self.dev_new[t];
            if has(KNIGHT) {
                out.push(A_KNIGHT);
            }
            if has(ROAD_BUILDING) && self.road_spots(p) != 0 {
                out.push(A_ROADS);
            }
            if has(PLENTY) {
                for i in 0..15 {
                    let (a, b) = plenty_from(i);
                    if self.bank[a] > 0 && self.bank[b] > (a == b) as u8 {
                        out.push(A_PLENTY + i);
                    }
                }
            }
            if has(MONOPOLY) {
                out.extend((0..RES as u16).map(|r| A_MONOPOLY + r));
            }
        }
        if self.rolled {
            for give in (0..RES).filter(|&r| self.hand[p][r] >= 2) {
                if self.hand[p][give] >= self.ratio(p, give) {
                    out.extend((0..RES).filter(|&r| r != give && self.bank[r] > 0).map(|r| A_BANK + pair_index(give, r)));
                }
            }
            if self.offers_made < self.rules.offers {
                for (k, &(n, _)) in OFFER_KINDS.iter().enumerate() {
                    for i in 0..20 {
                        if self.hand[p][pair_from(i).0] >= n {
                            out.push(A_OFFER + 20 * k as u16 + i);
                        }
                    }
                }
            }
        }
    }

    pub fn is_legal(&self, a: u16) -> bool {
        let mut v = Vec::new();
        self.legal(&mut v);
        v.contains(&a)
    }

    // ------------------------------------------------------------ moving cards

    /// p takes cards from the bank in the open.
    fn gain(&mut self, p: usize, r: usize, n: u8) {
        self.hand[p][r] += n;
        self.bank[r] -= n;
        for o in 0..PLAYERS {
            self.lo[o][p][r] += n;
        }
    }

    /// p gives up cards in the open; where they go is up to the caller. If an observer was sure
    /// of fewer than n, the others came out of the unknown part of the hand.
    fn lose(&mut self, p: usize, r: usize, n: u8) {
        self.hand[p][r] -= n;
        for o in 0..PLAYERS {
            self.lo[o][p][r] = self.lo[o][p][r].saturating_sub(n);
        }
    }

    fn pay_bank(&mut self, p: usize, cost: &[u8; RES]) {
        for r in 0..RES {
            if cost[r] > 0 {
                self.lose(p, r, cost[r]);
                self.bank[r] += cost[r];
            }
        }
    }

    fn hand_over(&mut self, from: usize, to: usize, r: usize, n: u8) {
        self.lose(from, r, n);
        self.hand[to][r] += n;
        for o in 0..PLAYERS {
            self.lo[o][to][r] += n;
        }
    }

    /// A random card moves from v to t. Only those two see what it is.
    fn steal(&mut self, v: usize, t: usize, rng: &mut Rng) {
        let r = draw(&self.hand[v], rng);
        let before = self.hand_total(v);
        for o in 0..PLAYERS {
            let known = &mut self.lo[o];
            let sure = total(&known[v]) == before && known[v][r] == before;
            if o == v || o == t || sure {
                known[v][r] = known[v][r].saturating_sub(1);
                known[t][r] += 1;
            } else {
                for x in known[v].iter_mut() {
                    *x = x.saturating_sub(1); // any of them may have been the stolen one
                }
            }
        }
        self.hand[v][r] -= 1;
        self.hand[t][r] += 1;
    }

    // ------------------------------------------------------------ playing

    /// Play a legal action. Dice, steals and card draws come from `ch`.
    pub fn apply(&mut self, a: u16, ch: &mut Chance) {
        let p = self.actor as usize;
        match a {
            A_ROAD..A_SETTLE => self.build_road((a - A_ROAD) as usize, p),
            A_SETTLE..A_CITY => {
                let n = (a - A_SETTLE) as usize;
                if self.phase == Phase::SetupSettle {
                    self.settle[p] |= 1 << n;
                    self.last_node = n as u8;
                    if self.setup_i as usize >= self.np() {
                        for t in TOPO.node_tiles[n].into_iter().filter(|&t| t != NONE8) {
                            let r = self.terrain[t as usize];
                            if r != DESERT {
                                self.gain(p, r as usize, 1);
                            }
                        }
                    }
                    self.phase = Phase::SetupRoad;
                } else {
                    self.pay_bank(p, &COST_SETTLEMENT);
                    self.settle[p] |= 1 << n;
                    self.update_longest(); // may cut someone's road
                }
            }
            A_CITY..A_ROBBER => {
                let n = (a - A_CITY) as usize;
                self.pay_bank(p, &COST_CITY);
                self.settle[p] &= !(1 << n);
                self.city[p] |= 1 << n;
            }
            A_ROBBER..A_ROLL => {
                self.robber = (a - A_ROBBER) as u8;
                let mut v = self.victims(self.robber as usize);
                let (first, second) = (v.next(), v.next());
                drop(v);
                match (first, second) {
                    (Some(_), Some(_)) => self.phase = Phase::Steal,
                    (Some(v), None) => {
                        self.steal(v, p, &mut ch.cards);
                        self.phase = Phase::Turn;
                    }
                    _ => self.phase = Phase::Turn,
                }
            }
            A_ROLL => {
                let d = ch.dice.below(6) + ch.dice.below(6) + 2;
                self.roll(d as u8);
            }
            A_END => self.end_turn(),
            A_BUY => {
                self.pay_bank(p, &COST_DEV);
                let t = draw(&self.deck, &mut ch.cards);
                self.deck[t] -= 1;
                self.dev[p][t] += 1;
                self.dev_new[t] += 1;
            }
            A_KNIGHT => {
                self.play_dev(p, KNIGHT);
                self.knights[p] += 1;
                let best = if self.army == NONE8 { 2 } else { self.knights[self.army as usize] };
                if self.knights[p] > best {
                    self.army = p as u8;
                }
                self.phase = Phase::Robber;
            }
            A_ROADS => {
                self.play_dev(p, ROAD_BUILDING);
                self.free_roads = 2;
                self.phase = Phase::FreeRoad;
            }
            A_PLENTY..A_MONOPOLY => {
                self.play_dev(p, PLENTY);
                let (x, y) = plenty_from(a - A_PLENTY);
                self.gain(p, x, 1);
                self.gain(p, y, 1);
            }
            A_MONOPOLY..A_STEAL => {
                self.play_dev(p, MONOPOLY);
                let r = (a - A_MONOPOLY) as usize;
                for v in (0..self.np()).filter(|&v| v != p) {
                    let n = self.hand[v][r];
                    if n > 0 {
                        self.hand_over(v, p, r, n);
                    }
                }
            }
            A_STEAL..A_BANK => {
                let v = self.seat((a - A_STEAL) as usize + 1);
                self.steal(v, p, &mut ch.cards);
                self.phase = Phase::Turn;
            }
            A_BANK..A_DISCARD => {
                let (give, get) = pair_from(a - A_BANK);
                let n = self.ratio(p, give);
                self.lose(p, give, n);
                self.bank[give] += n;
                self.gain(p, get, 1);
            }
            A_DISCARD..A_OFFER => {
                let r = (a - A_DISCARD) as usize;
                self.lose(p, r, 1);
                self.bank[r] += 1;
                self.discard[p] -= 1;
                if self.discard[p] == 0 {
                    self.next_discard();
                }
            }
            A_OFFER..A_ACCEPT => {
                let k = a - A_OFFER;
                let (give, get) = pair_from(k % 20);
                let (n, m) = OFFER_KINDS[k as usize / 20];
                self.give = (give as u8, n);
                self.get = (get as u8, m);
                self.accepted = 0;
                self.offers_made += 1;
                self.show(p, give, n);
                self.phase = Phase::Respond;
                self.actor = self.seat(1) as u8;
            }
            A_ACCEPT | A_DECLINE => {
                if a == A_ACCEPT {
                    self.accepted |= 1 << p;
                    self.show(p, self.get.0 as usize, self.get.1);
                }
                self.actor = self.seat(1) as u8;
                if self.actor == self.cur {
                    if self.accepted != 0 { self.phase = Phase::Confirm } else { self.close_offer() }
                }
            }
            A_CONFIRM..A_CANCEL => {
                let v = self.seat((a - A_CONFIRM) as usize + 1);
                self.hand_over(p, v, self.give.0 as usize, self.give.1);
                self.hand_over(v, p, self.get.0 as usize, self.get.1);
                self.close_offer();
            }
            A_CANCEL => self.close_offer(),
            _ => panic!("no such action: {a}"),
        }
        self.check_win();
    }

    /// Offering or accepting a trade shows that p holds these cards.
    fn show(&mut self, p: usize, r: usize, n: u8) {
        for o in 0..PLAYERS {
            self.lo[o][p][r] = self.lo[o][p][r].max(n);
        }
    }

    fn close_offer(&mut self) {
        self.give = (0, 0);
        self.get = (0, 0);
        self.accepted = 0;
        self.phase = Phase::Turn;
    }

    fn play_dev(&mut self, p: usize, t: usize) {
        self.dev[p][t] -= 1;
        self.played[t] += 1;
        self.dev_played = true;
    }

    fn build_road(&mut self, e: usize, p: usize) {
        match self.phase {
            Phase::SetupRoad => {
                self.road[p] |= 1 << e;
                self.next_setup();
                return;
            }
            Phase::FreeRoad => self.free_roads -= 1,
            _ => self.pay_bank(p, &COST_ROAD),
        }
        self.road[p] |= 1 << e;
        self.update_longest();
        if self.phase == Phase::FreeRoad && (self.free_roads == 0 || self.road_spots(p) == 0) {
            self.free_roads = 0;
            self.phase = Phase::Turn;
        }
    }

    fn next_setup(&mut self) {
        let np = self.np();
        self.setup_i += 1;
        let i = self.setup_i as usize;
        self.cur = match i {
            _ if i < np => i,
            _ if i < 2 * np => 2 * np - 1 - i,
            _ => 0,
        } as u8;
        self.actor = self.cur;
        self.phase = if i < 2 * np { Phase::SetupSettle } else { Phase::Turn };
    }

    /// The effect of rolling `d`.
    pub fn roll(&mut self, d: u8) {
        self.rolled = true;
        if d == 7 {
            for p in 0..self.np() {
                let n = self.hand_total(p);
                self.discard[p] = if n > 7 { n / 2 } else { 0 };
            }
            self.phase = Phase::Discard;
            self.next_discard();
            return;
        }
        let mut due = [[0u8; RES]; PLAYERS];
        for t in (0..TILES).filter(|&t| self.number[t] == d && t != self.robber as usize) {
            let r = self.terrain[t] as usize;
            for p in 0..self.np() {
                let m = TOPO.tile_mask[t];
                due[p][r] += ((self.settle[p] & m).count_ones() + 2 * (self.city[p] & m).count_ones()) as u8;
            }
        }
        for r in 0..RES {
            let wanted: u8 = due.iter().map(|d| d[r]).sum();
            let owed = due.iter().filter(|d| d[r] > 0).count();
            if wanted > self.bank[r] && owed > 1 {
                continue; // too few cards for everyone: nobody gets any
            }
            for p in 0..self.np() {
                let n = due[p][r].min(self.bank[r]);
                if n > 0 {
                    self.gain(p, r, n);
                }
            }
        }
    }

    /// Players discard in turn order, starting with whoever rolled. Then the robber moves.
    fn next_discard(&mut self) {
        let np = self.np();
        let next = (0..np).map(|k| (self.cur as usize + k) % np).find(|&p| self.discard[p] > 0);
        match next {
            Some(p) => self.actor = p as u8,
            None => {
                self.actor = self.cur;
                self.phase = Phase::Robber;
            }
        }
    }

    fn end_turn(&mut self) {
        self.turn += 1;
        self.cur = ((self.cur as usize + 1) % self.np()) as u8;
        self.actor = self.cur;
        self.rolled = false;
        self.dev_played = false;
        self.dev_new = [0; 5];
        self.offers_made = 0;
        if self.turn >= self.rules.max_turns && self.points(self.cur as usize) < self.rules.target {
            self.winner = DRAW;
        }
    }

    /// You win on your own turn only, as soon as you have enough points.
    fn check_win(&mut self) {
        let in_setup = matches!(self.phase, Phase::SetupSettle | Phase::SetupRoad);
        if self.winner == ONGOING && !in_setup && self.points(self.cur as usize) >= self.rules.target {
            self.winner = self.cur as i8;
        }
    }

    // ------------------------------------------------------------ longest road

    pub fn update_longest(&mut self) {
        for p in 0..self.np() {
            self.road_len[p] = self.longest_path(p);
        }
        self.longest = longest_holder(&self.road_len[..self.np()], self.longest);
    }

    /// Length of p's longest path that uses no road twice and doesn't pass through another
    /// player's building.
    pub fn longest_path(&self, p: usize) -> u8 {
        longest_path(self.road[p], self.all_buildings() & !self.buildings(p))
    }
}

/// Who holds the longest road card, given everyone's road lengths and who had it before.
pub fn longest_holder(road_len: &[u8], holder: u8) -> u8 {
    let max = *road_len.iter().max().unwrap();
    let mut at_max = (0..road_len.len()).filter(|&p| road_len[p] == max);
    let (first, second) = (at_max.next(), at_max.next());
    if max < 5 {
        NONE8
    } else if holder != NONE8 && road_len[holder as usize] == max {
        holder // a tie leaves the card where it is
    } else if second.is_none() {
        first.unwrap() as u8
    } else {
        NONE8
    }
}

/// Length of the longest path along `roads` that uses none twice and doesn't pass through a
/// `blocked` corner.
pub fn longest_path(roads: u128, blocked: u64) -> u8 {
    fn go(at: usize, left: u128, blocked: u64) -> u8 {
        let mut best = 0;
        for e in bits128(TOPO.node_edge_mask[at] & left) {
            let to = (TOPO.edge_mask[e] & !(1 << at)).trailing_zeros() as usize;
            let rest = if blocked >> to & 1 == 1 { 0 } else { go(to, left & !(1 << e), blocked) };
            best = best.max(1 + rest);
        }
        best
    }
    let ends = bits128(roads).fold(0u64, |m, e| m | TOPO.edge_mask[e]);
    bits64(ends).map(|n| go(n, roads, blocked)).max().unwrap_or(0)
}
