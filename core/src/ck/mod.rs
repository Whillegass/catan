//! Cities & Knights for 2 to 4 players. RULES-CK.md lists the rule choices and their sources.
//!
//! A separate game from the base one in `game.rs`, on the same board. As there, `State` holds the
//! whole truth, and `lo` and `plo` track what each player can be sure of about the others' cards.
//!
//! Much of a turn is made of side decisions, often by other players: losing a city, discarding,
//! moving a displaced knight. Each is noted in a field and `advance` asks for them one by one.

pub mod bot;
pub mod view;

use crate::board::*;
pub use crate::game::{bits128, bits64, Chance, Rules, BANK_EACH, DRAW, MAX_CITIES, MAX_ROADS, MAX_SETTLEMENTS, OFFER_KINDS, ONGOING, PLAYERS};
use crate::rng::Rng;

/// Card types: the five resources, then the commodities.
pub const CARDS: usize = 8;
pub const RES: usize = 5;
pub const CLOTH: usize = 5;
pub const PAPER: usize = 6;
pub const COIN: usize = 7;
pub const SUPPLY: [u8; CARDS] = [BANK_EACH, BANK_EACH, BANK_EACH, BANK_EACH, BANK_EACH, 12, 12, 12];
type Cards = [u8; CARDS];

/// City improvement tracks. Track t is paid for with commodity `RES + t`.
pub const TRACKS: usize = 3;
pub const TRADE: usize = 0;
pub const SCIENCE: usize = 1;
pub const POLITICS: usize = 2;

/// Progress cards, grouped by track.
pub const KINDS: usize = 25;
pub const COMMERCIAL_HARBOR: usize = 0;
pub const MASTER_MERCHANT: usize = 1;
pub const MERCHANT: usize = 2;
pub const MERCHANT_FLEET: usize = 3;
pub const RESOURCE_MONOPOLY: usize = 4;
pub const TRADE_MONOPOLY: usize = 5;
pub const ALCHEMIST: usize = 6;
pub const CRANE: usize = 7;
pub const ENGINEER: usize = 8;
pub const INVENTOR: usize = 9;
pub const IRRIGATION: usize = 10;
pub const MEDICINE: usize = 11;
pub const MINING: usize = 12;
pub const PRINTER: usize = 13;
pub const ROAD_BUILDING: usize = 14;
pub const SMITH: usize = 15;
pub const BISHOP: usize = 16;
pub const CONSTITUTION: usize = 17;
pub const DESERTER: usize = 18;
pub const DIPLOMAT: usize = 19;
pub const INTRIGUE: usize = 20;
pub const SABOTEUR: usize = 21;
pub const SPY: usize = 22;
pub const WARLORD: usize = 23;
pub const WEDDING: usize = 24;
pub const DECK: [u8; KINDS] = [2, 2, 6, 2, 4, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 3, 2, 2];
pub const DECK_SIZE: usize = 18;
pub const HAND_LIMIT: u8 = 4;

pub fn track_of(kind: usize) -> usize {
    match kind {
        0..ALCHEMIST => TRADE,
        ALCHEMIST..BISHOP => SCIENCE,
        _ => POLITICS,
    }
}

pub fn kinds_of(track: usize) -> std::ops::Range<usize> {
    [0..ALCHEMIST, ALCHEMIST..BISHOP, BISHOP..KINDS][track].clone()
}

fn is_vp(kind: usize) -> bool {
    kind == PRINTER || kind == CONSTITUTION
}

/// Ship rolls from one barbarian attack to the next.
pub const SHIP_STEPS: u8 = 7;
pub const MAX_WALLS: u32 = 3;
pub const PER_STRENGTH: u32 = 2;
pub const TOP_LEVEL: u8 = 5;

/// Costs in the order brick, lumber, wool, grain, ore, cloth, paper, coin.
pub const COST_ROAD: Cards = [1, 1, 0, 0, 0, 0, 0, 0];
pub const COST_SETTLEMENT: Cards = [1, 1, 1, 1, 0, 0, 0, 0];
pub const COST_CITY: Cards = [0, 0, 0, 2, 3, 0, 0, 0];
pub const COST_MEDICINE: Cards = [0, 0, 0, 1, 2, 0, 0, 0];
pub const COST_WALL: Cards = [2, 0, 0, 0, 0, 0, 0, 0];
/// Also the price of a promotion.
pub const COST_KNIGHT: Cards = [0, 0, 1, 0, 1, 0, 0, 0];
pub const COST_ACTIVATE: Cards = [0, 0, 0, 1, 0, 0, 0, 0];

// ---- actions. Those on edges, corners and tiles come first, for the network's sake.
pub const A_ROAD: u16 = 0; // + edge
pub const A_UNROAD: u16 = 72; // + edge: Diplomat
pub const A_SETTLE: u16 = 144; // + corner, as are the next eight
pub const A_CITY: u16 = 198;
pub const A_WALL: u16 = 252;
pub const A_KNIGHT: u16 = 306;
pub const A_ACTIVATE: u16 = 360;
pub const A_PROMOTE: u16 = 414;
pub const A_MOVE: u16 = 468; // pick up a knight; A_PICK says where to
pub const A_CHASE: u16 = 522; // use a knight to chase the robber away
pub const A_PICK: u16 = 576; // the corner a side decision asks for
pub const A_TILE: u16 = 630; // + tile: robber, merchant, Inventor
pub const A_ROLL: u16 = 649;
pub const A_END: u16 = 650;
pub const A_SKIP: u16 = 651;
pub const A_ALCHEMIST: u16 = 652; // + 6 * (red - 1) + yellow - 1
pub const A_IMPROVE: u16 = 688; // + track
pub const A_STACK: u16 = 691; // + track: draw a progress card of choice
pub const A_PLAY: u16 = 694; // + progress card
pub const A_PROG: u16 = 719; // + progress card to discard, or to take with a Spy
pub const A_CARD: u16 = 744; // + card type
pub const A_SEAT: u16 = 752; // + seats after the player to act, minus 1
pub const A_BANK: u16 = 755; // + ordered card pair (56): give, get
pub const A_OFFER: u16 = 811; // + 56 * kind + ordered card pair
pub const A_ACCEPT: u16 = 979;
pub const A_DECLINE: u16 = 980;
pub const A_CONFIRM: u16 = 981; // + seats after the player to act, minus 1
pub const A_CANCEL: u16 = 984;
pub const N_ACTIONS: usize = 985;
const PAIRS: u16 = 56;

pub fn pair_index(give: usize, get: usize) -> u16 {
    (give * 7 + get - (get > give) as usize) as u16
}

pub fn pair_from(i: u16) -> (usize, usize) {
    let (give, k) = (i as usize / 7, i as usize % 7);
    (give, k + (k >= give) as usize)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Phase {
    SetupSettle,
    SetupRoad,
    /// The normal part of a turn, before or after the dice (`rolled`).
    Turn,
    /// Giving up cards after a 7 or a Saboteur.
    Discard,
    Robber,
    Steal,
    FreeRoad,
    Respond,
    Confirm,
    /// Too many progress cards.
    ProgDiscard,
    /// Where a displaced knight goes; its owner decides.
    Relocate,
    /// Which city the barbarians pillage.
    LoseCity,
    /// Tied best defenders each draw a card from a stack of their choice.
    PickStack,
    Aqueduct,
    /// Cards for the player of a Wedding.
    Gift,
    Metropolis,
    MoveKnight,
    FreeWall,
    InventorFirst,
    InventorSecond,
    Medicine,
    /// Free promotions from a Smith.
    Promote,
    Bishop,
    PlaceMerchant,
    DeserterSeat,
    DeserterPick,
    /// The Deserter's player puts up a knight of their own.
    PlaceKnight,
    Diplomat,
    Intrigue,
    SpySeat,
    SpyTake,
    MasterSeat,
    MasterTake,
    HarborGive,
    HarborReturn,
    Fleet,
    NameResource,
    NameCommodity,
}
pub const PHASES: usize = 38;

/// A knight pushed off its corner, until its owner has found it a new one.
#[derive(Clone, Copy, Debug)]
pub struct Displaced {
    pub owner: u8,
    pub from: u8,
    pub strength: u8,
    pub active: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub rules: Rules,
    pub terrain: [u8; TILES],
    pub number: [u8; TILES],
    pub harbor: [u8; HARBORS],

    pub settle: [u64; PLAYERS],
    pub city: [u64; PLAYERS],
    /// Pillaged cities with no settlement piece to put there. They count as settlements (and are
    /// in `settle`), still use up a city piece, and must be rebuilt before any other city.
    pub tilted: [u64; PLAYERS],
    pub wall: [u64; PLAYERS],
    pub road: [u128; PLAYERS],
    /// Knights by strength, minus 1.
    pub knight: [[u64; 3]; PLAYERS],
    pub active: [u64; PLAYERS],
    /// Knights activated this turn, which can't act yet, and those already promoted this turn.
    pub woke: u64,
    pub promoted: u64,

    pub hand: [Cards; PLAYERS],
    pub bank: Cards,
    /// `lo[o][p][r]`: cards of type r that player o can be sure player p holds.
    pub lo: [[Cards; PLAYERS]; PLAYERS],
    pub prog: [[u8; KINDS]; PLAYERS],
    /// The same for progress cards. Everyone can see how many of each colour a player holds.
    pub plo: [[[u8; KINDS]; PLAYERS]; PLAYERS],
    /// Progress cards never drawn yet. Draws are random, so no order is stored.
    pub fresh: [u8; KINDS],
    /// Cards put back under each stack, in the open, next to be drawn first.
    pub under: [[u8; DECK_SIZE]; TRACKS],
    pub under_n: [u8; TRACKS],

    pub level: [[u8; TRACKS]; PLAYERS],
    pub metro_owner: [u8; TRACKS],
    pub metro_node: [u8; TRACKS],
    /// Who revealed the Printer and the Constitution.
    pub vp_card: [u8; 2],
    pub defender: [u8; PLAYERS],
    pub merchant: u8,
    pub merchant_owner: u8,
    pub road_len: [u8; PLAYERS],
    pub longest: u8,
    pub robber: u8,
    pub ship: u8,
    /// Whether the barbarians have landed yet. The robber stays put until then.
    pub attacked: bool,

    pub phase: Phase,
    pub cur: u8,
    pub actor: u8,
    pub rolled: bool,
    pub turn: u16,
    pub setup_i: u8,
    pub last_node: u8,

    // Decisions still to come; see `advance`. The masks hold one bit per seat.
    pub dice: u8,
    pub displaced: Option<Displaced>,
    pub lose_city: u8,
    pub reward: u8,
    pub discard: [u8; PLAYERS],
    pub aqueduct: u8,
    pub gift: [u8; PLAYERS],
    pub robber_due: bool,
    pub ending: bool,

    // The card or move being carried out.
    pub free_roads: u8,
    pub promotes: u8,
    pub crane: bool,
    /// Card types a Merchant Fleet trades at 2:1 this turn, one bit each.
    pub fleet: u8,
    /// The corner, tile, track or strength chosen in the step before.
    pub chosen: u8,
    pub chosen_active: bool,
    pub victim: u8,
    pub take: u8,

    pub offers_made: u8,
    pub give: (u8, u8),
    pub get: (u8, u8),
    pub accepted: u8,
    pub winner: i8,
}

fn total(h: &[u8]) -> u8 {
    h.iter().sum()
}

/// A random card out of `counts`, which must not be empty.
pub fn draw(counts: &[u8], rng: &mut Rng) -> usize {
    let mut k = rng.below(total(counts) as usize) as u8;
    for (i, &c) in counts.iter().enumerate() {
        if k < c {
            return i;
        }
        k -= c;
    }
    unreachable!("drew from an empty pile")
}

/// Update what everyone is sure of when one card of type r goes unseen from v to t. `like` marks
/// the types an onlooker can't tell from r, and `held` is how many of those v had.
fn slip<const N: usize>(known: &mut [[[u8; N]; PLAYERS]; PLAYERS], v: usize, t: usize, r: usize, like: std::ops::Range<usize>, held: u8) {
    for (o, k) in known.iter_mut().enumerate() {
        if o == v || o == t || k[v][r] == held {
            k[v][r] = k[v][r].saturating_sub(1);
            k[t][r] += 1;
        } else {
            for x in &mut k[v][like.clone()] {
                *x = x.saturating_sub(1); // any of them may have been the one
            }
        }
    }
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
            tilted: [0; PLAYERS],
            wall: [0; PLAYERS],
            road: [0; PLAYERS],
            knight: [[0; 3]; PLAYERS],
            active: [0; PLAYERS],
            woke: 0,
            promoted: 0,
            hand: [[0; CARDS]; PLAYERS],
            bank: SUPPLY,
            lo: [[[0; CARDS]; PLAYERS]; PLAYERS],
            prog: [[0; KINDS]; PLAYERS],
            plo: [[[0; KINDS]; PLAYERS]; PLAYERS],
            fresh: DECK,
            under: [[0; DECK_SIZE]; TRACKS],
            under_n: [0; TRACKS],
            level: [[0; TRACKS]; PLAYERS],
            metro_owner: [NONE8; TRACKS],
            metro_node: [NONE8; TRACKS],
            vp_card: [NONE8; 2],
            defender: [0; PLAYERS],
            merchant: NONE8,
            merchant_owner: NONE8,
            road_len: [0; PLAYERS],
            longest: NONE8,
            robber: terrain.iter().position(|&t| t == DESERT).expect("a desert") as u8,
            ship: 0,
            attacked: false,
            phase: Phase::SetupSettle,
            cur: 0,
            actor: 0,
            rolled: false,
            turn: 0,
            setup_i: 0,
            last_node: 0,
            dice: 0,
            displaced: None,
            lose_city: 0,
            reward: 0,
            discard: [0; PLAYERS],
            aqueduct: 0,
            gift: [0; PLAYERS],
            robber_due: false,
            ending: false,
            free_roads: 0,
            promotes: 0,
            crane: false,
            fleet: 0,
            chosen: 0,
            chosen_active: false,
            victim: 0,
            take: 0,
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

    fn others(&self, p: usize) -> impl Iterator<Item = usize> {
        let np = self.np();
        (1..np).map(move |k| (p + k) % np)
    }

    pub fn hand_total(&self, p: usize) -> u8 {
        total(&self.hand[p])
    }

    pub fn prog_total(&self, p: usize) -> u8 {
        total(&self.prog[p])
    }

    /// Every point in this game is in plain sight.
    pub fn points(&self, p: usize) -> u8 {
        let is = |x: &u8| *x == p as u8;
        self.settle[p].count_ones() as u8
            + 2 * self.city[p].count_ones() as u8
            + 2 * self.metro_owner.iter().filter(|x| is(x)).count() as u8
            + self.vp_card.iter().filter(|x| is(x)).count() as u8
            + self.defender[p]
            + is(&self.merchant_owner) as u8
            + 2 * is(&self.longest) as u8
    }

    pub fn buildings(&self, p: usize) -> u64 {
        self.settle[p] | self.city[p]
    }

    pub fn knights(&self, p: usize) -> u64 {
        self.knight[p].iter().fold(0, |m, k| m | k)
    }

    pub fn all_buildings(&self) -> u64 {
        (0..self.np()).fold(0, |m, p| m | self.buildings(p))
    }

    pub fn all_knights(&self) -> u64 {
        (0..self.np()).fold(0, |m, p| m | self.knights(p))
    }

    /// Corners that stop p: other players' buildings and knights.
    fn foreign(&self, p: usize) -> u64 {
        self.others(p).fold(0, |m, q| m | self.buildings(q) | self.knights(q))
    }

    fn all_roads(&self) -> u128 {
        self.road.iter().fold(0, |m, r| m | r)
    }

    /// Strength (1 to 3) of p's knight on corner n.
    pub fn strength(&self, p: usize, n: usize) -> u8 {
        (0..3).find(|&s| self.knight[p][s] >> n & 1 == 1).map_or(0, |s| s as u8 + 1)
    }

    fn knight_owner(&self, n: usize) -> Option<usize> {
        (0..self.np()).find(|&p| self.knights(p) >> n & 1 == 1)
    }

    fn can_raise(&self, p: usize, strength: usize) -> bool {
        self.knight[p][strength].count_ones() < PER_STRENGTH
    }

    /// What p adds to the defence.
    pub fn defence(&self, p: usize) -> u8 {
        (0..3).map(|s| (s as u32 + 1) * (self.knight[p][s] & self.active[p]).count_ones()).sum::<u32>() as u8
    }

    pub fn barbarians(&self) -> u8 {
        self.city.iter().map(|c| c.count_ones()).sum::<u32>() as u8
    }

    /// Corners of p's metropolises.
    pub fn metros(&self, p: usize) -> u64 {
        (0..TRACKS).filter(|&t| self.metro_owner[t] == p as u8).fold(0, |m, t| m | 1 << self.metro_node[t])
    }

    pub fn plain_cities(&self, p: usize) -> u64 {
        self.city[p] & !self.metros(p)
    }

    /// The most cards p can hold on a 7 without discarding.
    pub fn safe_hand(&self, p: usize) -> u8 {
        7 + 2 * self.wall[p].count_ones() as u8
    }

    /// Empty corners with no building next to them. Knights don't matter here.
    pub fn open_nodes(&self) -> u64 {
        let built = self.all_buildings();
        let mut open = !built & ((1u64 << NODES) - 1);
        for n in bits64(built) {
            open &= !TOPO.node_adj[n];
        }
        open
    }

    /// Cards of type r the bank wants for one of anything else.
    pub fn ratio(&self, p: usize, r: usize) -> u8 {
        if self.fleet >> r & 1 == 1 && p == self.cur as usize {
            return 2;
        }
        if r >= RES && self.level[p][TRADE] >= 3 {
            return 2;
        }
        if self.merchant_owner == p as u8 && self.terrain[self.merchant as usize] == r as u8 {
            return 2;
        }
        let mut best = 4;
        for (h, nodes) in TOPO.harbor_nodes.iter().enumerate() {
            if self.buildings(p) & (1 << nodes[0] | 1 << nodes[1]) != 0 {
                if self.harbor[h] == GENERIC {
                    best = 3;
                } else if self.harbor[h] == r as u8 {
                    return 2;
                }
            }
        }
        best
    }

    pub fn can_pay(&self, p: usize, cost: &Cards) -> bool {
        self.hand[p].iter().zip(cost).all(|(h, c)| h >= c)
    }

    /// Corners touched by p's roads.
    fn road_nodes(&self, p: usize) -> u64 {
        bits128(self.road[p]).fold(0, |m, e| m | TOPO.edge_mask[e])
    }

    fn reach(&self, p: usize) -> u64 {
        (self.buildings(p) | self.road_nodes(p)) & !self.foreign(p)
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
        self.reach(p) & self.open_nodes() & !self.knights(p)
    }

    /// Settlements p may turn into a city, money aside.
    pub fn city_spots(&self, p: usize) -> u64 {
        if self.tilted[p] != 0 {
            return self.tilted[p];
        }
        if self.city[p].count_ones() < MAX_CITIES { self.settle[p] } else { 0 }
    }

    pub fn wall_spots(&self, p: usize) -> u64 {
        if self.wall[p].count_ones() < MAX_WALLS { self.city[p] & !self.wall[p] } else { 0 }
    }

    /// Empty corners on p's roads, where a knight can be put up.
    pub fn knight_spots(&self, p: usize) -> u64 {
        self.road_nodes(p) & !self.all_buildings() & !self.all_knights()
    }

    pub fn promotable(&self, p: usize) -> u64 {
        let mut m = 0;
        if self.can_raise(p, 1) {
            m |= self.knight[p][0];
        }
        if self.can_raise(p, 2) && self.level[p][POLITICS] >= 3 {
            m |= self.knight[p][1];
        }
        m & !self.promoted
    }

    /// Where a knight of p's on corner `from` can go along p's roads: empty corners, and the first
    /// foreign knight met on each way.
    pub fn travel(&self, p: usize, from: usize) -> (u64, u64) {
        let foreign = self.foreign(p);
        let (built, knights) = (self.all_buildings(), self.all_knights());
        let (mut seen, mut queue) = (1u64 << from, 1u64 << from);
        while queue != 0 {
            let n = queue.trailing_zeros() as usize;
            queue &= queue - 1;
            for e in bits128(TOPO.node_edge_mask[n] & self.road[p]) {
                let to = TOPO.edge_mask[e] & !(1 << n);
                if seen & to == 0 {
                    seen |= to;
                    queue |= to & !foreign;
                }
            }
        }
        seen &= !(1 << from);
        (seen & !built & !knights, seen & foreign & knights)
    }

    /// Where p's knight on corner `from` can go by itself, pushing away weaker knights.
    pub fn knight_moves(&self, p: usize, from: usize) -> u64 {
        let (empty, foes) = self.travel(p, from);
        let s = self.strength(p, from);
        empty | bits64(foes).filter(|&n| self.strength(self.knight_owner(n).unwrap(), n) < s).fold(0, |m, n| m | 1 << n)
    }

    /// p's knights that can act now.
    pub fn ready_knights(&self, p: usize) -> u64 {
        self.active[p] & !self.woke
    }

    /// Roads of p's with an end where p has nothing else.
    pub fn open_roads(&self, p: usize) -> u128 {
        let pieces = self.buildings(p) | self.knights(p);
        bits128(self.road[p])
            .filter(|&e| {
                bits64(TOPO.edge_mask[e] & !pieces).any(|n| TOPO.node_edge_mask[n] & self.road[p] & !(1 << e) == 0)
            })
            .fold(0, |m, e| m | 1 << e)
    }

    pub fn improve_cost(&self, p: usize, t: usize, crane: bool) -> u8 {
        self.level[p][t] + 1 - crane as u8
    }

    pub fn can_improve(&self, p: usize, t: usize, crane: bool) -> bool {
        self.level[p][t] < TOP_LEVEL
            && self.city[p] != 0
            && self.hand[p][RES + t] >= self.improve_cost(p, t, crane)
            // Levels 4 and 5 need a city that could hold the metropolis.
            && (self.level[p][t] < 3 || self.metro_owner[t] == p as u8 || self.plain_cities(p) != 0)
    }

    pub fn stack_size(&self, t: usize) -> u8 {
        total(&self.fresh[kinds_of(t)]) + self.under_n[t]
    }

    /// Players a thief on `tile` could rob: neighbours of the tile with at least one card.
    fn victims(&self, tile: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.np()).filter(move |&p| {
            p != self.cur as usize && self.buildings(p) & TOPO.tile_mask[tile] != 0 && self.hand_total(p) > 0
        })
    }

    /// Foreign knights next to p's roads, which an Intrigue can push away.
    fn intrigue_targets(&self, p: usize) -> u64 {
        self.road_nodes(p) & self.all_knights() & !self.knights(p)
    }

    /// Number tokens the Inventor can move.
    fn swappable(&self) -> impl Iterator<Item = usize> + '_ {
        (0..TILES).filter(|&t| !matches!(self.number[t], 0 | 2 | 6 | 8 | 12))
    }

    fn tiles_beside(&self, p: usize, terrain: usize) -> u8 {
        (0..TILES).filter(|&t| self.terrain[t] == terrain as u8 && TOPO.tile_mask[t] & self.buildings(p) != 0).count() as u8
    }

    // ------------------------------------------------------------ legal moves

    /// Everything here depends only on public facts and the acting player's own cards.
    pub fn legal(&self, out: &mut Vec<u16>) {
        out.clear();
        if self.is_terminal() {
            return;
        }
        let p = self.actor as usize;
        let np = self.np();
        fn nodes(out: &mut Vec<u16>, base: u16, m: u64) {
            out.extend(bits64(m).map(|n| base + n as u16));
        }
        let cards = |out: &mut Vec<u16>, range: std::ops::Range<usize>, pile: &Cards| {
            out.extend(range.filter(|&r| pile[r] > 0).map(|r| A_CARD + r as u16));
        };
        let seats = |out: &mut Vec<u16>, ok: &dyn Fn(usize) -> bool| {
            out.extend((1..np).filter(|&k| ok(self.seat(k))).map(|k| A_SEAT + k as u16 - 1));
        };
        let tiles = |out: &mut Vec<u16>, ok: &dyn Fn(usize) -> bool| {
            out.extend((0..TILES).filter(|&t| ok(t)).map(|t| A_TILE + t as u16));
        };
        match self.phase {
            Phase::SetupSettle => nodes(out, if self.setup_i as usize >= np { A_CITY } else { A_SETTLE }, self.open_nodes()),
            Phase::SetupRoad => {
                let m = TOPO.node_edge_mask[self.last_node as usize] & !self.all_roads();
                out.extend(bits128(m).map(|e| A_ROAD + e as u16));
            }
            Phase::Turn => self.legal_turn(p, out),
            Phase::Discard | Phase::Gift => cards(out, 0..CARDS, &self.hand[p]),
            Phase::Robber | Phase::Bishop => tiles(out, &|t| t != self.robber as usize),
            Phase::Steal => {
                let m = self.victims(self.robber as usize).fold(0u8, |m, v| m | 1 << v);
                seats(out, &|q| m >> q & 1 == 1);
            }
            Phase::FreeRoad => {
                let back = if self.chosen == NONE8 { 0 } else { 1u128 << self.chosen };
                out.extend(bits128(self.road_spots(p) & !back).map(|e| A_ROAD + e as u16));
                if self.chosen != NONE8 {
                    out.push(A_SKIP);
                }
            }
            Phase::Respond => {
                if self.hand[p][self.get.0 as usize] >= self.get.1 {
                    out.push(A_ACCEPT);
                }
                out.push(A_DECLINE);
            }
            Phase::Confirm => {
                out.extend((1..np).filter(|&k| self.accepted >> self.seat(k) & 1 == 1).map(|k| A_CONFIRM + k as u16 - 1));
                out.push(A_CANCEL);
            }
            Phase::ProgDiscard => out.extend((0..KINDS).filter(|&k| self.prog[p][k] > 0).map(|k| A_PROG + k as u16)),
            Phase::Relocate => nodes(out, A_PICK, self.travel(p, self.displaced.unwrap().from as usize).0),
            Phase::LoseCity | Phase::Metropolis => nodes(out, A_PICK, self.plain_cities(p)),
            Phase::PickStack => out.extend((0..TRACKS).filter(|&t| self.stack_size(t) > 0).map(|t| A_STACK + t as u16)),
            Phase::Aqueduct => cards(out, 0..RES, &self.bank),
            Phase::MoveKnight => nodes(out, A_PICK, self.knight_moves(p, self.chosen as usize)),
            Phase::FreeWall => nodes(out, A_WALL, self.wall_spots(p)),
            Phase::InventorFirst => out.extend(self.swappable().map(|t| A_TILE + t as u16)),
            Phase::InventorSecond => {
                let n = self.number[self.chosen as usize];
                out.extend(self.swappable().filter(|&t| self.number[t] != n).map(|t| A_TILE + t as u16));
            }
            Phase::Medicine => nodes(out, A_CITY, self.city_spots(p)),
            Phase::Promote => {
                nodes(out, A_PROMOTE, self.promotable(p));
                out.push(A_SKIP);
            }
            Phase::PlaceMerchant => tiles(out, &|t| TOPO.tile_mask[t] & self.buildings(p) != 0),
            Phase::DeserterSeat => seats(out, &|q| self.knights(q) != 0),
            Phase::DeserterPick => nodes(out, A_PICK, self.knights(p)),
            Phase::PlaceKnight => {
                nodes(out, A_KNIGHT, self.knight_spots(p));
                out.push(A_SKIP);
            }
            Phase::Diplomat => {
                let m = (0..np).fold(0, |m, q| m | self.open_roads(q));
                out.extend(bits128(m).map(|e| A_UNROAD + e as u16));
            }
            Phase::Intrigue => nodes(out, A_PICK, self.intrigue_targets(p)),
            Phase::SpySeat => seats(out, &|q| self.prog_total(q) > 0),
            Phase::SpyTake => {
                out.extend((0..KINDS).filter(|&k| self.prog[self.victim as usize][k] > 0).map(|k| A_PROG + k as u16))
            }
            Phase::MasterSeat => seats(out, &|q| self.points(q) > self.points(p) && self.hand_total(q) > 0),
            Phase::MasterTake => cards(out, 0..CARDS, &self.hand[self.victim as usize]),
            Phase::HarborGive => {
                cards(out, 0..RES, &self.hand[p]);
                out.push(A_SKIP);
            }
            Phase::HarborReturn => cards(out, RES..CARDS, &self.hand[p]),
            Phase::Fleet => out.extend((0..CARDS).filter(|&r| self.ratio(p, r) > 2).map(|r| A_CARD + r as u16)),
            Phase::NameResource => out.extend((0..RES).map(|r| A_CARD + r as u16)),
            Phase::NameCommodity => out.extend((RES..CARDS).map(|r| A_CARD + r as u16)),
        }
    }

    fn legal_turn(&self, p: usize, out: &mut Vec<u16>) {
        if !self.rolled {
            out.push(A_ROLL);
            if self.prog[p][ALCHEMIST] > 0 {
                out.extend((0..36).map(|i| A_ALCHEMIST + i));
            }
            return;
        }
        let mut nodes = |base: u16, m: u64| out.extend(bits64(m).map(|n| base + n as u16));
        if self.can_pay(p, &COST_SETTLEMENT) {
            nodes(A_SETTLE, self.settle_spots(p));
        }
        if self.can_pay(p, &COST_CITY) {
            nodes(A_CITY, self.city_spots(p));
        }
        if self.can_pay(p, &COST_WALL) {
            nodes(A_WALL, self.wall_spots(p));
        }
        if self.can_pay(p, &COST_KNIGHT) {
            if self.can_raise(p, 0) {
                nodes(A_KNIGHT, self.knight_spots(p));
            }
            nodes(A_PROMOTE, self.promotable(p));
        }
        if self.can_pay(p, &COST_ACTIVATE) {
            nodes(A_ACTIVATE, self.knights(p) & !self.active[p]);
        }
        let ready = self.ready_knights(p);
        nodes(A_MOVE, bits64(ready).filter(|&n| self.knight_moves(p, n) != 0).fold(0, |m, n| m | 1 << n));
        if self.attacked {
            nodes(A_CHASE, ready & TOPO.tile_mask[self.robber as usize]);
        }
        if self.can_pay(p, &COST_ROAD) {
            out.extend(bits128(self.road_spots(p)).map(|e| A_ROAD + e as u16));
        }
        out.extend((0..TRACKS).filter(|&t| self.can_improve(p, t, self.crane)).map(|t| A_IMPROVE + t as u16));
        out.push(A_END);
        out.extend((0..KINDS).filter(|&k| self.prog[p][k] > 0 && self.playable(p, k)).map(|k| A_PLAY + k as u16));
        for give in (0..CARDS).filter(|&r| self.hand[p][r] >= 2) {
            if self.hand[p][give] >= self.ratio(p, give) {
                out.extend((0..CARDS).filter(|&r| r != give && self.bank[r] > 0).map(|r| A_BANK + pair_index(give, r)));
            }
        }
        if self.offers_made < self.rules.offers {
            for (k, &(n, _)) in OFFER_KINDS.iter().enumerate() {
                out.extend((0..PAIRS).filter(|&i| self.hand[p][pair_from(i).0] >= n).map(|i| A_OFFER + PAIRS * k as u16 + i));
            }
        }
    }

    /// Whether the card would do anything, as far as p can tell.
    fn playable(&self, p: usize, kind: usize) -> bool {
        let any = |ok: &dyn Fn(usize) -> bool| self.others(p).any(ok);
        let mine = self.points(p);
        match kind {
            COMMERCIAL_HARBOR => total(&self.hand[p][..RES]) > 0 && any(&|q| self.hand_total(q) > 0),
            MASTER_MERCHANT => any(&|q| self.points(q) > mine && self.hand_total(q) > 0),
            MERCHANT => self.buildings(p) != 0,
            MERCHANT_FLEET => (0..CARDS).any(|r| self.ratio(p, r) > 2),
            RESOURCE_MONOPOLY | TRADE_MONOPOLY => any(&|q| self.hand_total(q) > 0),
            CRANE => !self.crane && (0..TRACKS).any(|t| self.can_improve(p, t, true)),
            ENGINEER => self.wall_spots(p) != 0,
            INVENTOR => true,
            IRRIGATION => self.bank[GRAIN] > 0 && self.tiles_beside(p, GRAIN) > 0,
            MINING => self.bank[ORE] > 0 && self.tiles_beside(p, ORE) > 0,
            MEDICINE => self.can_pay(p, &COST_MEDICINE) && self.city_spots(p) != 0,
            ROAD_BUILDING => self.road_spots(p) != 0,
            SMITH => self.promotable(p) != 0,
            BISHOP => self.attacked,
            DESERTER => any(&|q| self.knights(q) != 0),
            DIPLOMAT => (0..self.np()).any(|q| self.open_roads(q) != 0),
            INTRIGUE => self.intrigue_targets(p) != 0,
            SABOTEUR => any(&|q| self.points(q) >= mine && self.hand_total(q) > 1),
            SPY => any(&|q| self.prog_total(q) > 0),
            WARLORD => self.knights(p) & !self.active[p] != 0,
            WEDDING => any(&|q| self.points(q) > mine && self.hand_total(q) > 0),
            _ => false, // the Alchemist has actions of its own, and points are revealed at once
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

    /// p gives up cards in the open; where they go is up to the caller.
    fn lose(&mut self, p: usize, r: usize, n: u8) {
        self.hand[p][r] -= n;
        for o in 0..PLAYERS {
            self.lo[o][p][r] = self.lo[o][p][r].saturating_sub(n);
        }
    }

    fn pay_card(&mut self, p: usize, r: usize, n: u8) {
        self.lose(p, r, n);
        self.bank[r] += n;
    }

    fn pay(&mut self, p: usize, cost: &Cards) {
        for (r, &n) in cost.iter().enumerate().filter(|x| *x.1 > 0) {
            self.pay_card(p, r, n);
        }
    }

    fn hand_over(&mut self, from: usize, to: usize, r: usize, n: u8) {
        self.lose(from, r, n);
        self.hand[to][r] += n;
        for o in 0..PLAYERS {
            self.lo[o][to][r] += n;
        }
    }

    /// One card goes from v to t. Only those two see what it is.
    fn pass_hidden(&mut self, v: usize, t: usize, r: usize) {
        let held = self.hand_total(v);
        slip(&mut self.lo, v, t, r, 0..CARDS, held);
        self.hand[v][r] -= 1;
        self.hand[t][r] += 1;
    }

    fn steal(&mut self, v: usize, t: usize, rng: &mut Rng) {
        let r = draw(&self.hand[v], rng);
        self.pass_hidden(v, t, r);
    }

    /// Offering or accepting a trade shows that p holds these cards.
    fn show(&mut self, p: usize, r: usize, n: u8) {
        for o in 0..PLAYERS {
            self.lo[o][p][r] = self.lo[o][p][r].max(n);
        }
    }

    /// p draws from a stack, if it has any cards. Points are revealed on the spot.
    fn draw_progress(&mut self, p: usize, track: usize, rng: &mut Rng) {
        let kinds = kinds_of(track);
        let known = total(&self.fresh[kinds.clone()]) == 0;
        let kind = if !known {
            let k = kinds.start + draw(&self.fresh[kinds], rng);
            self.fresh[k] -= 1;
            k
        } else if self.under_n[track] > 0 {
            let k = self.under[track][0] as usize;
            self.under[track].copy_within(1.., 0);
            self.under_n[track] -= 1;
            k
        } else {
            return;
        };
        if is_vp(kind) {
            self.vp_card[(kind == CONSTITUTION) as usize] = p as u8;
            return;
        }
        self.prog[p][kind] += 1;
        for o in 0..PLAYERS {
            self.plo[o][p][kind] += (known || o == p) as u8;
        }
    }

    /// Show a progress card and put it back under its stack.
    fn return_progress(&mut self, p: usize, kind: usize) {
        self.prog[p][kind] -= 1;
        for o in 0..PLAYERS {
            self.plo[o][p][kind] = self.plo[o][p][kind].saturating_sub(1);
        }
        let t = track_of(kind);
        self.under[t][self.under_n[t] as usize] = kind as u8;
        self.under_n[t] += 1;
    }

    // ------------------------------------------------------------ playing

    /// Play a legal action. Dice, steals and card draws come from `ch`.
    pub fn apply(&mut self, a: u16, ch: &mut Chance) {
        let p = self.actor as usize;
        let node = |base: u16| (a - base) as usize;
        match a {
            A_ROAD..A_UNROAD => self.build_road(a as usize, p),
            A_UNROAD..A_SETTLE => {
                let e = node(A_UNROAD);
                let q = (0..self.np()).find(|&q| self.road[q] >> e & 1 == 1).unwrap();
                self.road[q] &= !(1 << e);
                self.update_longest();
                self.chosen = e as u8;
                if q == p && self.road_spots(p) & !(1 << e) != 0 {
                    self.free_roads = 1;
                    self.phase = Phase::FreeRoad;
                } else {
                    self.advance();
                }
            }
            A_SETTLE..A_CITY => {
                let n = node(A_SETTLE);
                self.settle[p] |= 1 << n;
                if self.phase == Phase::SetupSettle {
                    self.last_node = n as u8;
                    self.phase = Phase::SetupRoad;
                } else {
                    self.pay(p, &COST_SETTLEMENT);
                    self.update_longest(); // may cut someone's road
                }
            }
            A_CITY..A_WALL => self.build_city(node(A_CITY), p),
            A_WALL..A_KNIGHT => {
                if self.phase == Phase::Turn {
                    self.pay(p, &COST_WALL);
                }
                self.wall[p] |= 1 << node(A_WALL);
                self.advance();
            }
            A_KNIGHT..A_ACTIVATE => {
                let n = node(A_KNIGHT);
                if self.phase == Phase::PlaceKnight {
                    self.put_knight(p, n, self.chosen as usize, self.chosen_active);
                } else {
                    self.pay(p, &COST_KNIGHT);
                    self.put_knight(p, n, 0, false);
                }
                self.update_longest();
                self.advance();
            }
            A_ACTIVATE..A_PROMOTE => {
                self.pay(p, &COST_ACTIVATE);
                self.active[p] |= 1 << node(A_ACTIVATE);
                self.woke |= 1 << node(A_ACTIVATE);
            }
            A_PROMOTE..A_MOVE => {
                let n = node(A_PROMOTE);
                let s = self.strength(p, n) as usize - 1;
                self.knight[p][s] &= !(1 << n);
                self.knight[p][s + 1] |= 1 << n;
                self.promoted |= 1 << n;
                if self.phase == Phase::Turn {
                    self.pay(p, &COST_KNIGHT);
                } else {
                    self.promotes -= 1;
                    if self.promotes == 0 || self.promotable(p) == 0 {
                        self.promotes = 0;
                        self.advance();
                    }
                }
            }
            A_MOVE..A_CHASE => {
                self.chosen = node(A_MOVE) as u8;
                self.phase = Phase::MoveKnight;
            }
            A_CHASE..A_PICK => {
                self.active[p] &= !(1 << node(A_CHASE));
                self.robber_due = true;
                self.advance();
            }
            A_PICK..A_TILE => self.pick_node(node(A_PICK), p),
            A_TILE..A_ROLL => self.pick_tile(node(A_TILE), p, ch),
            A_ROLL | A_ALCHEMIST..A_IMPROVE => {
                let (mut red, mut yellow) = (ch.dice.below(6) as u8 + 1, ch.dice.below(6) as u8 + 1);
                let event = ch.dice.below(6);
                if a != A_ROLL {
                    let i = (a - A_ALCHEMIST) as u8;
                    (red, yellow) = (i / 6 + 1, i % 6 + 1);
                    self.return_progress(p, ALCHEMIST);
                }
                self.roll(red, yellow, (event < TRACKS).then_some(event), ch);
            }
            A_END => {
                self.ending = true;
                self.advance();
            }
            A_SKIP => match self.phase {
                Phase::HarborGive => self.next_harbor(self.victim as usize),
                _ => {
                    (self.free_roads, self.promotes) = (0, 0);
                    self.advance();
                }
            },
            A_IMPROVE..A_STACK => self.improve((a - A_IMPROVE) as usize, p),
            A_STACK..A_PLAY => {
                self.reward &= !(1 << p);
                self.draw_progress(p, (a - A_STACK) as usize, &mut ch.cards);
                self.advance();
            }
            A_PLAY..A_PROG => self.play_card((a - A_PLAY) as usize, p),
            A_PROG..A_CARD => {
                let k = (a - A_PROG) as usize;
                if self.phase == Phase::SpyTake {
                    let v = self.victim as usize;
                    let like = kinds_of(track_of(k));
                    let held = total(&self.prog[v][like.clone()]);
                    slip(&mut self.plo, v, p, k, like, held);
                    self.prog[v][k] -= 1;
                    self.prog[p][k] += 1;
                } else {
                    self.return_progress(p, k);
                }
                self.advance();
            }
            A_CARD..A_SEAT => self.pick_card((a - A_CARD) as usize, p),
            A_SEAT..A_BANK => {
                let v = self.seat((a - A_SEAT) as usize + 1);
                self.victim = v as u8;
                match self.phase {
                    Phase::Steal => {
                        self.steal(v, p, &mut ch.cards);
                        self.advance();
                    }
                    Phase::DeserterSeat => {
                        self.actor = v as u8;
                        self.phase = Phase::DeserterPick;
                    }
                    Phase::SpySeat => {
                        self.plo[p][v] = self.prog[v]; // the spy sees them all
                        self.phase = Phase::SpyTake;
                    }
                    _ => {
                        self.lo[p][v] = self.hand[v];
                        self.take = self.hand_total(v).min(2);
                        self.phase = Phase::MasterTake;
                    }
                }
            }
            A_BANK..A_OFFER => {
                let (give, get) = pair_from(a - A_BANK);
                self.pay_card(p, give, self.ratio(p, give));
                self.gain(p, get, 1);
            }
            A_OFFER..A_ACCEPT => {
                let k = a - A_OFFER;
                let (give, get) = pair_from(k % PAIRS);
                let (n, m) = OFFER_KINDS[(k / PAIRS) as usize];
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

    fn close_offer(&mut self) {
        self.give = (0, 0);
        self.get = (0, 0);
        self.accepted = 0;
        self.advance();
    }

    /// Ask for the next outstanding decision, or go back to the turn (or end it).
    fn advance(&mut self) {
        let np = self.np();
        let order = |ok: &dyn Fn(usize) -> bool| (0..np).map(|k| (self.cur as usize + k) % np).find(|&p| ok(p));
        let bit = |m: u8| move |p: usize| m >> p & 1 == 1;
        let (phase, actor) = if let Some(p) = order(&|p| p != self.cur as usize && self.prog_total(p) > HAND_LIMIT) {
            (Phase::ProgDiscard, p)
        } else if let Some(d) = self.displaced {
            (Phase::Relocate, d.owner as usize)
        } else if let Some(p) = order(&bit(self.lose_city)) {
            (Phase::LoseCity, p)
        } else if let Some(p) = order(&bit(self.reward)).filter(|_| (0..TRACKS).any(|t| self.stack_size(t) > 0)) {
            (Phase::PickStack, p)
        } else if self.dice != 0 {
            self.reward = 0;
            self.produce();
            return self.advance();
        } else if let Some(p) = order(&|p| self.discard[p] > 0) {
            (Phase::Discard, p)
        } else if let Some(p) = order(&bit(self.aqueduct)).filter(|_| total(&self.bank[..RES]) > 0) {
            (Phase::Aqueduct, p)
        } else if let Some(p) = order(&|p| self.gift[p] > 0) {
            (Phase::Gift, p)
        } else if self.robber_due {
            (Phase::Robber, self.cur as usize)
        } else if self.ending && self.prog_total(self.cur as usize) > HAND_LIMIT {
            (Phase::ProgDiscard, self.cur as usize)
        } else {
            if self.ending {
                self.end_turn();
            }
            self.aqueduct = 0;
            (Phase::Turn, self.cur as usize)
        };
        self.phase = phase;
        self.actor = actor as u8;
        // Leftovers of finished steps would make equal positions look different.
        if phase == Phase::Turn {
            (self.chosen, self.chosen_active, self.victim, self.take, self.last_node) = (0, false, 0, 0, 0);
        }
    }

    fn build_road(&mut self, e: usize, p: usize) {
        self.road[p] |= 1 << e;
        match self.phase {
            Phase::SetupRoad => return self.next_setup(),
            Phase::FreeRoad => self.free_roads -= 1,
            _ => self.pay(p, &COST_ROAD),
        }
        self.update_longest();
        if self.phase == Phase::FreeRoad && (self.free_roads == 0 || self.road_spots(p) == 0) {
            self.free_roads = 0;
            self.advance();
        }
    }

    fn build_city(&mut self, n: usize, p: usize) {
        self.settle[p] &= !(1 << n);
        self.tilted[p] &= !(1 << n);
        self.city[p] |= 1 << n;
        match self.phase {
            Phase::SetupSettle => {
                self.last_node = n as u8;
                for t in TOPO.node_tiles[n].into_iter().filter(|&t| t != NONE8) {
                    let r = self.terrain[t as usize];
                    if r != DESERT {
                        self.gain(p, r as usize, 1);
                    }
                }
                self.phase = Phase::SetupRoad;
            }
            Phase::Medicine => {
                self.pay(p, &COST_MEDICINE);
                self.advance();
            }
            _ => self.pay(p, &COST_CITY),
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
        self.last_node = 0;
    }

    fn put_knight(&mut self, p: usize, n: usize, s: usize, active: bool) {
        self.knight[p][s] |= 1 << n;
        if active {
            self.active[p] |= 1 << n;
        }
    }

    /// Take a knight off the board. Returns its strength, minus 1, and whether it was active.
    fn lift_knight(&mut self, p: usize, n: usize) -> (usize, bool) {
        let s = self.strength(p, n) as usize - 1;
        let active = self.active[p] >> n & 1 == 1;
        self.knight[p][s] &= !(1 << n);
        self.active[p] &= !(1 << n);
        self.woke &= !(1 << n);
        (s, active)
    }

    /// Push away the knight on corner n. With nowhere to go, it returns to its owner's supply.
    fn displace(&mut self, n: usize, by: Option<(usize, usize)>) {
        let owner = self.knight_owner(n).unwrap();
        let (strength, active) = self.lift_knight(owner, n);
        if let Some((p, s)) = by {
            self.put_knight(p, n, s, false);
        }
        if self.travel(owner, n).0 != 0 {
            self.displaced = Some(Displaced { owner: owner as u8, from: n as u8, strength: strength as u8, active });
        }
    }

    fn pick_node(&mut self, n: usize, p: usize) {
        match self.phase {
            Phase::Relocate => {
                let d = self.displaced.take().unwrap();
                self.put_knight(p, n, d.strength as usize, d.active);
                self.update_longest();
            }
            Phase::LoseCity => {
                self.lose_city &= !(1 << p);
                self.city[p] &= !(1 << n);
                self.wall[p] &= !(1 << n);
                if self.settle[p].count_ones() >= MAX_SETTLEMENTS {
                    self.tilted[p] |= 1 << n;
                }
                self.settle[p] |= 1 << n;
            }
            Phase::Metropolis => {
                self.metro_owner[self.chosen as usize] = p as u8;
                self.metro_node[self.chosen as usize] = n as u8;
            }
            Phase::MoveKnight => {
                let from = self.chosen as usize;
                let (s, _) = self.lift_knight(p, from); // acting uses up the knight
                if self.promoted >> from & 1 == 1 {
                    self.promoted = self.promoted & !(1 << from) | 1 << n;
                }
                if self.all_knights() >> n & 1 == 1 {
                    self.displace(n, Some((p, s)));
                } else {
                    self.put_knight(p, n, s, false);
                }
                self.update_longest();
            }
            Phase::Intrigue => {
                self.displace(n, None);
                self.update_longest();
            }
            Phase::DeserterPick => {
                let (s, active) = self.lift_knight(p, n);
                self.update_longest();
                let c = self.cur as usize;
                // The same strength if there is such a piece left, or else a basic knight.
                let s = if self.can_raise(c, s) { s } else { 0 };
                if self.can_raise(c, s) && self.knight_spots(c) != 0 {
                    (self.chosen, self.chosen_active) = (s as u8, active);
                    self.actor = self.cur;
                    self.phase = Phase::PlaceKnight;
                    return;
                }
            }
            _ => unreachable!("no corner to pick in {:?}", self.phase),
        }
        self.advance();
    }

    fn pick_tile(&mut self, t: usize, p: usize, ch: &mut Chance) {
        match self.phase {
            Phase::Robber => {
                self.robber = t as u8;
                self.robber_due = false;
                let m = self.victims(t).fold(0u8, |m, v| m | 1 << v);
                if m.count_ones() > 1 {
                    self.phase = Phase::Steal;
                    return;
                }
                if m != 0 {
                    self.steal(m.trailing_zeros() as usize, p, &mut ch.cards);
                }
            }
            Phase::Bishop => {
                self.robber = t as u8;
                let m = self.victims(t).fold(0u8, |m, v| m | 1 << v);
                for v in (0..self.np()).filter(|v| m >> v & 1 == 1) {
                    self.steal(v, p, &mut ch.cards);
                }
            }
            Phase::PlaceMerchant => {
                self.merchant = t as u8;
                self.merchant_owner = p as u8;
            }
            Phase::InventorFirst => {
                self.chosen = t as u8;
                self.phase = Phase::InventorSecond;
                return;
            }
            _ => self.number.swap(self.chosen as usize, t),
        }
        self.advance();
    }

    fn pick_card(&mut self, r: usize, p: usize) {
        let c = self.cur as usize;
        match self.phase {
            Phase::Discard => {
                self.pay_card(p, r, 1);
                self.discard[p] -= 1;
            }
            Phase::Aqueduct => {
                self.aqueduct &= !(1 << p);
                self.gain(p, r, 1);
            }
            Phase::Gift => {
                self.gift[p] -= 1;
                self.pass_hidden(p, c, r);
            }
            Phase::MasterTake => {
                self.pass_hidden(self.victim as usize, p, r);
                self.take -= 1;
                if self.take > 0 {
                    return;
                }
            }
            Phase::HarborGive => {
                let v = self.victim as usize;
                if total(&self.hand[v][RES..]) == 0 {
                    return self.next_harbor(v); // nothing to swap: the card comes back
                }
                self.give = (r as u8, 1);
                self.actor = v as u8;
                self.phase = Phase::HarborReturn;
                return;
            }
            Phase::HarborReturn => {
                self.pass_hidden(c, p, self.give.0 as usize);
                self.pass_hidden(p, c, r);
                self.give = (0, 0);
                return self.next_harbor(p);
            }
            Phase::Fleet => self.fleet |= 1 << r,
            _ => {
                let most = if r < RES { 2 } else { 1 };
                for v in (0..self.np()).filter(|&v| v != p) {
                    let n = self.hand[v][r].min(most);
                    if n > 0 {
                        self.hand_over(v, p, r, n);
                    }
                }
            }
        }
        self.advance();
    }

    /// Commercial Harbor: on to the next opponent after v who has any cards.
    fn next_harbor(&mut self, v: usize) {
        let (np, c) = (self.np(), self.cur as usize);
        self.actor = self.cur;
        let from = (v + np - c) % np + 1;
        let next = (from..np).map(|k| (c + k) % np).find(|&q| self.hand_total(q) > 0);
        match next {
            Some(q) if total(&self.hand[c][..RES]) > 0 => {
                self.victim = q as u8;
                self.phase = Phase::HarborGive;
            }
            _ => self.advance(),
        }
    }

    fn improve(&mut self, t: usize, p: usize) {
        self.pay_card(p, RES + t, self.improve_cost(p, t, self.crane));
        self.crane = false;
        self.level[p][t] += 1;
        let owner = self.metro_owner[t];
        let wins = match self.level[p][t] {
            4 => owner == NONE8,
            5 => owner == NONE8 || owner != p as u8 && self.level[owner as usize][t] < TOP_LEVEL,
            _ => false,
        };
        if wins {
            (self.metro_owner[t], self.metro_node[t]) = (NONE8, NONE8);
            self.chosen = t as u8;
            self.phase = Phase::Metropolis;
        }
    }

    fn play_card(&mut self, kind: usize, p: usize) {
        self.return_progress(p, kind);
        let points: [u8; PLAYERS] = std::array::from_fn(|q| self.points(q));
        self.phase = match kind {
            COMMERCIAL_HARBOR => return self.next_harbor(p),
            MASTER_MERCHANT => Phase::MasterSeat,
            MERCHANT => Phase::PlaceMerchant,
            MERCHANT_FLEET => Phase::Fleet,
            RESOURCE_MONOPOLY => Phase::NameResource,
            TRADE_MONOPOLY => Phase::NameCommodity,
            ENGINEER => Phase::FreeWall,
            INVENTOR => Phase::InventorFirst,
            MEDICINE => Phase::Medicine,
            BISHOP => Phase::Bishop,
            DESERTER => Phase::DeserterSeat,
            DIPLOMAT => Phase::Diplomat,
            INTRIGUE => Phase::Intrigue,
            SPY => Phase::SpySeat,
            ROAD_BUILDING => {
                self.free_roads = 2;
                self.chosen = NONE8; // both roads must be built if they fit
                Phase::FreeRoad
            }
            SMITH => {
                self.promotes = 2;
                Phase::Promote
            }
            _ => {
                match kind {
                    CRANE => self.crane = true,
                    IRRIGATION | MINING => {
                        let r = if kind == MINING { ORE } else { GRAIN };
                        self.gain(p, r, (2 * self.tiles_beside(p, r)).min(self.bank[r]));
                    }
                    WARLORD => {
                        let asleep = self.knights(p) & !self.active[p];
                        self.active[p] |= asleep;
                        self.woke |= asleep;
                    }
                    SABOTEUR => {
                        for q in self.others(p).filter(|&q| points[q] >= points[p]) {
                            self.discard[q] = self.hand_total(q) / 2;
                        }
                    }
                    WEDDING => {
                        for q in self.others(p).filter(|&q| points[q] > points[p]) {
                            self.gift[q] = self.hand_total(q).min(2);
                        }
                    }
                    _ => unreachable!("card {kind} can't be played"),
                }
                return self.advance();
            }
        };
    }

    /// Resolve the dice. `gate` is the track shown by the event die, or None for a ship.
    pub fn roll(&mut self, red: u8, yellow: u8, gate: Option<usize>, ch: &mut Chance) {
        self.rolled = true;
        self.dice = red + yellow;
        match gate {
            Some(t) => {
                for k in 0..self.np() {
                    let p = self.seat(k);
                    if self.level[p][t] > 0 && red <= self.level[p][t] + 1 {
                        self.draw_progress(p, t, &mut ch.cards);
                    }
                }
            }
            None => {
                self.ship += 1;
                if self.ship == SHIP_STEPS {
                    self.attack();
                }
            }
        }
        self.advance();
    }

    fn attack(&mut self) {
        self.ship = 0;
        self.attacked = true;
        let np = self.np();
        let brave: [u8; PLAYERS] = std::array::from_fn(|p| self.defence(p));
        let mask = |ok: &dyn Fn(usize) -> bool| (0..np).filter(|&p| ok(p)).fold(0u8, |m, p| m | 1 << p);
        if self.barbarians() > total(&brave) {
            let at_risk = mask(&|p| self.plain_cities(p) != 0);
            let least = (0..np).filter(|p| at_risk >> p & 1 == 1).map(|p| brave[p]).min();
            self.lose_city = at_risk & mask(&|p| Some(brave[p]) == least);
        } else {
            let most = *brave.iter().max().unwrap();
            let best = mask(&|p| most > 0 && brave[p] == most);
            match best.count_ones() {
                0 => {}
                1 => self.defender[best.trailing_zeros() as usize] += 1,
                _ => self.reward = best,
            }
        }
        self.active = [0; PLAYERS];
    }

    fn produce(&mut self) {
        let d = std::mem::take(&mut self.dice);
        if d == 7 {
            for p in 0..self.np() {
                let n = self.hand_total(p);
                self.discard[p] = if n > self.safe_hand(p) { n / 2 } else { 0 };
            }
            self.robber_due = self.attacked;
            return;
        }
        let mut due = [[0u8; CARDS]; PLAYERS];
        for t in (0..TILES).filter(|&t| self.number[t] == d && t != self.robber as usize) {
            let (r, m) = (self.terrain[t] as usize, TOPO.tile_mask[t]);
            for (p, due) in due.iter_mut().enumerate() {
                let cities = (self.city[p] & m).count_ones() as u8;
                due[r] += (self.settle[p] & m).count_ones() as u8 + cities;
                due[city_extra(r)] += cities;
            }
        }
        let mut got = [0u8; PLAYERS];
        for r in 0..CARDS {
            let wanted: u8 = due.iter().map(|d| d[r]).sum();
            let owed = due.iter().filter(|d| d[r] > 0).count();
            if wanted > self.bank[r] && owed > 1 {
                continue; // too few cards for everyone: nobody gets any
            }
            for p in 0..self.np() {
                let n = due[p][r].min(self.bank[r]);
                if n > 0 {
                    self.gain(p, r, n);
                    got[p] += n;
                }
            }
        }
        self.aqueduct = (0..self.np()).filter(|&p| got[p] == 0 && self.level[p][SCIENCE] >= 3).fold(0, |m, p| m | 1 << p);
    }

    fn end_turn(&mut self) {
        self.turn += 1;
        self.cur = ((self.cur as usize + 1) % self.np()) as u8;
        self.ending = false;
        self.rolled = false;
        self.woke = 0;
        self.promoted = 0;
        self.crane = false;
        self.fleet = 0;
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
            self.road_len[p] = crate::game::longest_path(self.road[p], self.foreign(p));
        }
        self.longest = crate::game::longest_holder(&self.road_len[..self.np()], self.longest);
    }
}

/// The second card a city makes on terrain r: a commodity, or the same resource again.
pub fn city_extra(r: usize) -> usize {
    match r {
        WOOL => CLOTH,
        LUMBER => PAPER,
        ORE => COIN,
        _ => r,
    }
}
