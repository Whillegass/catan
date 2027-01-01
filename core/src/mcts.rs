//! Batched tree search over many concurrent games, for a game with dice and hidden cards.
//!
//! Python drives the loop, as in quoridor-zero:
//!   1. `select` walks every game's tree to one position that needs the network and writes it to
//!      the batch (bot moves, forced moves, finished games and move choice happen internally).
//!   2. Python runs the batch through the network.
//!   3. `backup` expands those positions and passes their values up.
//!
//! The search never peeks. Each simulation starts from a fresh guess at the cards the searching
//! player can't see (`State::guess_hidden`) and rolls its own dice. Tree nodes are looked up by
//! what the player to act there knows (`State::info_key`), so a choice is always averaged over
//! every guess and roll that player couldn't tell apart.

use crate::game::{Chance, Rules, State, DRAW, PLAYERS};
use crate::rng::Rng;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// What the search needs from a game. Both the base game and Cities & Knights provide it.
pub trait Position: Copy + Send + Sync {
    const N_ACTIONS: usize;
    const ENC_LEN: usize;
    /// A new game on a random board.
    fn deal(rules: Rules, rng: &mut Rng) -> Self;
    fn rules(&self) -> &Rules;
    /// Who decides now.
    fn actor(&self) -> usize;
    /// Whose turn it is.
    fn cur(&self) -> usize;
    fn turn(&self) -> usize;
    /// Winning seat, or `ONGOING` or `DRAW`.
    fn winner(&self) -> i8;
    fn points(&self, p: usize) -> u8;
    fn legal(&self, out: &mut Vec<u16>);
    fn apply(&mut self, a: u16, ch: &mut Chance);
    /// The network's input: the position as the player to act sees it.
    fn encode(&self, out: &mut [f32]);
    /// Fingerprint of everything the player to act knows.
    fn info_key(&self) -> u64;
    /// A full state that player o could be in, with the cards o can't see dealt at random.
    fn guess_hidden(&self, o: usize, rng: &mut Rng) -> Self;
    fn bot_move(&self, kind: u8, rng: &mut Rng) -> u16;

    fn np(&self) -> usize {
        self.rules().players as usize
    }
    fn is_terminal(&self) -> bool {
        self.winner() != crate::game::ONGOING
    }
    /// The seat `k` places after the player to act.
    fn seat(&self, k: usize) -> usize {
        (self.actor() + k) % self.np()
    }
}

impl Position for State {
    const N_ACTIONS: usize = crate::game::N_ACTIONS;
    const ENC_LEN: usize = crate::encode::ENC_LEN;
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
        State::encode(self, out)
    }
    fn info_key(&self) -> u64 {
        State::info_key(self)
    }
    fn guess_hidden(&self, o: usize, rng: &mut Rng) -> State {
        State::guess_hidden(self, o, rng)
    }
    fn bot_move(&self, kind: u8, rng: &mut Rng) -> u16 {
        crate::bot::bot_move(kind, self, rng)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PoolConfig {
    pub n_games: u32,
    /// Players per game; 0 mixes 2, 3 and 4.
    pub players: u32,
    pub target: u32,
    pub max_turns: u32,
    /// Trade offers per turn in games with 3 or more players.
    pub offers: u32,
    pub sims: u32,
    /// With `full_frac` < 1, only that share of moves gets `sims` simulations and is recorded for
    /// training. The rest get `fast_sims`, which finishes more games for the same work.
    pub fast_sims: u32,
    pub full_frac: f32,
    pub cpuct: f32,
    pub fpu_reduction: f32,
    pub dirichlet_eps: f32,
    /// Dirichlet alpha = dirichlet_total / number_of_legal_moves.
    pub dirichlet_total: f32,
    /// Sample moves in proportion to visits for this many choices per game, then play the best.
    pub temp_moves: u32,
    /// Weight of the search's own estimate (against the game's result) in the value target.
    pub q_mix: f32,
    /// Share of a bot's moves played at random instead, for variety in lessons from bots. Its own
    /// choice is what gets recorded.
    pub bot_random: f32,
    /// Stop after this many games (0 = run forever, i.e. self-play).
    pub max_games: u32,
    pub record_samples: u32,
    /// 1 = pool plays moves itself; 0 = stop when the search is done (analysis).
    pub auto_play: u32,
    pub n_threads: u32,
    /// 1 = reuse network answers from this game's previous search. Call `forget_evals` whenever
    /// the network changes.
    pub reuse_evals: u32,
    pub seed: u64,
}

/// Seats' kinds [4], winner (4 = undecided), turns, players, points [4], choices made,
/// and the slot that played it.
pub const RESULT_LEN: usize = 13;

struct Node {
    edge_start: u32,
    edge_count: u16,
    n: u32,
    /// The network's chance of winning for each seat.
    value: [f32; PLAYERS],
}

#[derive(Clone, Copy)]
struct Edge {
    action: u16,
    /// The network's share, with exploration noise mixed in at the root.
    prior: f32,
    /// The network's share as it gave it.
    clean: f32,
    n: u32,
    /// Sum of win chances for the player who acts at the parent node.
    w: f32,
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    index: HashMap<u64, u32>,
    /// Network that evaluated this tree.
    net: u8,
}

impl Tree {
    fn clear(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.index.clear();
    }

    fn edges_of(&self, node: usize) -> &[Edge] {
        let n = &self.nodes[node];
        &self.edges[n.edge_start as usize..n.edge_start as usize + n.edge_count as usize]
    }
}

pub struct Sample {
    pub enc: Vec<f32>,
    /// Visit shares; -1 marks moves that weren't legal.
    pub pi: Vec<f32>,
    /// Win target by seat, counted from the player to act.
    pub z: [f32; PLAYERS],
}

struct Step {
    node: u32,
    edge: u32,
    actor: u8,
}

/// A recorded choice, waiting for the game to end.
struct Lesson {
    enc: Vec<f32>,
    pi: Vec<f32>,
    actor: u8,
    /// The search's estimate of each seat's win chance; bots have none.
    estimate: Option<[f32; PLAYERS]>,
}

struct Slot<G> {
    id: u32,
    state: G,
    chance: Chance,
    tree: Tree,
    /// The previous search of this game, kept only for its network answers.
    prev: Tree,
    rng: Rng,
    kinds: [u8; PLAYERS],
    sims_done: u32,
    /// This search is a long one that will be recorded.
    full: bool,
    path: Vec<Step>,
    leaf: G,
    leaf_key: u64,
    pending: bool,
    ready: bool,
    active: bool,
    choices: u32,
    history: Vec<Lesson>,
    out_samples: Vec<Sample>,
    out_results: Vec<[i32; RESULT_LEN]>,
    moves_played: u64,
    past_sims: u64,
    legal: Vec<u16>,
    noise: Vec<f32>,
    priors: Vec<f32>,
}

fn new_game<G: Position>(cfg: &PoolConfig, seed: u64) -> (G, Chance) {
    let mut rng = Rng::new(seed);
    let players = if cfg.players == 0 { 2 + rng.below(3) as u8 } else { cfg.players as u8 };
    let rules = Rules {
        players,
        target: cfg.target as u8,
        max_turns: cfg.max_turns as u16,
        offers: if players > 2 { cfg.offers as u8 } else { 0 },
    };
    (G::deal(rules, &mut rng), Chance::new(seed))
}

impl<G: Position> Slot<G> {
    fn new(cfg: &PoolConfig, id: usize, seed: u64, active: bool) -> Slot<G> {
        let mut rng = Rng::new(seed);
        let (state, chance): (G, Chance) = new_game(cfg, rng.next_u64());
        let mut s = Slot {
            id: id as u32,
            state,
            chance,
            tree: Tree::default(),
            prev: Tree::default(),
            rng,
            kinds: [0; PLAYERS],
            sims_done: 0,
            full: true,
            path: Vec::with_capacity(64),
            leaf: state,
            leaf_key: 0,
            pending: false,
            ready: false,
            active,
            choices: 0,
            history: Vec::new(),
            out_samples: Vec::new(),
            out_results: Vec::new(),
            moves_played: 0,
            past_sims: 0,
            legal: Vec::with_capacity(128),
            noise: Vec::with_capacity(128),
            priors: Vec::with_capacity(128),
        };
        s.reset_tree(cfg);
        s
    }

    fn reset_tree(&mut self, cfg: &PoolConfig) {
        self.tree.clear();
        self.past_sims += self.sims_done as u64;
        self.sims_done = 0;
        self.pending = false;
        self.ready = false;
        self.full = cfg.full_frac >= 1.0 || self.rng.f64() < cfg.full_frac as f64;
    }

    fn start(&mut self, cfg: &PoolConfig, state: G, chance: Chance) {
        self.state = state;
        self.chance = chance;
        self.choices = 0;
        self.history.clear();
        self.prev.clear();
        self.reset_tree(cfg);
    }

    fn forget_evals(&mut self) {
        self.prev.clear();
    }

    fn sims(&self, cfg: &PoolConfig) -> u32 {
        if self.full { cfg.sims } else { cfg.fast_sims }.max(2) // the first only opens the root
    }

    fn select(&mut self, cfg: &PoolConfig, out: &mut [f32], started: &AtomicU64) -> (bool, u8) {
        self.pending = false;
        loop {
            if !self.active || self.ready {
                return (false, 0);
            }
            if self.state.is_terminal() {
                if cfg.auto_play == 0 {
                    self.ready = true;
                    return (false, 0);
                }
                self.finish_game(cfg, started);
                continue;
            }
            let kind = self.kinds[self.state.actor()];
            if kind >= 100 {
                let a = self.bot_choice(cfg, kind);
                self.play(cfg, a);
                continue;
            }
            if self.tree.nodes.is_empty() {
                self.state.legal(&mut self.legal);
                if self.legal.len() == 1 && cfg.auto_play != 0 {
                    let a = self.legal[0];
                    self.play(cfg, a);
                    continue;
                }
            }
            if self.sims_done >= self.sims(cfg) {
                if cfg.auto_play == 0 {
                    self.ready = true;
                    return (false, 0);
                }
                let a = self.choose_and_record(cfg);
                self.play(cfg, a);
                continue;
            }
            self.tree.net = kind;
            if self.descend(cfg) {
                if cfg.reuse_evals != 0 && self.expand_from_prev(cfg) {
                    continue;
                }
                self.leaf.encode(out);
                self.pending = true;
                return (true, kind);
            }
        }
    }

    fn bot_choice(&mut self, cfg: &PoolConfig, kind: u8) -> u16 {
        let a = self.state.bot_move(kind, &mut self.rng);
        if cfg.record_samples == 0 && cfg.bot_random <= 0.0 {
            return a;
        }
        self.state.legal(&mut self.legal);
        if self.legal.len() == 1 {
            return a;
        }
        if cfg.record_samples != 0 && self.full {
            let mut pi = vec![-1.0; G::N_ACTIONS];
            self.legal.iter().for_each(|&x| pi[x as usize] = 0.0);
            pi[a as usize] = 1.0;
            self.record(pi, None);
        }
        if self.rng.f64() < cfg.bot_random as f64 { self.legal[self.rng.below(self.legal.len())] } else { a }
    }

    fn record(&mut self, pi: Vec<f32>, estimate: Option<[f32; PLAYERS]>) {
        let mut enc = vec![0.0; G::ENC_LEN];
        self.state.encode(&mut enc);
        self.history.push(Lesson { enc, pi, actor: self.state.actor() as u8, estimate });
    }

    /// One simulation. Returns true if it reached a new position (now in `leaf`), or false if it
    /// ran to the end of the game, whose result is already passed up.
    fn descend(&mut self, cfg: &PoolConfig) -> bool {
        self.path.clear();
        let mut s = self.state.guess_hidden(self.state.actor(), &mut self.rng);
        // Fresh dice and draws for every simulation.
        let mut chance = Chance::new(self.rng.next_u64());
        loop {
            if s.is_terminal() {
                self.backup(&result(&s));
                return false;
            }
            let key = s.info_key();
            let Some(&ni) = self.tree.index.get(&key) else {
                s.legal(&mut self.legal);
                // Skip over forced moves, except at the root, which must stay a node.
                if self.legal.len() == 1 && !self.tree.nodes.is_empty() {
                    s.apply(self.legal[0], &mut chance);
                    continue;
                }
                self.leaf = s;
                self.leaf_key = key;
                return true;
            };
            let node = &self.tree.nodes[ni as usize];
            let explore = cfg.cpuct * (node.n.max(1) as f32).sqrt();
            let fpu = node.value[s.actor()] - cfg.fpu_reduction;
            let (mut best, mut pick) = (f32::NEG_INFINITY, 0);
            for (i, e) in self.tree.edges_of(ni as usize).iter().enumerate() {
                let q = if e.n > 0 { e.w / e.n as f32 } else { fpu };
                let score = q + explore * e.prior / (1.0 + e.n as f32);
                if score > best {
                    (best, pick) = (score, i);
                }
            }
            let ei = node.edge_start + pick as u32;
            self.path.push(Step { node: ni, edge: ei, actor: s.actor() as u8 });
            s.apply(self.tree.edges[ei as usize].action, &mut chance);
        }
    }

    /// Pass each seat's win chance up the path.
    fn backup(&mut self, v: &[f32; PLAYERS]) {
        for st in &self.path {
            let e = &mut self.tree.edges[st.edge as usize];
            e.n += 1;
            e.w += v[st.actor as usize];
            self.tree.nodes[st.node as usize].n += 1;
        }
        self.sims_done += 1;
    }

    /// `value` is each seat's win chance, counted from the player to act.
    fn expand_and_backup(&mut self, cfg: &PoolConfig, policy: &[f32], value: &[f32]) {
        if !self.pending {
            return;
        }
        self.pending = false;
        let s = self.leaf;
        s.legal(&mut self.legal);
        let clean = |x: f32| if x.is_finite() { x } else { 0.0 };
        let mut v = [0.0; PLAYERS];
        for (k, &x) in value.iter().enumerate().take(s.np()) {
            v[s.seat(k)] = clean(x).clamp(0.0, 1.0);
        }
        self.priors.clear();
        self.priors.extend(self.legal.iter().map(|&a| clean(policy[a as usize])));
        let max = self.priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.priors.iter_mut().for_each(|p| *p = (*p - max).exp());
        let sum: f32 = self.priors.iter().sum();
        self.priors.iter_mut().for_each(|p| *p /= sum);
        self.expand(cfg, v);
    }

    /// Expand `leaf` with the network's answer from the previous search of this game.
    fn expand_from_prev(&mut self, cfg: &PoolConfig) -> bool {
        if self.prev.net != self.tree.net {
            return false;
        }
        let Some(&i) = self.prev.index.get(&self.leaf_key) else { return false };
        let node = &self.prev.nodes[i as usize];
        let v = node.value;
        self.legal.clear();
        self.priors.clear();
        for e in self.prev.edges_of(i as usize) {
            self.legal.push(e.action);
            self.priors.push(e.clean);
        }
        self.expand(cfg, v);
        true
    }

    /// Add `leaf` to the tree with the moves in `legal` and their `priors`, then pass `v` up.
    fn expand(&mut self, cfg: &PoolConfig, v: [f32; PLAYERS]) {
        let start = self.tree.edges.len();
        self.tree.edges.extend(self.legal.iter().zip(&self.priors).map(|(&action, &prior)| Edge { action, prior, clean: prior, n: 0, w: 0.0 }));
        if self.tree.nodes.is_empty() && cfg.dirichlet_eps > 0.0 && self.full {
            let k = self.legal.len();
            let alpha = (cfg.dirichlet_total as f64 / k as f64).max(0.01);
            self.rng.dirichlet(alpha, k, &mut self.noise);
            for (e, z) in self.tree.edges.iter_mut().zip(&self.noise) {
                e.prior = (1.0 - cfg.dirichlet_eps) * e.clean + cfg.dirichlet_eps * z;
            }
        }
        self.tree.index.insert(self.leaf_key, self.tree.nodes.len() as u32);
        self.tree.nodes.push(Node { edge_start: start as u32, edge_count: self.legal.len() as u16, n: 1, value: v });
        self.backup(&v);
    }

    fn choose_and_record(&mut self, cfg: &PoolConfig) -> u16 {
        let edges = self.tree.edges_of(0);
        let total: u32 = edges.iter().map(|e| e.n).sum();
        let share = |e: &Edge| e.n as f32 / total as f32;
        let a = if self.choices < cfg.temp_moves {
            let mut x = self.rng.below(total as usize) as u32;
            let pick = edges.iter().find(|e| {
                let hit = x < e.n;
                x = x.wrapping_sub(e.n);
                hit
            });
            pick.unwrap().action
        } else {
            edges.iter().max_by(|a, b| (a.n, a.prior).partial_cmp(&(b.n, b.prior)).unwrap()).unwrap().action
        };
        if cfg.record_samples != 0 && self.full {
            let mut pi = vec![-1.0; G::N_ACTIONS];
            for e in edges {
                pi[e.action as usize] = share(e);
            }
            // The search's estimate for the player to act; the others share the rest in the
            // proportions the network gave them.
            let me = self.state.actor();
            let q = edges.iter().map(|e| e.w).sum::<f32>() / total as f32;
            let net = self.tree.nodes[0].value;
            let np = self.state.np();
            let rest: f32 = (0..np).filter(|&p| p != me).map(|p| net[p]).sum();
            let est = std::array::from_fn(|p| match p {
                _ if p >= np => 0.0,
                _ if p == me => q,
                _ if rest > 1e-6 => (1.0 - q) * net[p] / rest,
                _ => (1.0 - q) / (np - 1) as f32,
            });
            self.record(pi, Some(est));
        }
        self.choices += 1;
        a
    }

    fn play(&mut self, cfg: &PoolConfig, a: u16) {
        self.state.apply(a, &mut self.chance);
        self.moves_played += 1;
        if !self.tree.nodes.is_empty() {
            std::mem::swap(&mut self.tree, &mut self.prev);
        }
        self.reset_tree(cfg);
    }

    fn finish_game(&mut self, cfg: &PoolConfig, started: &AtomicU64) {
        let s = &self.state;
        let (np, won) = (s.np(), result(s));
        for l in self.history.drain(..) {
            let z = std::array::from_fn(|k| {
                let p = (l.actor as usize + k) % np;
                match l.estimate {
                    _ if k >= np => 0.0,
                    Some(e) => (1.0 - cfg.q_mix) * won[p] + cfg.q_mix * e[p],
                    None => won[p],
                }
            });
            self.out_samples.push(Sample { enc: l.enc, pi: l.pi, z });
        }
        let mut r = [0; RESULT_LEN];
        for p in 0..PLAYERS {
            r[p] = if p < np { self.kinds[p] as i32 } else { -1 };
            r[7 + p] = if p < np { s.points(p) as i32 } else { 0 };
        }
        (r[4], r[5], r[6]) = (s.winner() as i32, s.turn() as i32, np as i32);
        (r[11], r[12]) = (self.choices as i32, self.id as i32);
        self.out_results.push(r);
        let k = started.fetch_add(1, Ordering::SeqCst);
        if cfg.max_games > 0 && k >= cfg.max_games as u64 {
            self.active = false;
        } else {
            let (state, chance) = new_game(cfg, self.rng.next_u64());
            self.start(cfg, state, chance);
        }
    }

    fn root_stats(&self, visits: &mut [f32], values: &mut [f32]) -> f32 {
        visits.fill(0.0);
        values.fill(0.0);
        if self.tree.nodes.is_empty() {
            return 0.0;
        }
        let (mut w, mut n) = (0.0, 0.0);
        for e in self.tree.edges_of(0) {
            visits[e.action as usize] = e.n as f32;
            values[e.action as usize] = if e.n > 0 { e.w / e.n as f32 } else { 0.0 };
            w += e.w;
            n += e.n as f32;
        }
        if n > 0.0 { w / n } else { self.tree.nodes[0].value[self.state.actor()] }
    }
}

/// Each seat's share of a finished game: 1 for the winner, or an even split if undecided.
fn result<G: Position>(s: &G) -> [f32; PLAYERS] {
    std::array::from_fn(|p| match s.winner() {
        _ if p >= s.np() => 0.0,
        DRAW => 1.0 / s.np() as f32,
        w => (w as usize == p) as u8 as f32,
    })
}

pub struct Pool<G = State> {
    pub cfg: PoolConfig,
    slots: Vec<Slot<G>>,
    samples: VecDeque<Sample>,
    results: VecDeque<[i32; RESULT_LEN]>,
    started: AtomicU64,
    finished: u64,
}

/// Run `f` on every item, in small chunks that threads take from a shared queue, so slow cores
/// don't hold up fast ones.
fn each<T: Send>(items: Vec<T>, threads: usize, f: impl Fn(T) + Sync) {
    if threads <= 1 {
        items.into_iter().for_each(f);
        return;
    }
    let chunk = items.len().div_ceil(threads * 8).max(1);
    let queue = Mutex::new(items.into_iter());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let batch: Vec<T> = queue.lock().unwrap().by_ref().take(chunk).collect();
                if batch.is_empty() {
                    break;
                }
                batch.into_iter().for_each(&f);
            });
        }
    });
}

impl<G: Position> Pool<G> {
    pub fn new(cfg: PoolConfig) -> Pool<G> {
        assert!(cfg.players == 0 || (2..=4).contains(&cfg.players), "2 to 4 players, or 0 to mix them");
        let g = cfg.n_games.max(1) as usize;
        let active = |i: usize| cfg.max_games == 0 || i < cfg.max_games as usize;
        let slots = (0..g)
            .map(|i| {
                let seed = cfg.seed.wrapping_mul(6364136223846793005).wrapping_add(i as u64 * 0x9E37_79B9 + 1);
                Slot::new(&cfg, i, seed, active(i))
            })
            .collect();
        Pool {
            cfg,
            slots,
            samples: VecDeque::new(),
            results: VecDeque::new(),
            started: AtomicU64::new((0..g).filter(|&i| active(i)).count() as u64),
            finished: 0,
        }
    }

    pub fn enc_len(&self) -> usize {
        G::ENC_LEN
    }

    pub fn n_actions(&self) -> usize {
        G::N_ACTIONS
    }

    pub fn n_games(&self) -> usize {
        self.slots.len()
    }

    fn threads(&self) -> usize {
        (self.cfg.n_threads.max(1) as usize).min(self.slots.len())
    }

    /// Fill `enc` [G * ENC_LEN], `needs` [G], `net` [G]. Returns how many positions need the network.
    pub fn select(&mut self, enc: &mut [f32], needs: &mut [u8], net: &mut [u8]) -> u32 {
        let (cfg, nt, started) = (self.cfg, self.threads(), &self.started);
        let items = self.slots.iter_mut().zip(enc.chunks_mut(G::ENC_LEN)).zip(needs.iter_mut().zip(net.iter_mut())).collect();
        each(items, nt, |((s, e), (nd, nk)): ((&mut Slot<G>, &mut [f32]), (&mut u8, &mut u8))| {
            let (b, k) = s.select(&cfg, e, started);
            (*nd, *nk) = (b as u8, k);
        });
        for s in self.slots.iter_mut() {
            self.samples.extend(s.out_samples.drain(..));
            self.finished += s.out_results.len() as u64;
            self.results.extend(s.out_results.drain(..));
        }
        needs.iter().map(|&x| x as u32).sum()
    }

    /// `policy` [G * N_ACTIONS] logits, `value` [G * 4] win chances counted from the player to act.
    pub fn backup(&mut self, policy: &[f32], value: &[f32]) {
        let (cfg, nt) = (self.cfg, self.threads());
        let items = self.slots.iter_mut().zip(policy.chunks(G::N_ACTIONS)).zip(value.chunks(PLAYERS)).collect();
        each(items, nt, |((s, p), v): ((&mut Slot<G>, &[f32]), &[f32])| s.expand_and_backup(&cfg, p, v));
    }

    pub fn num_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn take_samples(&mut self, enc: &mut [f32], pi: &mut [f32], z: &mut [f32], max: usize) -> usize {
        let k = max.min(self.samples.len());
        for (i, s) in self.samples.drain(..k).enumerate() {
            enc[i * G::ENC_LEN..(i + 1) * G::ENC_LEN].copy_from_slice(&s.enc);
            pi[i * G::N_ACTIONS..(i + 1) * G::N_ACTIONS].copy_from_slice(&s.pi);
            z[i * PLAYERS..(i + 1) * PLAYERS].copy_from_slice(&s.z);
        }
        k
    }

    pub fn num_results(&self) -> usize {
        self.results.len()
    }

    pub fn take_results(&mut self, out: &mut [i32], max: usize) -> usize {
        let k = max.min(self.results.len());
        for (i, r) in self.results.drain(..k).enumerate() {
            out[i * RESULT_LEN..(i + 1) * RESULT_LEN].copy_from_slice(&r);
        }
        k
    }

    /// [games started, games finished, moves played, active slots, simulations run]
    pub fn stats(&self) -> [u64; 5] {
        let cap = if self.cfg.max_games > 0 { self.cfg.max_games as u64 } else { u64::MAX };
        [
            self.started.load(Ordering::SeqCst).min(cap),
            self.finished,
            self.slots.iter().map(|s| s.moves_played).sum(),
            self.slots.iter().filter(|s| s.active).count() as u64,
            self.slots.iter().map(|s| s.past_sims + s.sims_done as u64).sum(),
        ]
    }

    /// Restart slot g with the board, dice and deck luck of `seed` and these players in its seats.
    pub fn set_game(&mut self, g: usize, seed: u64, kinds: [u8; PLAYERS]) {
        let cfg = self.cfg;
        let (state, chance) = new_game(&cfg, seed);
        self.slots[g].kinds = kinds;
        self.slots[g].active = true;
        self.slots[g].start(&cfg, state, chance);
    }

    /// Search this position next (for analysis).
    pub fn set_state(&mut self, g: usize, state: &G) {
        let cfg = self.cfg;
        let s = &mut self.slots[g];
        let chance = Chance::new(s.rng.next_u64());
        s.active = true;
        s.start(&cfg, *state, chance);
    }

    pub fn forget_evals(&mut self) {
        self.slots.iter_mut().for_each(Slot::forget_evals);
    }

    /// Visits and mean win chance per move at the root, and the player to act's win chance.
    pub fn root_stats(&self, g: usize, visits: &mut [f32], values: &mut [f32]) -> f32 {
        self.slots[g].root_stats(visits, values)
    }
}
