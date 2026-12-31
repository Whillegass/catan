//! Search checks with a made-up network: even priors and even win chances.
use ccore::bot::*;
use ccore::encode::ENC_LEN;
use ccore::game::*;
use ccore::mcts::*;
use ccore::rng::Rng;

fn config() -> PoolConfig {
    PoolConfig {
        n_games: 1, players: 2, target: 10, max_turns: 300, offers: 2, sims: 200, fast_sims: 0, full_frac: 1.0,
        cpuct: 1.0, fpu_reduction: 0.1, dirichlet_eps: 0.0, dirichlet_total: 10.0, temp_moves: 0, q_mix: 0.0, bot_random: 0.0,
        max_games: 0, record_samples: 0, auto_play: 0, n_threads: 1, reuse_evals: 1, seed: 1,
    }
}

fn run(pool: &mut Pool) {
    let n = pool.n_games();
    let (mut enc, mut needs, mut net) = (vec![0.0; n * ENC_LEN], vec![0; n], vec![0; n]);
    let policy = vec![0.0; n * N_ACTIONS];
    let players = pool.cfg.players;
    let value: Vec<f32> = (0..n * PLAYERS).map(|i| if (i % PLAYERS) < players as usize { 1.0 / players as f32 } else { 0.0 }).collect();
    while pool.select(&mut enc, &mut needs, &mut net) > 0 {
        pool.backup(&policy, &value);
    }
}

fn best(pool: &Pool) -> (usize, Vec<f32>, f32) {
    let (mut n, mut q) = (vec![0.0; N_ACTIONS], vec![0.0; N_ACTIONS]);
    let v = pool.root_stats(0, &mut n, &mut q);
    ((0..N_ACTIONS).max_by(|&a, &b| n[a].total_cmp(&n[b])).unwrap(), n, v)
}

/// Bot games stopped at positions the test wants.
fn find(players: u8, want: impl Fn(&State) -> bool) -> State {
    for g in 0.. {
        let mut rng = Rng::new(g);
        let mut ch = Chance::new(g);
        let rules = Rules { players, target: 10, max_turns: 300, offers: if players > 2 { 2 } else { 0 } };
        let mut s = State::new(rules, &mut rng);
        while !s.is_terminal() {
            if want(&s) {
                return s;
            }
            let a = bot_move(KIND_GREEDY, &s, &mut rng);
            s.apply(a, &mut ch);
        }
    }
    unreachable!()
}

#[test]
fn takes_a_winning_build() {
    let s = find(2, |s| {
        let p = s.actor as usize;
        s.phase == Phase::Turn && s.rolled && s.points(p) == 9 && s.can_pay(p, &COST_CITY) && s.settle[p] != 0
            && s.city[p].count_ones() < 4
    });
    let mut pool = Pool::new(config());
    pool.set_state(0, &s);
    run(&mut pool);
    let (a, n, v) = best(&pool);
    assert!((A_CITY..A_ROBBER).contains(&(a as u16)), "{a}");
    assert_eq!(n.iter().sum::<f32>(), 199.0);
    assert!(v > 0.8, "{v}");
}

/// Two states the searching player can't tell apart must give the same search, move for move.
#[test]
fn search_does_not_peek() {
    let mut checked = 0;
    for (seed, players) in [(1, 2), (2, 3), (3, 4), (4, 3), (5, 2), (6, 4)] {
        let s = find(players, |s| {
            let me = s.actor as usize;
            let mut rng = Rng::new(seed);
            let t = s.guess_hidden(me, &mut rng);
            let hidden_differs = if players == 2 { t.dev != s.dev } else { t.dev != s.dev && t.hand != s.hand };
            let mut l = vec![];
            s.legal(&mut l);
            hidden_differs && l.len() > 3 && s.turn > 10 * seed as u16
        });
        let t = s.guess_hidden(s.actor as usize, &mut Rng::new(seed));
        let stats = [s, t].map(|x| {
            let mut pool = Pool::new(PoolConfig { players: players as u32, seed, ..config() });
            pool.set_state(0, &x);
            run(&mut pool);
            best(&pool)
        });
        assert_eq!(stats[0], stats[1]);
        checked += 1;
    }
    assert_eq!(checked, 6);
}

/// Bots can be learned from too: one chosen legal move per lesson.
#[test]
fn lessons_from_bots() {
    let mut pool = Pool::new(PoolConfig { n_games: 4, max_games: 4, auto_play: 1, record_samples: 1, bot_random: 0.1, ..config() });
    for g in 0..4 {
        pool.set_game(g, g as u64, [KIND_GREEDY; 4]);
    }
    run(&mut pool);
    let k = pool.num_samples();
    assert!(k > 200);
    let (mut e, mut p, mut z) = (vec![0.0; k * ENC_LEN], vec![0.0; k * N_ACTIONS], vec![0.0; k * PLAYERS]);
    pool.take_samples(&mut e, &mut p, &mut z, k);
    for pi in p.chunks(N_ACTIONS) {
        assert_eq!(pi.iter().filter(|&&x| x == 1.0).count(), 1);
        assert!(pi.iter().filter(|&&x| x == 0.0).count() >= 1);
    }
}

/// Same players and seeds give the same games, however many threads run them, and samples are sane.
#[test]
fn selfplay_samples() {
    for players in [2, 3, 4] {
        let play = |threads| {
            let mut pool = Pool::new(PoolConfig {
                n_games: 8, max_games: 8, players, sims: 12, fast_sims: 4, full_frac: 0.5, auto_play: 1, record_samples: 1,
                dirichlet_eps: 0.25, temp_moves: 20, max_turns: 60, n_threads: threads, ..config()
            });
            run(&mut pool);
            let k = pool.num_samples();
            let (mut e, mut p, mut z) = (vec![0.0; k * ENC_LEN], vec![0.0; k * N_ACTIONS], vec![0.0; k * PLAYERS]);
            pool.take_samples(&mut e, &mut p, &mut z, k);
            let mut r = vec![0; 8 * RESULT_LEN];
            assert_eq!(pool.take_results(&mut r, 100), 8);
            r.sort();
            (k, p, z, r, e.iter().all(|x| x.is_finite()))
        };
        let a = play(1);
        assert!(a.0 > 50 && a.4);
        for pi in a.1.chunks(N_ACTIONS) {
            let sum: f32 = pi.iter().filter(|&&x| x >= 0.0).sum();
            assert!((sum - 1.0).abs() < 1e-4);
            assert!(pi.iter().filter(|&&x| x >= 0.0).count() > 1); // forced moves aren't recorded
        }
        for z in a.2.chunks(PLAYERS) {
            assert!((z.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
        let b = play(4);
        assert_eq!((a.0, a.3), (b.0, b.3));
    }
}
