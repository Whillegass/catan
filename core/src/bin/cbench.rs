//! Plays whole games between bots: `cbench [players] [games]`.
use ccore::bot::*;
use ccore::game::*;
use ccore::rng::Rng;
use std::time::Instant;

fn main() {
    let arg = |i: usize, d: u64| std::env::args().nth(i).map_or(d, |s| s.parse().expect("a number"));
    let (np, games) = (arg(1, 2) as u8, arg(2, 2000));
    for kinds in [[KIND_RANDOM; 4], [KIND_GREEDY; 4], [KIND_GREEDY, KIND_RANDOM, KIND_RANDOM, KIND_RANDOM]] {
        let rules = Rules { players: np, target: 10, max_turns: 400, offers: if np > 2 { 2 } else { 0 } };
        let (mut wins, mut turns, mut moves, mut choices) = ([0u32; 5], 0u64, 0u64, 0u64);
        let start = Instant::now();
        let mut legal = Vec::new();
        for g in 0..games {
            let mut rng = Rng::new(g);
            let mut ch = Chance::new(g);
            let mut s = State::new(rules, &mut rng);
            while !s.is_terminal() {
                s.legal(&mut legal);
                choices += (legal.len() > 1) as u64;
                let a = bot_move(kinds[s.actor as usize], &s, &mut rng);
                s.apply(a, &mut ch);
                moves += 1;
            }
            wins[s.winner as usize] += 1;
            turns += s.turn as u64;
        }
        let g = games as f64;
        println!(
            "{:?}: wins by seat {:?}, undecided {}, {:.0} turns, {:.0} moves ({:.0} with a choice) per game, {:.0} moves/s",
            &kinds[..np as usize], &wins[..np as usize], wins[4], turns as f64 / g, moves as f64 / g, choices as f64 / g,
            moves as f64 / start.elapsed().as_secs_f64()
        );
    }
}
