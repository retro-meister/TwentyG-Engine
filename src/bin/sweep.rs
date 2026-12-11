use std::env;
use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use twentyg_engine::policy::Bot;
use twentyg_engine::{Game, Grade, Mode, Phase};

const USAGE: &str = "Usage: sweep <20g|master> race <tune|holdout> <games> <300|500|999> [workers [offset]]\n       sweep trace <20g|master> race <seed>";
const SPLIT_SIZE: usize = 1 << (u16::BITS - 1);

struct ResultRow {
    seed: u16,
    level: u16,
    score: u32,
    grade: Grade,
    frames: u32,
    section_scores: [Option<u32>; 2],
    passed: [bool; 2],
}

fn play(mode: Mode, seed: u16, stop_level: u16) -> ResultRow {
    let mut game = Game::seeded(mode, seed);
    let mut bot = Bot::default();
    let mut section_scores = [None; 2];
    loop {
        let state = game.observe();
        for (target, score) in [300, 500].into_iter().zip(&mut section_scores) {
            if state.level >= target && score.is_none() {
                *score = Some(state.score);
            }
        }
        if state.level >= stop_level || state.phase == Phase::Finished {
            return ResultRow {
                seed,
                level: state.level,
                score: state.score,
                grade: state.grade,
                frames: state.clock_frames,
                section_scores,
                passed: game.gm_checkpoints(),
            };
        }
        game.step(bot.input(&game))
            .expect("a running seeded game has an input");
    }
}

fn seed_pool() -> Vec<u16> {
    let mut seeds: Vec<_> = (0..=u16::MAX).collect();
    let mut shuffle = 0x0206_0999_u32;
    for i in (1..seeds.len()).rev() {
        shuffle ^= shuffle << 13;
        shuffle ^= shuffle >> 17;
        shuffle ^= shuffle << 5;
        seeds.swap(i, shuffle as usize % (i + 1));
    }
    seeds
}

fn sweep(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [mode, evaluation, split, count, stop_level, options @ ..] = args else {
        return Err(USAGE.into());
    };
    let mode = match mode.as_str() {
        "20g" => Mode::TwentyG,
        "master" => Mode::Master,
        _ => return Err(USAGE.into()),
    };
    if evaluation != "race" {
        return Err(USAGE.into());
    }
    let start_seed = match split.as_str() {
        "tune" => 0,
        "holdout" => SPLIT_SIZE,
        _ => return Err(USAGE.into()),
    };
    let count: usize = count.parse()?;
    let stop_level: u16 = stop_level.parse()?;
    let (workers, offset): (usize, usize) = match options {
        [] => (thread::available_parallelism()?.get(), 0),
        [workers] => (workers.parse()?, 0),
        [workers, offset] => (workers.parse()?, offset.parse()?),
        _ => return Err(USAGE.into()),
    };
    if !(1..=SPLIT_SIZE).contains(&count)
        || offset > SPLIT_SIZE - count
        || !matches!(stop_level, 300 | 500 | 999)
        || workers == 0
    {
        return Err(USAGE.into());
    }

    let pool = seed_pool();
    let first = start_seed + offset;
    let seeds = &pool[first..first + count];
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let mut results = thread::scope(|scope| {
        let workers: Vec<_> = (0..workers.min(count))
            .map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    while let Some(&seed) = seeds.get(next.fetch_add(1, Ordering::Relaxed)) {
                        results.push(play(mode, seed, stop_level));
                    }
                    results
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    results.sort_unstable_by_key(|result| result.seed);
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    writeln!(
        stdout,
        "seed,level,score,grade,frames,level_300_score,passed_300,level_500_score,passed_500"
    )?;
    for result in &results {
        writeln!(
            stdout,
            "{},{},{},{},{},{},{},{},{}",
            result.seed,
            result.level,
            result.score,
            result.grade.label(),
            result.frames,
            result.section_scores[0].map_or(String::new(), |score| score.to_string()),
            result.passed[0],
            result.section_scores[1].map_or(String::new(), |score| score.to_string()),
            result.passed[1],
        )?;
    }
    stdout.flush()?;
    let passed_300 = results.iter().filter(|result| result.passed[0]).count();
    let passed_500 = results.iter().filter(|result| result.passed[1]).count();
    let mut gm_times: Vec<_> = results
        .iter()
        .filter(|result| result.grade == Grade::GM)
        .map(|result| result.frames)
        .collect();
    gm_times.sort_unstable();
    eprintln!(
        "{mode:?} race {split} at offset {offset} through {stop_level}: {count} games in {:.1}s",
        started.elapsed().as_secs_f64()
    );
    eprintln!(
        "GM checkpoints met: {passed_300}/{count} at 300, {passed_500}/{count} at 500, {} GM",
        gm_times.len()
    );
    if let Some(fastest) = gm_times.first() {
        let mid = gm_times.len() / 2;
        let median =
            (f64::from(gm_times[(gm_times.len() - 1) / 2]) + f64::from(gm_times[mid])) / 2.0;
        eprintln!("GM time in frames: fastest {fastest}, median {median}");
    }
    Ok(())
}

fn trace(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [mode, policy, seed] = args else {
        return Err(USAGE.into());
    };
    let mode = match mode.as_str() {
        "20g" => Mode::TwentyG,
        "master" => Mode::Master,
        _ => return Err(USAGE.into()),
    };
    if policy != "race" {
        return Err(USAGE.into());
    }
    let mut bot = Bot::default();
    let mut game = Game::seeded(mode, seed.parse()?);
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "frame,input,level,score,grade,phase")?;
    let mut state = game.observe();
    while state.level < 999 && state.phase != Phase::Finished {
        let input = bot.input(&game);
        game.step(input)
            .expect("a running seeded game has an input");
        let after = game.observe();
        writeln!(
            output,
            "{},{},{},{},{},{:?}",
            after.clock_frames,
            input.bits(),
            after.level,
            after.score,
            after.grade.label(),
            after.phase
        )?;
        state = after;
    }
    Ok(output.flush()?)
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match args.split_first() {
        Some((command, args)) if command == "trace" => trace(args),
        _ => sweep(&args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
