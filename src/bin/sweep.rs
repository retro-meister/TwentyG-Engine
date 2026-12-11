use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use twentyg_engine::policy::{
    Bot, CheckpointTuning, Evaluation, FEATURE_NAMES, MoveRanker, RaceTuning, TrainingPair,
    audit_move_coverage, audit_shortlist, landing_case,
};
use twentyg_engine::{Game, Grade, Mode, Phase};

const USAGE: &str = "Usage: sweep <20g|master> <policy> <tune|holdout> <games> <300|500|999> [workers [offset]]\n\
    Policies: baseline, checkpoint, checkpoint:WEIGHTS, race, race:WEIGHTS,tempo,stack[,clear_cost,stop_cost], rollout, learned:WEIGHT_FILE, collect, audit\n\
    WEIGHTS: early_score,early_tetris,early_danger,late_score,late_tetris,late_danger,relax_below\n\
    Usage: sweep samples <20g|master> <seed>\n\
    Usage: sweep trace <20g|master> <policy> <seed>\n\
    Usage: sweep landings <games> > fixtures.bin";
const SPLIT_SIZE: usize = 1 << (u16::BITS - 1);

#[derive(Clone, Copy)]
enum Output {
    Games,
    Comparisons,
    Coverage,
}

#[derive(Default)]
struct Coverage {
    positions: usize,
    deeper_improved: usize,
    entry_improved: usize,
    standard: usize,
    deeper: usize,
    entry: usize,
    shortlist_positions: usize,
    shortlist_changed: usize,
}

struct ResultRow {
    seed: u16,
    level: u16,
    score: u32,
    grade: Grade,
    frames: u32,
    section_scores: [Option<u32>; 2],
    passed: [bool; 2],
    coverage: Coverage,
    comparisons: Vec<TrainingPair>,
}

fn play(
    mode: Mode,
    evaluation: Evaluation,
    seed: u16,
    stop_level: u16,
    output: Output,
) -> ResultRow {
    let mut game = Game::seeded(mode, seed);
    let mut bot = Bot::new(evaluation);
    let mut section_scores = [None; 2];
    let mut coverage = Coverage::default();
    let mut last_shortlist = None;
    let mut comparisons = Vec::new();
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
                coverage,
                comparisons,
            };
        }
        if matches!(output, Output::Coverage)
            && let Some(audit) = audit_move_coverage(&game)
        {
            coverage.positions += 1;
            coverage.deeper_improved += usize::from(audit.deeper > audit.standard);
            coverage.entry_improved += usize::from(audit.entry > audit.deeper);
            coverage.standard += audit.standard;
            coverage.deeper += audit.deeper;
            coverage.entry += audit.entry;
        }
        if matches!(output, Output::Coverage)
            && state.phase == Phase::Active
            && let Some(piece) = state.active
            && piece.number % 17 == 2
            && last_shortlist != Some(piece.number)
        {
            last_shortlist = Some(piece.number);
            coverage.shortlist_positions += 1;
            coverage.shortlist_changed += usize::from(audit_shortlist(&game));
        }
        let input = match output {
            Output::Comparisons => bot.training_input(&game, &mut comparisons),
            _ => bot.input(&game),
        };
        game.step(input)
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

fn parse_evaluation(name: &str, mode: Mode) -> Result<Evaluation, Box<dyn std::error::Error>> {
    match name {
        "baseline" => Ok(Evaluation::Baseline),
        "checkpoint" => Ok(Evaluation::Checkpoint(CheckpointTuning::default())),
        "race" => Ok(Evaluation::Race(RaceTuning::for_mode(mode))),
        "rollout" => Ok(Evaluation::Rollout),
        _ if let Some(path) = name.strip_prefix("learned:") => {
            let values = fs::read_to_string(path)?;
            let weights = values
                .split_whitespace()
                .map(str::parse::<f32>)
                .collect::<Result<Vec<_>, _>>()?;
            let weights = weights
                .try_into()
                .map_err(|_| "wrong number of model weights")?;
            Ok(Evaluation::Learned(
                MoveRanker::new(weights).ok_or("model weights must be finite")?,
            ))
        }
        _ => {
            let (kind, values) = name.split_once(':').ok_or(USAGE)?;
            let values = values
                .split(',')
                .map(str::parse::<u16>)
                .collect::<Result<Vec<_>, _>>()?;
            match (kind, values.as_slice()) {
                ("checkpoint", &[a, b, c, d, e, f, relax]) => Ok(Evaluation::Checkpoint(
                    CheckpointTuning::new([a, b, c], [d, e, f], relax),
                )),
                ("race", [a, b, c, d, e, f, relax, tempo, stack, strategy @ ..]) => {
                    let (clear_cost, stop_cost) = match strategy {
                        [] => (0, 0),
                        &[clear_cost, stop_cost] => (clear_cost, stop_cost),
                        _ => return Err(USAGE.into()),
                    };
                    let checkpoint = CheckpointTuning::new([*a, *b, *c], [*d, *e, *f], *relax);
                    Ok(Evaluation::Race(
                        RaceTuning::new(checkpoint, *tempo, *stack)
                            .with_time_attack(clear_cost, stop_cost),
                    ))
                }
                _ => Err(USAGE.into()),
            }
        }
    }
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
    let (evaluation, output) = match evaluation.as_str() {
        "collect" => (
            Evaluation::Checkpoint(CheckpointTuning::default()),
            Output::Comparisons,
        ),
        "audit" => (
            Evaluation::Checkpoint(CheckpointTuning::default()),
            Output::Coverage,
        ),
        name => (parse_evaluation(name, mode)?, Output::Games),
    };
    if mode != Mode::TwentyG
        && (!matches!(output, Output::Games)
            || matches!(evaluation, Evaluation::Rollout | Evaluation::Learned(_)))
    {
        return Err("audit, collect, rollout and learned policies require 20g".into());
    }
    if matches!(output, Output::Comparisons) && split != "tune" {
        return Err("collect uses tuning seeds".into());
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
                        results.push(play(mode, evaluation, seed, stop_level, output));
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
    match output {
        Output::Coverage => {
            writeln!(
                stdout,
                "seed,positions,deeper_improved,entry_improved,standard,deeper,entry,shortlist_positions,shortlist_changed"
            )?;
            for result in &results {
                let c = &result.coverage;
                writeln!(
                    stdout,
                    "{},{},{},{},{},{},{},{},{}",
                    result.seed,
                    c.positions,
                    c.deeper_improved,
                    c.entry_improved,
                    c.standard,
                    c.deeper,
                    c.entry,
                    c.shortlist_positions,
                    c.shortlist_changed
                )?;
            }
            return Ok(stdout.flush()?);
        }
        Output::Comparisons => {
            writeln!(stdout, "seed,prefer_first,{}", FEATURE_NAMES.join(","))?;
            for result in &results {
                for pair in &result.comparisons {
                    write!(stdout, "{},{}", result.seed, u8::from(pair.prefer_first))?;
                    for value in pair.difference {
                        write!(stdout, ",{value}")?;
                    }
                    writeln!(stdout)?;
                }
            }
            return Ok(stdout.flush()?);
        }
        Output::Games => {}
    }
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
        "{mode:?} {evaluation:?} {split} at offset {offset} through {stop_level}: {count} games in {:.1}s",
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

fn samples(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [mode, seed] = args else {
        return Err(USAGE.into());
    };
    let mode = match mode.as_str() {
        "20g" => Mode::TwentyG,
        "master" => Mode::Master,
        _ => return Err(USAGE.into()),
    };
    let seed: u16 = seed.parse()?;
    println!(
        "seed,gm,remaining,{}",
        twentyg_engine::policy::VALUE_FEATURES.join(",")
    );
    for row in twentyg_engine::policy::value_samples(mode, seed) {
        print!("{seed},{},{}", u8::from(row.gm), row.remaining_frames);
        for value in row.features {
            print!(",{value}");
        }
        println!();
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
    let evaluation = parse_evaluation(policy, mode)?;
    let mut bot = Bot::new(evaluation);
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

fn export_landings(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [count] = args else {
        return Err(USAGE.into());
    };
    let count = count.parse::<usize>()?;
    if !(1..=SPLIT_SIZE).contains(&count) {
        return Err(USAGE.into());
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut cases = 0;
    for seed in seed_pool().into_iter().skip(SPLIT_SIZE).take(count) {
        let mut game = Game::seeded_20g(seed);
        let mut bot = Bot::new(Evaluation::Race(RaceTuning::default()));
        let mut last_piece = None;
        loop {
            let state = game.observe();
            if state.level == 999 || state.phase == Phase::Finished {
                break;
            }
            if state.phase == Phase::Active
                && let Some(piece) = state.active
                && last_piece != Some(piece.number)
            {
                last_piece = Some(piece.number);
                if piece.number % 5 == 1 {
                    let (query, landings) = landing_case(&game)
                        .map_err(|error| format!("seed {seed}, piece {}: {error}", piece.number))?;
                    for word in query.into_iter().chain(landings) {
                        output.write_all(&word.to_le_bytes())?;
                    }
                    cases += 1;
                }
            }
            game.step(bot.input(&game))
                .expect("a running seeded game has an input");
        }
    }
    output.flush()?;
    eprintln!("Verified and exported {cases} 20G positions from {count} games");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match args.split_first() {
        Some((command, args)) if command == "samples" => samples(args),
        Some((command, args)) if command == "trace" => trace(args),
        Some((command, args)) if command == "landings" => export_landings(args),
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
