use std::error::Error;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use twentyg_engine::Mode;
#[cfg(feature = "gpu")]
use twentyg_engine::policy::RaceQuery;
use twentyg_engine::policy::{
    RaceAnswer, RaceResult, RaceRun, RaceTuning, race_reference, search_race_query,
};

type BenchError = Box<dyn Error + Send + Sync>;
const DEFAULT_GROUP: usize = 4096;

pub(super) struct Config {
    pub(super) mode: Mode,
    pub(super) seeds: Vec<u16>,
    pub(super) group: usize,
}

pub(super) struct Run {
    pub results: Vec<RaceResult>,
    elapsed: Duration,
    backend: Duration,
    queries: usize,
    batches: usize,
    fallbacks: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Batched,
    Resident,
    Staged,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verification {
    None,
    Compact,
    FrameAndCompact,
}

fn sweep_mode(name: &str) -> Result<(Backend, Verification), BenchError> {
    use Backend::{Batched, Cpu, Resident, Staged};
    use Verification::{Compact, FrameAndCompact};
    Ok(match name {
        "cpu" => (Cpu, Verification::None),
        "gpu" => (Batched, Verification::None),
        "compare" => (Batched, Compact),
        "verify" => (Batched, FrameAndCompact),
        "resident" => (Resident, Verification::None),
        "resident-verify" => (Resident, Compact),
        "staged" => (Staged, Verification::None),
        "staged-verify" => (Staged, Compact),
        _ => return Err(usage().into()),
    })
}

pub(super) fn run(args: &[String]) -> Result<(), BenchError> {
    let [mode, count, tail @ ..] = args else {
        return Err(usage().into());
    };
    let mode = match mode.as_str() {
        "20g" => Mode::TwentyG,
        "master" => Mode::Master,
        _ => return Err(usage().into()),
    };
    let count = count.parse::<usize>()?;
    let (first, group, name): (usize, usize, &str) = match tail {
        [] => (0, DEFAULT_GROUP, "verify"),
        [first] => (first.parse()?, DEFAULT_GROUP, "verify"),
        [first, group] => (first.parse()?, group.parse()?, "verify"),
        [first, group, name] => (first.parse()?, group.parse()?, name),
        _ => return Err(usage().into()),
    };
    let (backend, verification) = sweep_mode(name)?;
    if count == 0 || group == 0 || first.checked_add(count).is_none_or(|end| end > 65536) {
        return Err(usage().into());
    }
    if !cfg!(feature = "gpu")
        && (matches!(backend, Backend::Resident | Backend::Staged)
            || (backend == Backend::Batched && verification == Verification::None))
    {
        return Err("rebuild with --features gpu to run the CUDA backend".into());
    }
    let seeds = (first..first + count)
        .map(|index| (index as u16).wrapping_mul(40503).wrapping_add(12907))
        .collect();
    let config = Config {
        mode,
        seeds,
        group: group.min(count),
    };
    let tuning = RaceTuning::for_mode(config.mode);
    eprintln!(
        "{:?}: {} seeds, up to {} games in flight, {} CPU workers",
        mode,
        count,
        config.group,
        rayon::current_num_threads()
    );

    let reference = if verification == Verification::FrameAndCompact {
        let start = Instant::now();
        let results: Vec<_> = config
            .seeds
            .par_iter()
            .map(|&seed| race_reference(mode, seed, tuning))
            .collect();
        eprintln!(
            "Frame CPU: {:.2} games/s ({:.3}s)",
            count as f64 / start.elapsed().as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        Some(results)
    } else {
        None
    };

    let cpu = if backend == Backend::Cpu || verification != Verification::None {
        let run = cpu_games(&config, tuning)?;
        report("Compact CPU", &run);
        if let Some(expected) = &reference {
            check(expected, &run.results)?;
        }
        Some(run)
    } else {
        None
    };

    #[cfg(feature = "gpu")]
    let gpu = match backend {
        Backend::Cpu => None,
        Backend::Batched => Some(("Batched GPU", super::gpu::games(&config)?)),
        Backend::Resident => Some(("Resident GPU", resident_games(&config, tuning, false)?)),
        Backend::Staged => Some(("Staged GPU", resident_games(&config, tuning, true)?)),
    };
    #[cfg(feature = "gpu")]
    let results = if let Some((label, run)) = gpu {
        report(label, &run);
        if let Some(cpu) = &cpu {
            check(&cpu.results, &run.results)?;
        }
        run.results
    } else {
        cpu.unwrap().results
    };
    #[cfg(not(feature = "gpu"))]
    let results = cpu.unwrap().results;

    println!("seed,level,score,grade,frames,passed_300,passed_500,input_digest");
    for result in results {
        println!(
            "{},{},{},{},{},{},{},{:016x}",
            result.seed,
            result.level,
            result.score,
            result.grade.label(),
            result.frames,
            result.checkpoints[0],
            result.checkpoints[1],
            result.input_digest
        );
    }
    Ok(())
}

fn usage() -> &'static str {
    "Usage: twentyg-cuda-benchmark sweep <20g|master> <games> [offset [games-in-flight [verify|compare|cpu|gpu|resident|resident-verify|staged|staged-verify]]]"
}

#[cfg(feature = "gpu")]
fn resident_games(config: &Config, tuning: RaceTuning, staged: bool) -> Result<Run, BenchError> {
    use twentyg_engine::policy::{resident_result, start_resident, start_staged};

    let start = Instant::now();
    let initial: Vec<_> = if staged {
        vec![start_staged(config.mode); config.seeds.len()]
    } else {
        config
            .seeds
            .par_iter()
            .map(|&seed| start_resident(config.mode, seed))
            .collect()
    };
    let states = if staged {
        super::gpu::staged(config, &initial)?
    } else {
        super::gpu::resident(config, &initial)?
    };
    let results: Vec<_> = config
        .seeds
        .par_iter()
        .zip(&states)
        .map(|(&seed, state)| match resident_result(seed, state) {
            Some(result) => (result, false),
            None => (race_reference(config.mode, seed, tuning), true),
        })
        .collect();
    let fallbacks = results.iter().filter(|(_, fallback)| *fallback).count() as u32;
    Ok(Run {
        results: results.into_iter().map(|(result, _)| result).collect(),
        elapsed: start.elapsed(),
        backend: Duration::ZERO,
        queries: 0,
        batches: 0,
        fallbacks,
    })
}

fn cpu_games(config: &Config, tuning: RaceTuning) -> Result<Run, BenchError> {
    let start = Instant::now();
    let games: Vec<_> = config
        .seeds
        .par_iter()
        .map(|&seed| {
            let mut game = RaceRun::new(config.mode, seed, tuning);
            let mut answers = Vec::<RaceAnswer>::new();
            let mut searches = 0;
            game.advance(&[])?;
            while game.result().is_none() {
                let queries = game.queries();
                if queries.is_empty() {
                    return Err("game stalled without a landing query");
                }
                answers.resize(queries.len(), [0; std::mem::size_of::<RaceAnswer>() / 4]);
                for (query, answer) in queries.iter().zip(&mut answers) {
                    search_race_query(query, answer);
                }
                searches += queries.len();
                game.advance(&answers)?;
            }
            Ok((game.result().unwrap(), searches, game.fallbacks()))
        })
        .collect::<Result<_, _>>()?;
    let mut run = Run {
        results: Vec::with_capacity(games.len()),
        elapsed: start.elapsed(),
        backend: Duration::ZERO,
        queries: 0,
        batches: 0,
        fallbacks: 0,
    };
    for (result, searches, fallbacks) in games {
        run.results.push(result);
        run.queries += searches;
        run.fallbacks += fallbacks;
    }
    Ok(run)
}

#[cfg(feature = "gpu")]
pub(super) fn batched(
    config: &Config,
    mut backend: impl FnMut(&[RaceQuery], &mut [RaceAnswer]) -> Result<(), BenchError>,
) -> Result<Run, BenchError> {
    let start = Instant::now();
    let mut run = Run {
        results: Vec::with_capacity(config.seeds.len()),
        elapsed: Duration::ZERO,
        backend: Duration::ZERO,
        queries: 0,
        batches: 0,
        fallbacks: 0,
    };
    let mut queries = Vec::new();
    let mut replies = Vec::new();
    let mut offsets = Vec::new();
    for seeds in config.seeds.chunks(config.group) {
        let mut games: Vec<_> = seeds
            .par_iter()
            .map(|&seed| {
                let mut game = RaceRun::new(config.mode, seed, RaceTuning::for_mode(config.mode));
                game.advance(&[])?;
                Ok::<_, &'static str>(game)
            })
            .collect::<Result<_, _>>()?;
        loop {
            queries.clear();
            offsets.clear();
            for game in &games {
                let start = queries.len();
                queries.extend_from_slice(game.queries());
                offsets.push(start..queries.len());
            }
            if queries.is_empty() {
                break;
            }
            replies.resize(queries.len(), [0; std::mem::size_of::<RaceAnswer>() / 4]);
            let start = Instant::now();
            backend(&queries, &mut replies)?;
            run.backend += start.elapsed();
            run.queries += queries.len();
            run.batches += 1;
            games
                .par_iter_mut()
                .zip(&offsets)
                .try_for_each(|(game, range)| {
                    if range.is_empty() {
                        return Ok(());
                    }
                    game.advance(&replies[range.clone()])
                })?;
        }
        for game in games {
            run.fallbacks += game.fallbacks();
            run.results.push(
                game.result()
                    .ok_or("game stalled without a landing query")?,
            );
        }
    }
    run.elapsed = start.elapsed();
    Ok(run)
}

fn check(expected: &[RaceResult], actual: &[RaceResult]) -> Result<(), BenchError> {
    if expected.len() != actual.len() {
        return Err("different number of completed games".into());
    }
    for (expected, actual) in expected.iter().zip(actual) {
        if expected != actual {
            return Err(
                format!("full-game parity failed: expected {expected:?}, got {actual:?}").into(),
            );
        }
    }
    eprintln!(
        "Full-game parity passed for {} input digests and results",
        actual.len()
    );
    Ok(())
}

fn report(label: &str, run: &Run) {
    let rate = run.results.len() as f64 / run.elapsed.as_secs_f64();
    let seconds = run.elapsed.as_secs_f64();
    if run.queries == 0 {
        eprintln!(
            "{label}: {rate:.2} games/s ({seconds:.3}s); {} fallback games",
            run.fallbacks
        );
    } else {
        eprintln!(
            "{label}: {rate:.2} games/s ({seconds:.3}s); {} searches; {} fallback(s)",
            run.queries, run.fallbacks
        );
    }
    if run.batches != 0 {
        eprintln!(
            "  Search backend {:.3}s in {} batches; engine, scoring and orchestration {:.3}s",
            run.backend.as_secs_f64(),
            run.batches,
            (run.elapsed - run.backend).as_secs_f64()
        );
    }
}
