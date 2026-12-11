//! Run and verify full seeded games with the staged CUDA backend.

#[cfg(feature = "gpu")]
mod gpu;

use rayon::prelude::*;
use std::{error::Error, time::Instant};
use twentyg_engine::{
    Mode,
    sweep::{RaceResult, race_reference},
};

type BenchError = Box<dyn Error + Send + Sync>;
const USAGE: &str = "Usage: twentyg-cuda-benchmark sweep <20g|master> <games> [offset [games-in-flight [cpu|staged|staged-verify]]]";
struct Config {
    mode: Mode,
    seeds: Vec<u16>,
    #[cfg(feature = "gpu")]
    group: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((cmd, args)) if cmd == "sweep" => run(args),
        _ => Err(USAGE.into()),
    }
}

fn run(args: &[String]) -> Result<(), BenchError> {
    let [mode, count, options @ ..] = args else {
        return Err(USAGE.into());
    };
    let mode = match mode.as_str() {
        "master" => Mode::Master,
        "20g" => Mode::TwentyG,
        _ => return Err(USAGE.into()),
    };
    let count: usize = count.parse()?;
    let default = if cfg!(feature = "gpu") {
        "staged"
    } else {
        "cpu"
    };
    let (offset, group, backend): (usize, usize, &str) = match options {
        [] => (0, 4096, default),
        [first] => (first.parse()?, 4096, default),
        [first, group] => (first.parse()?, group.parse()?, default),
        [first, group, backend] => (first.parse()?, group.parse()?, backend),
        _ => return Err(USAGE.into()),
    };
    if count == 0 || group == 0 || offset.checked_add(count).is_none_or(|n| n > 65536) {
        return Err(USAGE.into());
    }
    let seeds = (offset..offset + count)
        .map(|i| (i as u16).wrapping_mul(40503).wrapping_add(12907))
        .collect();
    let config = Config {
        mode,
        seeds,
        #[cfg(feature = "gpu")]
        group: group.min(count),
    };
    let reference = || {
        config
            .seeds
            .par_iter()
            .map(|&s| race_reference(config.mode, s))
            .collect::<Vec<RaceResult>>()
    };
    let start = Instant::now();
    let results = match backend {
        "cpu" => reference(),
        #[cfg(feature = "gpu")]
        "staged" | "staged-verify" => {
            let results = staged_games(&config)?;
            if backend == "staged-verify" {
                check(&reference(), &results)?;
            }
            results
        }
        #[cfg(not(feature = "gpu"))]
        "staged" | "staged-verify" => {
            return Err("rebuild with --features gpu to run the staged backend".into());
        }
        _ => return Err(USAGE.into()),
    };
    eprintln!(
        "{mode:?} {backend}: {count} games in {:.3}s",
        start.elapsed().as_secs_f64()
    );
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

#[cfg(feature = "gpu")]
fn staged_games(config: &Config) -> Result<Vec<RaceResult>, BenchError> {
    use twentyg_engine::sweep::{resident_result, start_staged};
    let initial = vec![start_staged(config.mode); config.seeds.len()];
    let states = gpu::staged(config, &initial)?;
    let fallbacks = std::sync::atomic::AtomicUsize::new(0);
    let results = config
        .seeds
        .par_iter()
        .zip(states)
        .map(|(&seed, state)| {
            resident_result(seed, &state).unwrap_or_else(|| {
                fallbacks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                race_reference(config.mode, seed)
            })
        })
        .collect();
    eprintln!("{} CPU fallback games", fallbacks.into_inner());
    Ok(results)
}
#[cfg(feature = "gpu")]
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
