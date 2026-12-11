//! Recheck fixtures from `sweep landings` and time batches of active 20G positions.

#[path = "../../../src/policy/compact20g.rs"]
pub mod compact20g;
#[path = "../../../src/shape_masks.rs"]
mod shape_masks;
mod sweep;

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use compact20g::{INPUT_WORDS, OUTPUT_WORDS, search};

type Query = [u32; INPUT_WORDS];
type Answer = [u32; OUTPUT_WORDS];

#[cfg(feature = "gpu")]
mod gpu {
    use super::{Answer, Query, check, compact20g::search_batch, search, sweep};
    use cuda_core::{CudaContext, DeviceBuffer, DeviceCopy, LaunchConfig1D, PinnedHostBuffer};
    use cuda_device::thread::ThreadIndex;
    use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
    use std::error::Error;
    use std::time::Instant;
    use twentyg_engine::policy::{RaceAnswer, RaceQuery, ResidentGame, advance_resident};
    use twentyg_engine::policy::{
        ResidentTurn, commit_resident_turn, prepare_resident_turn, preview_lanes,
        score_resident_preview,
    };

    const THREADS: u32 = 128;
    const RACE_THREADS: u32 = 32;
    const PLAY_THREADS: u32 = 8;

    #[cuda_module]
    mod kernels {
        use super::*;

        #[launch_contract(domain = 1, block = (128, 1, 1))]
        #[kernel]
        pub fn landings(queries: &[Query], mut answers: DisjointSlice<Answer>) {
            let index = thread::index_1d();
            if let (Some(query), Some(answer)) = (queries.get(index.get()), answers.get_mut(index))
            {
                search(query, answer);
            }
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn race(queries: &[RaceQuery], mut answers: DisjointSlice<RaceAnswer>) {
            let index = thread::index_1d();
            if let (Some(query), Some(answer)) = (queries.get(index.get()), answers.get_mut(index))
            {
                search_batch(query, answer);
            }
        }

        #[launch_contract(domain = 1, block = (8, 1, 1))]
        #[kernel]
        pub fn play(seeds: &[u16], mut states: DisjointSlice<ResidentGame>, turns: u32) {
            let index = thread::index_1d().get();
            if let (Some(&seed), Some(state)) =
                (seeds.get(index), states.get_mut(thread::index_1d()))
            {
                advance_resident(seed, state, turns);
            }
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn prepare_turn(
            seeds: &[u16],
            states: DisjointSlice<ResidentGame>,
            turns: DisjointSlice<ResidentTurn>,
        ) {
            prepare_for::<false>(seeds, states, turns, thread::index_1d(), thread::index_1d());
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn prepare_master(
            seeds: &[u16],
            states: DisjointSlice<ResidentGame>,
            turns: DisjointSlice<ResidentTurn>,
        ) {
            prepare_for::<true>(seeds, states, turns, thread::index_1d(), thread::index_1d());
        }

        fn prepare_for<const LOW: bool>(
            seeds: &[u16],
            mut states: DisjointSlice<ResidentGame>,
            mut turns: DisjointSlice<ResidentTurn>,
            index: ThreadIndex<'_>,
            turn_index: ThreadIndex<'_>,
        ) {
            if let (Some(&seed), Some(state), Some(turn)) = (
                seeds.get(index.get()),
                states.get_mut(index),
                turns.get_mut(turn_index),
            ) {
                prepare_resident_turn::<LOW>(seed, state, turn);
            }
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn previews(
            states: &[ResidentGame],
            turns: &[ResidentTurn],
            scores: DisjointSlice<i64>,
        ) {
            previews_for::<false>(states, turns, scores, thread::index_1d());
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn previews_master(
            states: &[ResidentGame],
            turns: &[ResidentTurn],
            scores: DisjointSlice<i64>,
        ) {
            previews_for::<true>(states, turns, scores, thread::index_1d());
        }

        fn previews_for<const LOW: bool>(
            states: &[ResidentGame],
            turns: &[ResidentTurn],
            mut scores: DisjointSlice<i64>,
            index: ThreadIndex<'_>,
        ) {
            let slot = index.get();
            let lanes = preview_lanes(if LOW {
                twentyg_engine::Mode::Master
            } else {
                twentyg_engine::Mode::TwentyG
            });
            let game = slot / lanes;
            if let (Some(state), Some(turn), Some(score)) =
                (states.get(game), turns.get(game), scores.get_mut(index))
            {
                *score = score_resident_preview::<LOW>(state, turn, slot % lanes);
            }
        }

        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn commit(
            mut states: DisjointSlice<ResidentGame>,
            turns: &[ResidentTurn],
            scores: &[i64],
            lanes: u32,
        ) {
            let lanes = lanes as usize;
            let index = thread::index_1d();
            let slot = index.get();
            let first = slot * lanes;
            if let (Some(state), Some(turn), Some(ranks)) = (
                states.get_mut(index),
                turns.get(slot),
                scores.get(first..first + lanes),
            ) {
                commit_resident_turn(state, turn, ranks);
            }
        }
    }

    pub(super) fn staged(
        config: &sweep::Config,
        initial: &[ResidentGame],
    ) -> Result<Vec<ResidentGame>, Box<dyn Error + Send + Sync>> {
        use twentyg_engine::policy::resident_pending;

        const CHECK_INTERVAL: usize = 32;
        const MAX_TURNS: usize = 2048;
        let context = CudaContext::new(0)?;
        let stream = context.new_stream()?;
        let module = unsafe { kernels::load(&context)? };
        let mut results = Vec::with_capacity(config.seeds.len());
        let stamps = [
            context.new_event()?,
            context.new_event()?,
            context.new_event()?,
            context.new_event()?,
        ];
        let mut totals = [0.0; 3];
        let mut samples = 0;
        let mut turns_played = 0;
        let master = config.mode == twentyg_engine::Mode::Master;
        let lanes = preview_lanes(config.mode);
        for (group, initial) in config
            .seeds
            .chunks(config.group)
            .zip(initial.chunks(config.group))
        {
            let seeds = DeviceBuffer::from_host(&stream, group)?;
            let mut states = DeviceBuffer::from_host(&stream, initial)?;
            let mut turns = DeviceBuffer::<ResidentTurn>::zeroed(&stream, group.len())?;
            let mut scores = DeviceBuffer::<i64>::zeroed(&stream, group.len() * lanes)?;
            let game_blocks = u32::try_from(group.len())?.div_ceil(RACE_THREADS);
            let preview_blocks = u32::try_from(scores.len())?.div_ceil(RACE_THREADS);
            let game_launch = LaunchConfig1D::new(game_blocks, RACE_THREADS, 0);
            let preview_launch = LaunchConfig1D::new(preview_blocks, RACE_THREADS, 0);
            let prepared = if master {
                None
            } else {
                Some((
                    module.prepare_prepare_turn(game_launch)?,
                    module.prepare_previews(preview_launch)?,
                ))
            };
            let prepared_master = if master {
                Some((
                    module.prepare_prepare_master(game_launch)?,
                    module.prepare_previews_master(preview_launch)?,
                ))
            } else {
                None
            };
            let commit =
                module.prepare_commit(LaunchConfig1D::new(game_blocks, RACE_THREADS, 0))?;
            let mut current = Vec::new();
            for _ in (0..MAX_TURNS).step_by(CHECK_INTERVAL) {
                for turn in 0..CHECK_INTERVAL {
                    if turn == 0 {
                        stamps[0].record(&stream)?;
                    }
                    if let Some((prepare, _)) = &prepared_master {
                        module.prepare_master(&stream, prepare, &seeds, &mut states, &mut turns)?;
                    } else if let Some((prepare, _)) = &prepared {
                        module.prepare_turn(&stream, prepare, &seeds, &mut states, &mut turns)?;
                    }
                    if turn == 0 {
                        stamps[1].record(&stream)?;
                    }
                    if let Some((_, previews)) = &prepared_master {
                        module.previews_master(&stream, previews, &states, &turns, &mut scores)?;
                    } else if let Some((_, previews)) = &prepared {
                        module.previews(&stream, previews, &states, &turns, &mut scores)?;
                    }
                    if turn == 0 {
                        stamps[2].record(&stream)?;
                    }
                    module.commit(&stream, &commit, &mut states, &turns, &scores, lanes as u32)?;
                    if turn == 0 {
                        stamps[3].record(&stream)?;
                    }
                }
                current = states.to_host_vec(&stream)?;
                for (total, pair) in totals.iter_mut().zip(stamps.windows(2)) {
                    *total += f64::from(pair[0].elapsed_time(&pair[1])?);
                }
                samples += 1;
                turns_played += CHECK_INTERVAL;
                if !current.iter().any(resident_pending) {
                    break;
                }
            }
            results.extend(current);
        }
        let [prepare, previews, commit] = totals.map(|total| total / f64::from(samples));
        eprintln!(
            "Device means over {samples} sampled turns: prepare {prepare:.3}ms, previews {previews:.3}ms, commit {commit:.3}ms; {turns_played} turns launched",
        );
        Ok(results)
    }

    pub(super) fn resident(
        config: &sweep::Config,
        initial: &[ResidentGame],
    ) -> Result<Vec<ResidentGame>, Box<dyn Error + Send + Sync>> {
        use twentyg_engine::policy::resident_pending;

        // Keep launches short on a display GPU while leaving game state resident.
        const TURNS_PER_LAUNCH: u32 = 4;
        const MAX_TURNS: usize = 2048;
        let context = CudaContext::new(0)?;
        let stream = context.new_stream()?;
        let module = unsafe { kernels::load(&context)? };
        let mut results = Vec::with_capacity(config.seeds.len());
        for (group, initial) in config
            .seeds
            .chunks(config.group)
            .zip(initial.chunks(config.group))
        {
            let seeds = DeviceBuffer::from_host(&stream, group)?;
            let mut states = DeviceBuffer::from_host(&stream, initial)?;
            let blocks = u32::try_from(group.len())?.div_ceil(PLAY_THREADS);
            let launch = module.prepare_play(LaunchConfig1D::new(blocks, PLAY_THREADS, 0))?;
            let mut current = Vec::new();
            for _ in (0..MAX_TURNS).step_by(TURNS_PER_LAUNCH as usize) {
                module.play(&stream, &launch, &seeds, &mut states, TURNS_PER_LAUNCH)?;
                current = states.to_host_vec(&stream)?;
                if !current.iter().any(resident_pending) {
                    break;
                }
            }
            results.extend(current);
        }
        Ok(results)
    }

    pub(super) fn games(
        config: &sweep::Config,
    ) -> Result<sweep::Run, Box<dyn Error + Send + Sync>> {
        let context = CudaContext::new(0)?;
        let stream = context.new_stream()?;
        // Cargo oxide builds the host module and its device artifact together.
        let module = unsafe { kernels::load(&context)? };
        let mut input = DeviceBuffer::<RaceQuery>::zeroed(&stream, 0)?;
        let mut output = DeviceBuffer::<RaceAnswer>::zeroed(&stream, 0)?;
        let mut staging = None;
        let mut submit = std::time::Duration::ZERO;
        let mut wait = std::time::Duration::ZERO;
        let mut batch = 0_usize;
        let mut sampled = 0_u32;
        let mut device_ms = 0.0;
        let begin = context.new_event()?;
        let end = context.new_event()?;
        let run = sweep::batched(config, |queries, answers| {
            let size = queries.len();
            let sample = batch.is_multiple_of(64);
            batch += 1;
            let started = Instant::now();
            if input.len() < size {
                let capacity = size.next_power_of_two();
                input = DeviceBuffer::zeroed(&stream, capacity)?;
                output = DeviceBuffer::zeroed(&stream, capacity)?;
                staging = Some((
                    PinnedHostBuffer::<RaceQuery>::zeroed(&context, capacity)?,
                    PinnedHostBuffer::<RaceAnswer>::zeroed(&context, capacity)?,
                ));
            }
            let mut device_queries = prefix(&input, size)?;
            let mut device_answers = prefix(&output, size)?;
            let blocks = u32::try_from(size)?.div_ceil(RACE_THREADS);
            let launch = module.prepare_race(LaunchConfig1D::new(blocks, RACE_THREADS, 0))?;

            let (host_queries, host_answers) = staging.as_mut().unwrap();
            host_queries[..size].copy_from_slice(queries);
            let queued = (|| -> Result<(), Box<dyn Error + Send + Sync>> {
                // Both staging buffers stay alive and untouched until the stream sync.
                unsafe {
                    device_queries
                        .copy_from_host_async_unchecked(&stream, &host_queries[..size])?;
                }
                if sample {
                    begin.record(&stream)?;
                }
                module.race(&stream, &launch, &device_queries, &mut device_answers)?;
                if sample {
                    end.record(&stream)?;
                }
                unsafe { device_answers.copy_to_pinned_host_async(&stream, host_answers)? };
                Ok(())
            })();
            submit += started.elapsed();
            let started = Instant::now();
            if let Err(error) = stream.synchronize() {
                // If completion is unknown, CUDA may still be using this memory.
                std::mem::forget(staging.take());
                return Err(error.into());
            }
            wait += started.elapsed();
            queued?;
            if sample {
                sampled += 1;
                device_ms += f64::from(begin.elapsed_time(&end)?);
            }
            answers.copy_from_slice(&staging.as_ref().unwrap().1[..size]);
            Ok(())
        })?;
        eprintln!(
            "CUDA wall time: buffer setup and submission {:.3}s; wait {:.3}s; mean device search {:.3}ms ({} sampled batches)",
            submit.as_secs_f64(),
            wait.as_secs_f64(),
            device_ms / f64::from(sampled.max(1)),
            sampled
        );
        Ok(run)
    }

    fn prefix<T: DeviceCopy>(
        buffer: &DeviceBuffer<T>,
        len: usize,
    ) -> Result<DeviceBuffer<T>, cuda_core::DriverError> {
        let view = buffer.slice(0..len)?;
        // The allocation is initialized, and all prefix views use its tracked
        // storage owner. Each batch completes before either buffer is reused.
        unsafe { DeviceBuffer::from_storage_copy(view.storage().clone(), len) }
    }

    pub(super) fn run(
        queries: &[Query],
        expected: &[Answer],
        repeats: usize,
    ) -> Result<(), Box<dyn Error>> {
        let context = CudaContext::new(0)?;
        // One bounded frontier and two bitsets per thread, plus call frames.
        context.set_stack_size(16 * 1024)?;
        let stream = context.default_stream();
        // The module and its embedded kernels are built together by cargo oxide.
        let module = unsafe { kernels::load(&context)? };
        let blocks = u32::try_from(queries.len())?.div_ceil(THREADS);
        let launch = module.prepare_landings(LaunchConfig1D::new(blocks, THREADS, 0))?;

        let start = Instant::now();
        let input = DeviceBuffer::from_host(&stream, queries)?;
        let mut output = DeviceBuffer::<Answer>::zeroed(&stream, queries.len())?;
        module.landings(&stream, &launch, &input, &mut output)?;
        let actual = output.to_host_vec(&stream)?;
        let batch_seconds = start.elapsed().as_secs_f64();
        check(expected, &actual)?;

        let start = Instant::now();
        for _ in 0..repeats {
            module.landings(&stream, &launch, &input, &mut output)?;
        }
        stream.synchronize()?;
        let resident_seconds = start.elapsed().as_secs_f64();
        check(expected, &output.to_host_vec(&stream)?)?;
        println!("GPU check passed for all {} positions", queries.len());
        println!(
            "GPU upload, search and download: {:.0} positions/s",
            queries.len() as f64 / batch_seconds
        );
        println!(
            "GPU resident batches: {:.0} positions/s",
            (queries.len() * repeats) as f64 / resident_seconds
        );
        Ok(())
    }
}

fn check(expected: &[Answer], actual: &[Answer]) -> Result<(), Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err("different fixture and result lengths".into());
    }
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let count = expected[0] as usize;
        if count >= OUTPUT_WORDS || expected[..=count] != actual[..=count] {
            return Err(format!(
                "position {index}: expected {} landings, got {} or different cells/frame costs",
                expected[0], actual[0]
            )
            .into());
        }
    }
    Ok(())
}

fn fixture(path: &str) -> Result<(Vec<Query>, Vec<Answer>), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let record_size = (INPUT_WORDS + OUTPUT_WORDS) * size_of::<u32>();
    if bytes.is_empty() || !bytes.len().is_multiple_of(record_size) {
        return Err("fixture must contain complete records from sweep landings".into());
    }
    Ok(bytes
        .chunks_exact(record_size)
        .map(|record| {
            let mut words = record
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
            let query = std::array::from_fn(|_| words.next().unwrap());
            let answer = std::array::from_fn(|_| words.next().unwrap());
            (query, answer)
        })
        .unzip())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Some((command, args)) = args.split_first()
        && command == "sweep"
    {
        return sweep::run(args).map_err(|error| -> Box<dyn Error> { error });
    }
    let (path, repeats) = match args.as_slice() {
        [path] => (path, 20),
        [path, repeats] => (path, repeats.parse::<usize>()?),
        _ => return Err("Usage: twentyg-cuda-benchmark <fixtures.bin> [repeats]".into()),
    };
    if repeats == 0 {
        return Err("repeats must be positive".into());
    }
    let (queries, expected) = fixture(path)?;
    let mut output = vec![[0; OUTPUT_WORDS]; queries.len()];
    let start = Instant::now();
    for _ in 0..repeats {
        for (query, result) in queries.iter().zip(&mut output) {
            search(black_box(query), black_box(result));
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    check(&expected, &output)?;
    println!("CPU check passed for all {} positions", queries.len());
    println!(
        "CPU one thread: {:.0} positions/s",
        (queries.len() * repeats) as f64 / elapsed
    );

    let workers = std::thread::available_parallelism()?
        .get()
        .min(queries.len());
    let stride = queries.len().div_ceil(workers);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for (queries, output) in queries.chunks(stride).zip(output.chunks_mut(stride)) {
            scope.spawn(move || {
                for _ in 0..repeats {
                    for (query, result) in queries.iter().zip(output.iter_mut()) {
                        search(black_box(query), black_box(result));
                    }
                }
            });
        }
    });
    let elapsed = start.elapsed().as_secs_f64();
    check(&expected, &output)?;
    println!(
        "CPU {} workers: {:.0} positions/s",
        queries.len().div_ceil(stride),
        (queries.len() * repeats) as f64 / elapsed
    );

    #[cfg(feature = "gpu")]
    gpu::run(&queries, &expected, repeats)?;
    Ok(())
}
