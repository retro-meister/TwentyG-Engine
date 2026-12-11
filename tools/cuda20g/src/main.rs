//! Run and verify full seeded games with the staged CUDA backend.
mod sweep;

#[cfg(feature = "gpu")]
mod gpu {
    use super::sweep;
    use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
    use cuda_device::thread::ThreadIndex;
    use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
    use std::error::Error;
    use twentyg_engine::policy::ResidentGame;
    use twentyg_engine::policy::{
        ResidentTurn, commit_resident_turn, prepare_resident_turn, preview_lanes,
        score_resident_preview,
    };

    const RACE_THREADS: u32 = 32;

    #[cuda_module]
    mod kernels {
        use super::*;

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
                *score = score_resident_preview(state, turn, slot % lanes);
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
}
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((cmd, args)) if cmd == "sweep" => sweep::run(args),
        _ => Err(sweep::USAGE.into()),
    }
}
