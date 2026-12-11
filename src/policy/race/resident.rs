//! Allocation-free race planner and game state for device-resident sweeps.

use super::batch::{OFFSET, PRIME, finished};
use super::compact20g::{self, INPUT_WORDS, MAX_SPAWNS, OUTPUT_WORDS, OVERFLOW};
use super::{Entry, RaceResult, RaceTuning, landing_state, query_input, race_value, spawn};
use crate::policy::{Bot, Evaluation, settle_landing};
use crate::{ENTRY_DELAY, Field, Game, Grade, Input, Mode, Piece, PieceStream, Randomizer, State};

const INITIAL: u32 = 0;
const RUNNING: u32 = 1;
const FINISHED: u32 = 2;
const UNSUPPORTED: u32 = 3;
const MASTER_MODE: u32 = 1 << 31;

type Moves = [u64; OUTPUT_WORDS - 1];

/// Packed state at the beginning of entry delay. The device retains these words
/// between launches, and the host only needs them for completed results.
pub type ResidentGame = [u32; 21];

/// Set up a game for the resident runner. Master plays to 20G on the CPU.
pub fn start_resident(mode: Mode, seed: u16) -> ResidentGame {
    let mut memory = [0; 21];
    if mode == Mode::Master {
        let mut game = Game::seeded(mode, seed);
        let mut bot = Bot::new(Evaluation::Race(RaceTuning::default()));
        let mut digest = OFFSET;
        while !finished(&game)
            && !(game.level >= 500 && matches!(game.state, State::EntryDelay(ENTRY_DELAY)))
        {
            let input = bot.input(&game);
            step(&mut game, &mut digest, input);
        }
        save(&game, digest, &mut memory);
    }
    memory
}

/// Run up to `turns` placements, continuing from the previous launch.
pub fn advance_resident(seed: u16, memory: &mut ResidentGame, turns: u32) {
    if memory[0] >= FINISHED || turns == 0 {
        return;
    }
    let (mut game, mut digest) = if memory[0] == INITIAL {
        (Game::seeded_20g(seed), OFFSET)
    } else {
        (restore(memory), digest(memory))
    };
    let tuning = RaceTuning::default();
    for _ in 0..turns {
        if finished(&game) {
            break;
        }
        if enter_turn(&mut game, &mut digest, tuning).is_none() {
            memory[0] = UNSUPPORTED;
            return;
        }
        if finished(&game) {
            break;
        }
        let Some((path, count)) = choose_placement(&game, tuning) else {
            memory[0] = UNSUPPORTED;
            return;
        };
        play_placement(&mut game, &mut digest, &path[..count]);
    }
    save(&game, digest, memory);
}

fn enter_turn(game: &mut Game<'_>, digest: &mut u64, tuning: RaceTuning) -> Option<()> {
    if matches!(game.state, State::EntryDelay(ENTRY_DELAY)) {
        let entry = choose_entry(game, tuning)?;
        while matches!(
            game.state,
            State::EntryDelay(_) | State::EntryEnd | State::Spawn
        ) {
            let input = entry.input(game.state);
            step(game, digest, input);
        }
    }
    Some(())
}

fn play_placement(game: &mut Game<'_>, digest: &mut u64, path: &[u8]) {
    for &input in path {
        step(game, digest, Input(input));
    }
    while matches!(game.state, State::Active { .. }) {
        step(game, digest, Input::Down);
    }
    while matches!(game.state, State::Locking { .. } | State::Clearing { .. }) && !finished(game) {
        step(game, digest, Input::Neutral);
    }
}

fn choose_entry(game: &Game<'_>, tuning: RaceTuning) -> Option<Entry> {
    let mut roots = [[0; INPUT_WORDS]; MAX_SPAWNS];
    let mut sources: [Option<(Game<'static>, Entry)>; MAX_SPAWNS] = core::array::from_fn(|_| None);
    let mut count = 0;
    for direction in [Input::Neutral, Input::Left, Input::Right] {
        for rotation in [Input::Neutral, Input::A, Input::B] {
            let entry = Entry {
                direction,
                rotation,
            };
            if let Some(active) = spawn(game, entry) {
                roots[count] = query_input(&active)?;
                sources[count] = Some((active, entry));
                count += 1;
            }
        }
    }
    if count == 0 {
        return Some(Entry::default());
    }
    let mut answer = [0; OUTPUT_WORDS];
    compact20g::search_entry(&compact20g::batch_query(&roots[..count]), &mut answer);
    if answer[0] == OVERFLOW {
        return None;
    }
    let mut best = (i64::MIN, Entry::default());
    for &word in &answer[1..1 + answer[0] as usize] {
        let source = ((word >> 12) & 15) as usize;
        let (active, entry) = sources[source].as_ref()?;
        let value = rate(game, active, word & !0xf000, 1, tuning)?;
        // The entry planner keeps the last tied move.
        if value >= best.0 {
            best = (value, *entry);
        }
    }
    Some(best.1)
}

fn search(active: &Game<'_>, answer: &mut Moves) -> Option<usize> {
    let query = compact20g::batch_query(&[query_input(active)?]);
    let mut packed = [0; compact20g::BATCH_OUTPUT_WORDS];
    compact20g::search_batch(&query, &mut packed);
    if packed[0] == OVERFLOW {
        return None;
    }
    let len = packed[0] as usize;
    for (index, item) in answer[..len].iter_mut().enumerate() {
        *item = compact20g::packed_landing(&packed, index);
    }
    Some(len)
}

fn rate(
    origin: &Game<'_>,
    active: &Game<'_>,
    word: u32,
    soft: u8,
    tuning: RaceTuning,
) -> Option<i64> {
    let mut after = landing_state(active, word)?;
    after.soft_drop_frames = soft;
    settle_landing(&mut after);
    Some(race_value(origin, &after, active.level, tuning))
}

fn move_state(record: u64) -> (u32, u8) {
    (compact20g::landing_metadata((record >> 32) as u32).1, 1)
}

fn move_inputs(record: u64) -> ([u8; 11], usize) {
    let word = move_state(record).0;
    (
        compact20g::landing_inputs(record, word),
        (word >> 16) as usize,
    )
}

const SHORTLIST_SIZE: usize = 7;

fn shortlist(
    game: &Game<'_>,
    tuning: RaceTuning,
    answer: &mut Moves,
    shortlist: &mut [(usize, i64); SHORTLIST_SIZE],
) -> Option<usize> {
    let len = search(game, answer)?;
    let mut kept = 0;
    for (index, &record) in answer[..len].iter().enumerate() {
        let (word, soft) = move_state(record);
        let value = rate(game, game, word, soft, tuning)?;
        let mut insert_at = kept;
        while insert_at != 0 && value > shortlist[insert_at - 1].1 {
            insert_at -= 1;
        }
        if insert_at < shortlist.len() {
            kept = (kept + 1).min(shortlist.len());
            for slot in (insert_at + 1..kept).rev() {
                shortlist[slot] = shortlist[slot - 1];
            }
            shortlist[insert_at] = (index, value);
        }
    }
    Some(kept)
}

fn preview_value(game: &Game<'_>, record: u64, value: i64, tuning: RaceTuning) -> Option<i64> {
    let (word, soft) = move_state(record);
    let mut after = landing_state(game, word)?;
    after.soft_drop_frames = soft;
    settle_landing(&mut after);
    if after.grade == Grade::GM {
        return Some(i64::MAX);
    }
    let Some(preview) = spawn(&after, Entry::default()) else {
        return Some(-500_000 + value);
    };
    let mut reply = [0; OUTPUT_WORDS];
    compact20g::search(&query_input(&preview)?, &mut reply);
    if reply[0] == OVERFLOW {
        return None;
    }
    let len = reply[0] as usize;
    let mut future = i64::MIN;
    for &word in &reply[1..1 + len] {
        future = future.max(rate(&after, &preview, word, 1, tuning)?);
    }
    Some(if len == 0 {
        -500_000
    } else {
        2 * value + 3 * future
    })
}

fn choose_placement(game: &Game<'_>, tuning: RaceTuning) -> Option<([u8; 11], usize)> {
    let mut answer = [0; OUTPUT_WORDS - 1];
    let mut choices = [(0, i64::MIN); SHORTLIST_SIZE];
    let kept = shortlist(game, tuning, &mut answer, &mut choices)?;
    let mut best = (i64::MIN, [0; 11], 0);
    for (index, value) in choices[..kept].iter().copied() {
        let record = answer[index];
        let (path, frames) = move_inputs(record);
        let value = preview_value(game, record, value, tuning)?;
        if value == i64::MAX {
            return Some((path, frames));
        }
        if value > best.0 {
            best = (value, path, frames);
        }
    }
    Some((best.1, best.2))
}

fn step(game: &mut Game<'_>, digest: &mut u64, input: Input) {
    *digest = (*digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
    // A seeded game always has a preview. The caller stops at the ranked end.
    if game.step(input).is_err() {
        unreachable!("invalid resident game step");
    }
}

fn digest(memory: &ResidentGame) -> u64 {
    u64::from(memory[18]) | (u64::from(memory[19]) << 32)
}

fn save(game: &Game<'_>, digest: u64, memory: &mut ResidentGame) {
    let Some((preview, rng)) = game.upcoming.seeded_parts() else {
        memory[0] = UNSUPPORTED;
        return;
    };
    memory[0] = if finished(game) { FINISHED } else { RUNNING };
    memory[1..12].copy_from_slice(
        &compact20g::input_words(
            core::array::from_fn(|row| {
                if row == 0 {
                    game.field.hidden
                } else {
                    game.field.rows[row - 1]
                }
            }),
            0,
            [0; 2],
            0,
            [0; 3],
        )[..11],
    );
    let (seed, history) = rng.state();
    memory[12] = seed;
    memory[13] = history[0] as u32
        | ((history[1] as u32) << 4)
        | ((history[2] as u32) << 8)
        | ((history[3] as u32) << 12)
        | ((preview as u32) << 16);
    memory[14] = game.score;
    memory[15] = game.clock_frames;
    memory[16] = game.combo;
    memory[17] =
        u32::from(game.level) | (u32::from(game.grade.0) << 16) | (u32::from(game.gm_checks) << 24);
    memory[18] = digest as u32;
    memory[19] = (digest >> 32) as u32;
    memory[20] = u32::from(game.piece_count)
        | (u32::from(game.das) << 16)
        | if game.mode == Mode::Master {
            MASTER_MODE
        } else {
            0
        };
}

fn mode(memory: &ResidentGame) -> Mode {
    if memory[20] & MASTER_MODE != 0 {
        Mode::Master
    } else {
        Mode::TwentyG
    }
}

fn restore(memory: &ResidentGame) -> Game<'static> {
    let deal = memory[13];
    let field = Field {
        rows: core::array::from_fn(|row| {
            (memory[1 + row.div_ceil(2)] >> (16 * ((row + 1) % 2))) as u16
        }),
        hidden: memory[1] as u16,
        #[cfg(feature = "gui")]
        pieces: [[None; crate::WIDTH]; crate::HEIGHT],
        #[cfg(feature = "gui")]
        hidden_pieces: [None; crate::WIDTH],
    };
    Game {
        mode: mode(memory),
        field,
        upcoming: PieceStream::seeded(
            Piece::ALL[(deal >> 16) as usize],
            Randomizer::from_history(
                core::array::from_fn(|index| Piece::ALL[((deal >> (index * 4)) & 15) as usize]),
                memory[12],
            ),
        ),
        state: State::EntryDelay(ENTRY_DELAY),
        piece_count: memory[20] as u16,
        previous_input: Input::Neutral,
        das: (memory[20] >> 16) as u8,
        fall_fraction: 0,
        soft_drop_frames: 0,
        level: memory[17] as u16,
        clock_frames: memory[15],
        score: memory[14],
        combo: memory[16],
        grade: Grade((memory[17] >> 16) as u8),
        gm_checks: (memory[17] >> 24) as u8,
        ending: None,
    }
}

pub fn resident_result(seed: u16, memory: &ResidentGame) -> Option<RaceResult> {
    (memory[0] == FINISHED).then(|| RaceResult {
        seed,
        level: memory[17] as u16,
        score: memory[14],
        grade: Grade((memory[17] >> 16) as u8),
        frames: memory[15],
        checkpoints: [memory[17] & (1 << 24) != 0, memory[17] & (1 << 25) != 0],
        input_digest: digest(memory),
    })
}

pub fn resident_pending(memory: &ResidentGame) -> bool {
    memory[0] < FINISHED
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::race_reference;

    #[test]
    fn resident_runs_match_frame_reference_across_launch_boundaries() {
        for (mode, seed, turns) in [
            (Mode::TwentyG, 16152, 16),
            (Mode::TwentyG, 36598, 1),
            (Mode::Master, 39745, 16),
        ] {
            let mut resident = start_resident(mode, seed);
            for _ in (0..2048).step_by(turns as usize) {
                advance_resident(seed, &mut resident, turns);
                if resident[0] >= FINISHED {
                    break;
                }
            }
            assert_eq!(
                resident_result(seed, &resident),
                Some(race_reference(mode, seed, RaceTuning::default()))
            );
        }
    }
}
