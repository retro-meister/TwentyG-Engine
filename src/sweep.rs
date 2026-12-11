//! Run and verify seeded games with the frame bot or batched placement search.
mod master_movement;
mod staged;
mod state;
use crate::bot::{
    Entry, RaceTuning, finish_score, landing_state, query_input, race_value, settle_landing, spawn,
};
use crate::game::{ENTRY_DELAY, Input};
use crate::movement_20g::{self, INPUT_WORDS, MAX_SPAWNS, OUTPUT_WORDS, OVERFLOW};
pub use staged::{
    ResidentTurn, commit_resident_turn, prepare_resident_turn, score_resident_preview, start_staged,
};
pub use state::{ResidentGame, resident_pending, resident_result};

use crate::bot::Bot;
use crate::game::{Game, Grade, Mode, State};

pub(super) const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub(super) const PRIME: u64 = 0x100_0000_01b3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaceResult {
    pub seed: u16,
    pub level: u16,
    pub score: u32,
    pub grade: Grade,
    pub frames: u32,
    pub checkpoints: [bool; 2],
    pub input_digest: u64,
}

fn result(game: &Game<'_>, seed: u16, input_digest: u64) -> RaceResult {
    RaceResult {
        seed,
        level: game.level,
        score: game.score,
        grade: game.grade,
        frames: game.clock_frames,
        checkpoints: game.gm_checkpoints(),
        input_digest,
    }
}

pub(super) fn finished(game: &Game<'_>) -> bool {
    game.level >= 999 || matches!(game.state, State::Finished)
}

pub fn race_reference(mode: Mode, seed: u16) -> RaceResult {
    let mut game = Game::seeded(mode, seed);
    let mut bot = Bot::default();
    let mut digest = OFFSET;
    while !finished(&game) {
        let input = bot.input(&game);
        digest = (digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
        game.step(input).unwrap();
    }
    result(&game, seed, digest)
}

type Moves = [u64; master_movement::MAX_LANDINGS];
fn enter_turn<const LOW: bool>(
    game: &mut Game<'_>,
    digest: &mut u64,
    tuning: RaceTuning,
) -> Option<()> {
    if matches!(game.state, State::EntryDelay(ENTRY_DELAY)) {
        let (_, entry) = best_entry::<LOW>(game, tuning)?;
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

pub(super) fn best_entry<const LOW: bool>(
    game: &Game<'_>,
    tuning: RaceTuning,
) -> Option<(i64, Entry)> {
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
        return Some((i64::MIN, Entry::default()));
    }
    let (first, _) = sources[0].as_ref()?;
    if LOW && first.mode.gravity(first.level) < 20 * crate::game::ONE_ROW {
        let mut low_roots = [master_movement::Root::from_game(first)?; MAX_SPAWNS];
        for (slot, source) in low_roots.iter_mut().zip(&sources[..count]) {
            *slot = master_movement::Root::from_game(&source.as_ref()?.0)?;
        }
        let mut moves = [0; master_movement::MAX_LANDINGS];
        let len = master_movement::search(first, &low_roots[..count], false, &mut moves)?;
        let mut best = (i64::MIN, Entry::default());
        for &record in &moves[..len] {
            let (word, soft, source) = master_movement::metadata(record);
            let (active, entry) = sources[source].as_ref()?;
            let value = entry_score(game, active, word, soft, tuning)?;
            if value >= best.0 {
                best = (value, *entry);
            }
        }
        return Some(best);
    }
    let mut answer = [0; OUTPUT_WORDS];
    movement_20g::search_entry(&movement_20g::batch_query(&roots[..count]), &mut answer);
    if answer[0] == OVERFLOW {
        return None;
    }
    let mut best = (i64::MIN, Entry::default());
    for &word in &answer[1..1 + answer[0] as usize] {
        let source = ((word >> 12) & 15) as usize;
        let (active, entry) = sources[source].as_ref()?;
        let value = entry_score(game, active, word & !0xf000, 1, tuning)?;
        // The entry planner keeps the last tied move.
        if value >= best.0 {
            best = (value, *entry);
        }
    }
    Some(best)
}

fn search<const LOW: bool>(active: &Game<'_>, answer: &mut Moves) -> Option<usize> {
    if LOW && active.mode.gravity(active.level) < 20 * crate::game::ONE_ROW {
        return master_movement::search(
            active,
            &[master_movement::Root::from_game(active)?],
            true,
            answer,
        );
    }
    let query = movement_20g::batch_query(&[query_input(active)?]);
    let mut packed = [0; movement_20g::BATCH_OUTPUT_WORDS];
    movement_20g::search_batch(&query, &mut packed);
    if packed[0] == OVERFLOW {
        return None;
    }
    let len = packed[0] as usize;
    for (index, item) in answer[..len].iter_mut().enumerate() {
        *item = movement_20g::packed_landing(&packed, index);
    }
    Some(len)
}

fn entry_score(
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
    if master_movement::is_master(record) {
        let (word, soft, _) = master_movement::metadata(record);
        (word, soft)
    } else {
        (movement_20g::landing_metadata((record >> 32) as u32).1, 1)
    }
}

fn move_inputs(record: u64) -> ([u8; 11], usize) {
    if master_movement::is_master(record) {
        master_movement::inputs(record)
    } else {
        let word = move_state(record).0;
        (
            movement_20g::landing_inputs(record, word),
            (word >> 16) as usize,
        )
    }
}

const MAX_SHORTLIST_SIZE: usize = crate::bot::shortlist_size(Mode::TwentyG);

fn shortlist<const LOW: bool>(
    game: &Game<'_>,
    tuning: RaceTuning,
    answer: &mut Moves,
    shortlist: &mut [(usize, i64); MAX_SHORTLIST_SIZE],
) -> Option<usize> {
    let len = search::<LOW>(game, answer)?;
    let limit = crate::bot::shortlist_size(game.mode);
    let mut kept = 0;
    for (index, &record) in answer[..len].iter().enumerate() {
        let (word, soft) = move_state(record);
        let value = entry_score(game, game, word, soft, tuning)?;
        let mut insert_at = kept;
        while insert_at != 0 && value > shortlist[insert_at - 1].1 {
            insert_at -= 1;
        }
        if insert_at < limit {
            kept = (kept + 1).min(limit);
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
    if let Some(score) = finish_score(&after, value, tuning) {
        return Some(score);
    }
    crate::bot::entry_preview(&after, value, tuning)
}

fn step(game: &mut Game<'_>, digest: &mut u64, input: Input) {
    *digest = (*digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
    // A seeded game always has a preview. The caller stops at the ranked end.
    if game.step(input).is_err() {
        unreachable!("invalid resident game step");
    }
}
