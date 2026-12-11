use std::collections::{HashMap, HashSet, VecDeque};

use super::compact20g::{self, INPUT_WORDS, OUTPUT_WORDS};
use super::{CheckpointTuning, board_value, forecast, settle_landing};
use crate::{DAS_DELAY, FULL_ROW, GM_CHECKPOINTS, Game, Grade, Input, Mode, ONE_ROW, Piece, State};

mod batch;
mod resident;
pub use batch::{RaceResult, RaceRun, race_reference};
pub use resident::{
    ResidentGame, advance_resident, resident_pending, resident_result, start_resident,
};
pub use resident::{
    ResidentTurn, commit_resident_turn, prepare_resident_turn, score_resident_preview, start_staged,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaceTuning {
    checkpoint: CheckpointTuning,
    tempo: u16,
    stack: u16,
    clear_cost: u16,
    stop_cost: u16,
    finish_clear_cost: u16,
    stack_surface: bool,
    midgame_clear_cost: u16,
    late_clear_cost: u16,
    midgame_stack_pct: u16,
}

impl Default for RaceTuning {
    fn default() -> Self {
        Self::new(CheckpointTuning::default(), 5, 60).with_time_attack(240, 150)
    }
}

impl RaceTuning {
    /// Select the race profile for a live game or sweep.
    pub fn for_mode(mode: Mode) -> Self {
        match mode {
            Mode::TwentyG => Self::default(),
            Mode::Master => Self {
                stack: 230,
                clear_cost: 420,
                stop_cost: 180,
                finish_clear_cost: 180,
                stack_surface: true,
                midgame_clear_cost: 300,
                late_clear_cost: 540,
                midgame_stack_pct: 50,
                ..Self::default()
            },
        }
    }

    pub fn new(checkpoint: CheckpointTuning, tempo: u16, stack: u16) -> Self {
        Self {
            checkpoint,
            tempo,
            stack,
            clear_cost: 0,
            stop_cost: 0,
            finish_clear_cost: 0,
            stack_surface: false,
            midgame_clear_cost: 0,
            late_clear_cost: 0,
            midgame_stack_pct: 100,
        }
    }

    /// Add evaluation costs for a clear animation and an unprepared level stop.
    pub fn with_time_attack(mut self, clear_cost: u16, stop_cost: u16) -> Self {
        self.clear_cost = clear_cost;
        self.stop_cost = stop_cost;
        self
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Entry {
    direction: Input,
    rotation: Input,
}

impl Entry {
    pub(super) fn input(self, state: State) -> Input {
        if matches!(state, State::Spawn) {
            self.direction | self.rotation
        } else {
            self.direction
        }
    }
}

struct Landing {
    state: Game<'static>,
    inputs: Vec<Input>,
    entry: Entry,
}

struct Choice {
    after: Game<'static>,
    inputs: Vec<Input>,
    value: i64,
}

pub(super) fn plan_entry(game: &Game<'_>, tuning: RaceTuning) -> Entry {
    landings(entry_spawns(game), movement_depth(game), false)
        .into_iter()
        .map(|mut landing| {
            (
                evaluate_state(game, &mut landing.state, tuning),
                landing.entry,
            )
        })
        .max_by_key(|&(value, _)| value)
        .map_or_else(Entry::default, |(_, entry)| entry)
}

fn entry_spawns<'a>(game: &'a Game<'_>) -> impl Iterator<Item = (Game<'static>, Entry)> + 'a {
    let entries = [Input::Neutral, Input::Left, Input::Right]
        .into_iter()
        .flat_map(|direction| {
            [Input::Neutral, Input::A, Input::B]
                .into_iter()
                .map(move |rotation| Entry {
                    direction,
                    rotation,
                })
        });
    entries.filter_map(|entry| spawn(game, entry).map(|game| (game, entry)))
}

pub(super) fn plan(game: &Game<'_>, tuning: RaceTuning) -> Vec<Input> {
    let choices = shortlist(
        game,
        landings(
            [(forecast(game), Entry::default())],
            movement_depth(game),
            true,
        ),
        tuning,
    );
    choose_move(choices, tuning)
}

fn choose_move(choices: Vec<Choice>, tuning: RaceTuning) -> Vec<Input> {
    let mut best = None;
    for choice in choices {
        let score = if let Some(score) = finish_score(&choice.after, choice.value, tuning) {
            if score == i64::MAX {
                return choice.inputs;
            }
            score
        } else if cfg!(feature = "entry-preview") {
            cpu_entry_preview(&choice.after, choice.value, tuning)
        } else if let Some(preview) = spawn(&choice.after, Entry::default()) {
            let future = landings(
                [(preview, Entry::default())],
                movement_depth(&choice.after),
                false,
            )
            .into_iter()
            .map(|landing| evaluate(&choice.after, landing, tuning).value)
            .max();
            future.map_or(-500_000, |value| 2 * choice.value + 3 * value)
        } else {
            -500_000 + choice.value
        };
        if best.as_ref().is_none_or(|(previous, _)| score > *previous) {
            best = Some((score, choice.inputs));
        }
    }
    best.map_or_else(Vec::new, |(_, inputs)| inputs)
}

fn cpu_entry_preview(after: &Game<'_>, immediate: i64, tuning: RaceTuning) -> i64 {
    entry_preview(after, immediate, tuning)
        .unwrap_or_else(|| reference_entry_preview(after, immediate, tuning))
}

fn reference_entry_preview(after: &Game<'_>, immediate: i64, tuning: RaceTuning) -> i64 {
    let future = landings(entry_spawns(after), movement_depth(after), false)
        .into_iter()
        .map(|landing| {
            let leaf = evaluate(after, landing, tuning);
            leaf.value + super::value::leaf_bonus(&leaf.after)
        })
        .max();
    future.map_or(-500_000 + immediate, |value| 2 * immediate + 3 * value)
}

fn entry_preview(after: &Game<'_>, immediate: i64, tuning: RaceTuning) -> Option<i64> {
    let (future, _) = resident::best_entry::<true>(after, tuning, true)?;
    Some(if future == i64::MIN {
        -500_000 + immediate
    } else {
        2 * immediate + 3 * future
    })
}

// Wider entry previews improved record-paced 20G finishes in the full seed sweep.
const fn shortlist_size(mode: Mode) -> usize {
    match mode {
        Mode::TwentyG if cfg!(feature = "entry-preview") && !cfg!(feature = "learned-value") => 15,
        _ => 7,
    }
}

/// Number of CUDA lanes assigned to each game's preview searches.
pub const fn preview_lanes(mode: Mode) -> usize {
    shortlist_size(mode).next_power_of_two()
}

fn shortlist(game: &Game<'_>, moves: Vec<Landing>, tuning: RaceTuning) -> Vec<Choice> {
    let mut choices: Vec<_> = moves
        .into_iter()
        .map(|landing| evaluate(game, landing, tuning))
        .collect();
    choices.sort_by_key(|choice| -choice.value);
    choices.truncate(shortlist_size(game.mode));
    choices
}

fn spawn(game: &Game<'_>, entry: Entry) -> Option<Game<'static>> {
    let mut position = forecast(game);
    if position.ending.is_none()
        && let State::EntryDelay(remaining @ 2..) = position.state
    {
        let elapsed = remaining - 1;
        position.clock_frames += u32::from(elapsed);
        position.das = if entry.direction.has(Input::Left | Input::Right) {
            (position.das + elapsed).min(DAS_DELAY)
        } else {
            0
        };
        position.state = State::EntryDelay(1);
    }
    while matches!(
        position.state,
        State::EntryDelay(_) | State::EntryEnd | State::Spawn
    ) {
        position.step(entry.input(position.state)).ok()?;
    }
    matches!(position.state, State::Active { .. }).then_some(position)
}

fn movement_depth(game: &Game<'_>) -> usize {
    if game.mode.gravity(game.level) >= 20 * crate::ONE_ROW {
        10
    } else {
        7
    }
}

/// Export and check one active 20G position for the CUDA parity fixture.
pub fn landing_case(
    game: &Game<'_>,
) -> Result<([u32; INPUT_WORDS], [u32; OUTPUT_WORDS]), &'static str> {
    if game.mode.gravity(game.level) != 20 * crate::ONE_ROW || game.ending.is_some() {
        return Err("expected a ranked 20G position");
    }
    let input = query_input(game).ok_or("expected an active piece")?;
    let mut actual = [0; OUTPUT_WORDS];
    compact20g::search(&input, &mut actual);
    if actual[0] == compact20g::OVERFLOW {
        return Err("compact search exceeded its buffers or received unsupported controls");
    }
    let expected = landings(
        [(forecast(game), Entry::default())],
        movement_depth(game),
        true,
    );
    if actual[0] as usize != expected.len() {
        return Err("landing count differs from frame search");
    }
    for (index, landing) in expected.into_iter().enumerate() {
        let State::Locking { piece, .. } = landing.state.state else {
            unreachable!();
        };
        let word = compact20g::landing_word(
            piece.kind as usize,
            piece.x,
            piece.y,
            piece.rotation,
            landing.state.clock_frames - game.clock_frames,
        );
        if word != actual[index + 1] {
            return Err("landing order, cells, or frame cost differs from frame search");
        }
    }
    Ok((input, actual))
}

fn query_input(game: &Game<'_>) -> Option<[u32; INPUT_WORDS]> {
    let State::Active { piece, remaining } = game.state else {
        return None;
    };
    let mut board = [0; 21];
    board[0] = game.field.hidden;
    board[1..].copy_from_slice(&game.field.rows);
    Some(compact20g::input_words(
        board,
        piece.kind as u8,
        [piece.x, piece.y],
        piece.rotation,
        [game.previous_input.bits(), game.das, remaining],
    ))
}

fn landing_state(spawn: &Game<'_>, word: u32) -> Option<Game<'static>> {
    let State::Active { mut piece, .. } = spawn.state else {
        return None;
    };
    let frames = word >> 16;
    let pose = word & 0xffff;
    piece.x = (pose / 4 % 13) as i8 - 3;
    piece.y = (pose / (4 * 13)) as i8 - 1;
    piece.rotation = (pose % 4) as u8;
    let mut state = forecast(spawn);
    state.state = State::Locking {
        piece,
        remaining: crate::LOCK_FLASH,
    };
    state.clock_frames += frames;
    // The last 20G input soft-drops in one frame.
    state.soft_drop_frames = 1;
    state.fall_fraction = 0;
    Some(state)
}

fn landings(
    sources: impl IntoIterator<Item = (Game<'static>, Entry)>,
    max_depth: usize,
    allow_tucks: bool,
) -> Vec<Landing> {
    let mut queue: VecDeque<_> = sources
        .into_iter()
        .map(|(game, entry)| (game, Vec::new(), entry))
        .collect();
    let mut visited = HashSet::new();
    let mut drops = HashSet::new();
    let mut found = HashMap::new();
    let mut result: Vec<Landing> = Vec::new();
    while let Some((position, path, entry)) = queue.pop_front() {
        let State::Active { piece, .. } = position.state else {
            continue;
        };
        let pose = (piece.x, piece.y, piece.rotation);
        let charged = position.das == DAS_DELAY;
        if !visited.insert((pose, position.previous_input.0, charged)) {
            continue;
        }

        let clockwise = if position.previous_input.has(Input::A) {
            Input::C
        } else {
            Input::A
        };
        for rotation in [Input::Neutral, clockwise, Input::B] {
            if rotation != Input::Neutral && position.previous_input.has(rotation) {
                continue;
            }
            let input = Input::Down | rotation;
            let mut landing = forecast(&position);
            landing.step(input).unwrap();
            if let State::Active { piece, .. } = landing.state
                && !drops.insert((
                    piece.x,
                    piece.y,
                    piece.rotation,
                    landing.fall_fraction,
                    landing.soft_drop_frames,
                ))
            {
                continue;
            }
            while matches!(landing.state, State::Active { .. }) {
                landing.step(Input::Down).unwrap();
            }
            if let State::Locking { piece, .. } = landing.state {
                let key = piece.cells();
                let index = *found.entry(key).or_insert(result.len());
                if index == result.len() || landing.clock_frames < result[index].state.clock_frames
                {
                    let mut inputs = path.clone();
                    inputs.push(input);
                    inputs.resize(
                        inputs.len() + (landing.clock_frames - position.clock_frames - 1) as usize,
                        Input::Down,
                    );
                    let candidate = Landing {
                        state: landing,
                        inputs,
                        entry,
                    };
                    if index == result.len() {
                        result.push(candidate);
                    } else {
                        result[index] = candidate;
                    }
                }
            }
        }

        if path.len() == max_depth {
            continue;
        }
        for direction in [Input::Neutral, Input::Left, Input::Right] {
            if direction != Input::Neutral && position.previous_input.has(direction) && !charged {
                continue;
            }
            for rotation in [Input::Neutral, clockwise, Input::B] {
                if rotation != Input::Neutral
                    && (position.previous_input.has(rotation) || piece.kind == Piece::O)
                {
                    continue;
                }
                let input = direction | rotation;
                let mut next = forecast(&position);
                next.step(input).unwrap();
                if matches!(next.state, State::Active { .. }) {
                    let mut inputs = path.clone();
                    inputs.push(input);
                    queue.push_back((next, inputs, entry));
                }
            }
        }
        if allow_tucks && path.len() < 4 && position.mode.gravity(position.level) < crate::ONE_ROW {
            let mut next = forecast(&position);
            next.step(Input::Down).unwrap();
            if matches!(next.state, State::Active { .. }) {
                let mut inputs = path;
                inputs.push(Input::Down);
                queue.push_back((next, inputs, entry));
            }
        }
    }
    result
}

fn evaluate(origin: &Game<'_>, mut landing: Landing, tuning: RaceTuning) -> Choice {
    let value = evaluate_state(origin, &mut landing.state, tuning);
    Choice {
        after: landing.state,
        inputs: landing.inputs,
        value,
    }
}

fn evaluate_state(origin: &Game<'_>, state: &mut Game<'_>, tuning: RaceTuning) -> i64 {
    let prior = state.level;
    settle_landing(state);
    race_value(origin, state, prior, tuning)
}

fn finish_priority(clock: u32) -> i64 {
    i64::MAX / 8 - i64::from(clock)
}

fn finish_score(after: &Game<'_>, value: i64, tuning: RaceTuning) -> Option<i64> {
    if after.ending.is_some() {
        return Some(if after.grade == Grade::GM {
            i64::MAX
        } else {
            -500_000 + value
        });
    }
    preview_finish(after, tuning).map(finish_priority)
}

fn can_preview_finish(after: &Game<'_>, tuning: RaceTuning) -> bool {
    // One spawn and a four-line clear can reach 999 from level 994.
    tuning.finish_clear_cost != 0 && after.level >= 994 && after.gm_checks == 3
}

fn preview_finish(after: &Game<'_>, tuning: RaceTuning) -> Option<u32> {
    if !can_preview_finish(after, tuning) {
        return None;
    }
    let mut roots = [[0; INPUT_WORDS]; compact20g::MAX_SPAWNS];
    let mut first = None;
    let mut count = 0;
    for (active, _) in entry_spawns(after) {
        roots[count] = query_input(&active)?;
        count += 1;
        // All entry variants share the same board, level and spawn clock.
        first.get_or_insert(active);
    }
    let template = first?;
    let mut moves = [0; OUTPUT_WORDS];
    compact20g::search_entry(&compact20g::batch_query(&roots[..count]), &mut moves);
    if moves[0] == compact20g::OVERFLOW {
        return None;
    }

    let mut finish = None;
    for &word in &moves[1..1 + moves[0] as usize] {
        let mut next = landing_state(&template, word & !0xf000)?;
        settle_landing(&mut next);
        if next.grade == Grade::GM {
            finish =
                Some(finish.map_or(next.clock_frames, |clock: u32| clock.min(next.clock_frames)));
        }
    }
    finish
}

fn race_value(origin: &Game<'_>, after: &Game<'_>, prior: u16, tuning: RaceTuning) -> i64 {
    if tuning.finish_clear_cost != 0 && after.grade == Grade::GM {
        return finish_priority(after.clock_frames);
    }
    let lines = i32::from(after.level - prior);
    let stage = usize::from(prior >= 300) + usize::from(prior >= 500);
    let (level, target, _) = GM_CHECKPOINTS[stage];
    let weights = if stage == 2 {
        &tuning.checkpoint.late
    } else {
        &tuning.checkpoint.early
    };
    let deficit = target.saturating_sub(origin.score);
    let needed = deficit / u32::from(level.saturating_sub(origin.level).max(1));
    let pressure = if tuning.checkpoint.relax_below == 0 {
        100
    } else {
        (100 * needed / u32::from(tuning.checkpoint.relax_below)).min(100) as i32
    };
    let board = after.field.rows;
    let mut value = i64::from(board_value(board, lines, Some((weights, pressure))));
    let elapsed = i64::from(after.clock_frames - origin.clock_frames);
    value += i64::from(tuning.tempo) * (40 * i64::from(lines) - elapsed);
    let gm_score_secured = tuning.finish_clear_cost != 0
        && stage == 2
        && origin.score >= target
        && origin.gm_checks == 3;
    let midgame = (300..500).contains(&prior);
    if lines > 0 && after.level < 999 {
        let clear_cost = if midgame && tuning.midgame_clear_cost != 0 {
            tuning.midgame_clear_cost
        } else if prior >= 500 && tuning.late_clear_cost != 0 {
            tuning.late_clear_cost
        } else {
            tuning.clear_cost
        };
        value -= i64::from(clear_cost);
        if gm_score_secured {
            value -= i64::from(tuning.finish_clear_cost);
        }
    }
    if tuning.stop_cost != 0 {
        let stop = (prior / 100 * 100 + 99).min(998);
        if after.level <= stop && stop - after.level < 5 {
            let distance = i64::from(stop - after.level);
            let readiness = clear_readiness(&after.field);
            value -= i64::from(tuning.stop_cost) * (2 - readiness) * (5 - distance) / 5;
            // A clear that lands exactly on the stop still needs another clear to pass it.
            if prior == stop || (lines > 0 && after.level == stop) {
                value -= i64::from(tuning.stop_cost);
            }
        }
    }
    if !gm_score_secured {
        let urgency = i64::from((needed / 20).clamp(1, weights.urgency_cap));
        value +=
            i64::from(after.score - origin.score) * weights.points * urgency * i64::from(pressure)
                / ((i64::from(after.level) + 40) * 100);
    }
    if prior < level && after.level >= level {
        let passed = if stage < 2 {
            after.gm_checkpoints()[stage]
        } else {
            after.grade == Grade::GM
        };
        value += if passed { 4_000 } else { -4_000 };
    }
    // A moderately high surface shortens soft drops in Master. The existing
    // high-stack and hole penalties still apply as it approaches the spawn area.
    if origin.mode == Mode::Master && origin.level < 500 {
        if tuning.stack_surface {
            // Summing the column heights rewards a surface where several pieces can land.
            let mut covered = 0;
            let mut surface = 0;
            for row in board {
                covered |= row;
                surface += covered.count_ones();
            }
            // Each row of stack saves less time when a drop moves several rows per frame.
            let rows_per_drop = u32::from((origin.mode.gravity(origin.level) / ONE_ROW).max(1));
            let bonus =
                i64::from(tuning.stack) * i64::from(surface.min(90)) / i64::from(9 * rows_per_drop);
            value += if midgame {
                bonus * i64::from(tuning.midgame_stack_pct) / 100
            } else {
                bonus
            };
        } else {
            let height = board
                .iter()
                .position(|&row| row != 0)
                .map_or(0, |row| 20 - row);
            value += i64::from(tuning.stack) * height.min(10) as i64;
        }
    }
    value
}

fn clear_readiness(field: &crate::Field) -> i64 {
    // A nearly full row is useful only if the empty cells are open from above.
    let mut covered = field.hidden;
    let mut readiness = 0;
    for &row in &field.rows {
        let missing = FULL_ROW & !row;
        if missing & covered == 0 {
            match missing.count_ones() {
                1 => return 2,
                2 => readiness = 1,
                _ => {}
            }
        }
        covered |= row;
    }
    readiness
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_depends_only_on_the_visible_deal() {
        for mode in [Mode::Master, Mode::TwentyG] {
            let decide = |hidden| {
                let upcoming = [Piece::L, hidden];
                let game = Game::scripted(mode, Piece::T, &upcoming, 2);
                plan(&game, RaceTuning::for_mode(mode))
            };
            assert_eq!(decide(Piece::I), decide(Piece::Z));
        }
    }

    #[test]
    fn a_blocked_spawn_penalizes_the_current_move() {
        let mut game = Game::seeded(Mode::TwentyG, 0);
        game.state = State::EntryDelay(crate::ENTRY_DELAY);
        game.field.rows.fill(FULL_ROW);
        game.field.hidden = FULL_ROW;
        assert_eq!(
            entry_preview(&game, -100, RaceTuning::default()),
            Some(-500_100)
        );
    }

    #[test]
    fn entry_preview_matches_frame_search_and_only_sees_one_piece() {
        for mode in [Mode::TwentyG, Mode::Master] {
            let tuning = RaceTuning::for_mode(mode);
            let mut scores = Vec::new();
            for hidden in [Piece::S, Piece::I] {
                let upcoming = [Piece::L, hidden];
                let mut game = Game::scripted(mode, Piece::T, &upcoming, 100);
                game.state = State::EntryDelay(crate::ENTRY_DELAY);
                game.field.rows[crate::HEIGHT - 1] = FULL_ROW ^ 0b111;
                let actual = entry_preview(&game, 0, tuning).unwrap();
                assert_eq!(actual, reference_entry_preview(&game, 0, tuning));
                scores.push(actual);
            }
            assert_eq!(scores[0], scores[1]);
        }
    }

    #[test]
    fn preview_finish_predicts_the_clock_of_the_visible_piece() {
        let mut game = Game::seeded(Mode::Master, 0);
        game.state = State::EntryDelay(crate::ENTRY_DELAY);
        game.upcoming = crate::PieceStream::preview_only(Some(Piece::I));
        game.level = 998;
        game.score = GM_CHECKPOINTS[2].1;
        game.gm_checks = 3;
        game.field.rows[crate::HEIGHT - 1] = FULL_ROW ^ (0b1111 << 3);

        let mut played = spawn(&game, Entry::default()).unwrap();
        played.step(Input::Down).unwrap();
        settle_landing(&mut played);
        assert_eq!(played.grade, Grade::GM);
        assert_eq!(
            preview_finish(&game, RaceTuning::for_mode(Mode::Master)),
            Some(played.clock_frames)
        );
    }

    #[test]
    fn level_stop_readiness_ignores_holes_covered_from_above() {
        let mut field = crate::Field::default();
        let bottom = field.rows.len() - 1;
        field.rows[bottom] = FULL_ROW ^ 0b11;
        assert_eq!(clear_readiness(&field), 1);
        field.rows[bottom] |= 0b10;
        assert_eq!(clear_readiness(&field), 2);
        field.hidden = 0b1;
        assert_eq!(clear_readiness(&field), 0);
    }

    #[test]
    fn compact_search_matches_frame_search_after_entry_inputs() {
        for seed in [0, 17, 16152, 39745] {
            for input in [
                Input::Neutral,
                Input::Left | Input::A,
                Input::Right | Input::B,
            ] {
                let mut game = Game::seeded_20g_with_input(seed, input);
                game.das = DAS_DELAY;
                let (_, output) = landing_case(&game).unwrap();
                assert!(output[0] > 0);
            }
        }
    }
}
