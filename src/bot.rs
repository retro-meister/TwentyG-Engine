//! Choose entry inputs, rank reachable placements, and search the visible preview.
mod credits;
mod evaluation;
mod movement;
#[cfg(test)]
mod tests;
use crate::game::{ENTRY_DELAY, Game, Input, Mode, Phase, PieceStream, State};
pub(crate) use evaluation::{RaceTuning, finish_score, race_value};
use evaluation::{evaluate, evaluate_state};
use movement::{Landing, entry_spawns, landings, movement_depth};
pub(crate) use movement::{landing_state, query_input, spawn};
use std::collections::VecDeque;
/// Issues one frame of input for the current game. Use a fresh bot for each run.
#[derive(Default)]
pub struct Bot {
    piece_number: Option<u16>,
    inputs: VecDeque<Input>,
    race_entry: Entry,
}

impl Bot {
    pub fn input(&mut self, game: &Game<'_>) -> Input {
        let tuning = RaceTuning::for_mode(game.mode);
        let observed = game.observe();
        if observed.phase == Phase::Entry {
            if matches!(game.state, State::EntryDelay(ENTRY_DELAY)) {
                self.race_entry = if game.ending.is_some() {
                    credits::entry(game)
                } else {
                    plan_entry(game, tuning)
                };
            }
            return self.race_entry.input(game.state);
        }
        let Some(piece) = observed.active.filter(|_| observed.phase == Phase::Active) else {
            return Input::Neutral;
        };
        if self.piece_number != Some(piece.number) {
            self.inputs = if game.ending.is_some() {
                credits::plan(game)
            } else {
                plan(game, tuning)
            }
            .into();
            self.piece_number = Some(piece.number);
        }
        self.inputs.pop_front().unwrap_or(if game.ending.is_some() {
            Input::Neutral
        } else {
            Input::Down
        })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Entry {
    pub(crate) direction: Input,
    pub(crate) rotation: Input,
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

struct Choice {
    after: Game<'static>,
    inputs: Vec<Input>,
    value: i64,
}

fn plan_entry(game: &Game<'_>, tuning: RaceTuning) -> Entry {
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

fn plan(game: &Game<'_>, tuning: RaceTuning) -> Vec<Input> {
    let choices = shortlist(
        game,
        landings(
            [(forecast_with_visible_next(game), Entry::default())],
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
        } else {
            cpu_entry_preview(&choice.after, choice.value, tuning)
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
        .map(|landing| evaluate(after, landing, tuning).value)
        .max();
    future.map_or(-500_000 + immediate, |value| 2 * immediate + 3 * value)
}

pub(crate) fn entry_preview(after: &Game<'_>, immediate: i64, tuning: RaceTuning) -> Option<i64> {
    let (future, _) = crate::sweep::best_entry::<true>(after, tuning)?;
    Some(if future == i64::MIN {
        -500_000 + immediate
    } else {
        2 * immediate + 3 * future
    })
}

// Wider entry previews improved record-paced 20G finishes in the full seed sweep.
pub(crate) const fn shortlist_size(mode: Mode) -> usize {
    match mode {
        Mode::TwentyG => 15,
        Mode::Master => 7,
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

pub(crate) fn forecast_with_visible_next(game: &Game<'_>) -> Game<'static> {
    Game {
        mode: game.mode,
        field: game.field.clone(),
        upcoming: PieceStream::preview_only(game.upcoming.peek()),
        state: game.state,
        piece_count: game.piece_count,
        previous_input: game.previous_input,
        das: game.das,
        fall_fraction: game.fall_fraction,
        soft_drop_frames: game.soft_drop_frames,
        level: game.level,
        clock_frames: game.clock_frames,
        score: game.score,
        combo: game.combo,
        grade: game.grade,
        gm_checks: game.gm_checks,
        ending: game.ending,
    }
}

pub(crate) fn settle_landing(game: &mut Game<'_>) -> i32 {
    let prior = game.level;
    let ranked = game.ending.is_none();
    if ranked && let State::Locking { piece, remaining } = game.state {
        game.clock_frames += u32::from(remaining - 1);
        game.state = State::Locking {
            piece,
            remaining: 1,
        };
    }
    while matches!(game.state, State::Locking { .. }) {
        assert!(game.step(Input::Neutral).is_ok());
    }
    let lines = if prior == 999 {
        match game.state {
            State::Clearing { rows, .. } => rows.count_ones() as i32,
            _ => 0,
        }
    } else {
        i32::from(game.level - prior)
    };
    if !ranked || game.ending.is_none() {
        if ranked && let State::Clearing { rows, remaining } = game.state {
            game.clock_frames += u32::from(remaining);
            game.state = State::Clearing { rows, remaining: 0 };
        }
        while matches!(game.state, State::Clearing { .. }) {
            assert!(game.step(Input::Neutral).is_ok());
        }
    }
    lines
}
