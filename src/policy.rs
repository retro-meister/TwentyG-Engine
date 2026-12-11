//! Frame-input policy for ranked play and staff-roll survival.

mod compact20g;
mod race;

pub use race::{RaceResult, preview_lanes, race_reference};
use race::{RaceTuning, credits};
pub use race::{ResidentGame, resident_pending, resident_result};
pub use race::{
    ResidentTurn, commit_resident_turn, prepare_resident_turn, score_resident_preview, start_staged,
};

use std::collections::VecDeque;

use crate::{Board, ENTRY_DELAY, Game, Input, Phase, PieceStream, State};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckpointWeights {
    points: i64,
    urgency_cap: u32,
    clear_bonus: [i32; 5],
    danger_height: i32,
    danger_cost: i32,
}

const EARLY_CHECKPOINTS: CheckpointWeights = CheckpointWeights {
    points: 75,
    urgency_cap: 6,
    clear_bonus: [0, -45, 0, 115, 525],
    danger_height: 12,
    danger_cost: 230,
};
const FINAL_CHECKPOINT: CheckpointWeights = CheckpointWeights {
    points: 95,
    urgency_cap: 8,
    clear_bonus: [0, -10, 0, 115, 510],
    danger_height: 13,
    danger_cost: 250,
};

/// Issues one frame of input for the current game. Use a fresh bot for each run.
#[derive(Default)]
pub struct Bot {
    piece_number: Option<u16>,
    inputs: VecDeque<Input>,
    race_entry: race::Entry,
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
                    race::plan_entry(game, tuning)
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
                race::plan(game, tuning)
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

fn forecast(game: &Game<'_>) -> Game<'static> {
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

fn settle_landing(game: &mut Game<'_>) -> i32 {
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

fn board_value(board: Board, lines: i32, weights: Option<&CheckpointWeights>) -> i32 {
    let mut height = [0_i32; 10];
    let mut holes = 0;
    let mut depth = 0;
    let mut row_transitions = 0;
    let mut covered = 0;
    for (row, cells) in board.into_iter().enumerate() {
        let level = 20 - row as i32;
        let mut tops = cells & !covered;
        while tops != 0 {
            height[tops.trailing_zeros() as usize] = level;
            tops &= tops - 1;
        }
        let mut gaps = covered & !cells;
        holes += gaps.count_ones() as i32;
        while gaps != 0 {
            depth += height[gaps.trailing_zeros() as usize] - level;
            gaps &= gaps - 1;
        }
        covered |= cells;
        let with_walls = (cells << 1) | 1 | (1 << 11);
        row_transitions += ((with_walls ^ (with_walls >> 1)) & 0x7ff).count_ones() as i32;
    }
    let mut tallest = 0;
    let mut aggregate = 0;
    let mut bump = 0;
    let mut edge_height = 0;
    let mut wells = 0;
    for (column, h) in height.into_iter().enumerate() {
        tallest = tallest.max(h);
        aggregate += h;
        edge_height += h * (2 * column as i32 - 9).abs();
        let left = if column == 0 { 20 } else { height[column - 1] };
        let right = if column == 9 { 20 } else { height[column + 1] };
        wells += (left.min(right) - h).max(0).pow(2);
        if column != 0 {
            bump += (h - left).abs();
        }
    }
    let mut column_transitions = 0;
    for rows in board.windows(2) {
        column_transitions += (rows[0] ^ rows[1]).count_ones() as i32;
    }
    let structure = -300 * holes
        - 18 * depth
        - 25 * tallest
        - 2 * aggregate
        - 10 * row_transitions
        - 10 * column_transitions;
    let base = structure - 20 * bump - 10 * wells - 3 * edge_height;
    let baseline = [0, 35, 80, 135, 200][lines as usize];
    if let Some(weights) = weights {
        // Rate the four buildable rows above the floor of each outside well.
        // Favor the better setup without rewarding depths past four rows.
        let mut well_setup = i32::MIN;
        for (well, adjacent) in [(0, 1), (9, 8)] {
            let slope = (height[well] - height[adjacent]).abs();
            let well_depth = (height[adjacent] - height[well]).max(0);
            let bottom = 20 - height[well] as usize;
            let mut filled = 0;
            for &row in &board[bottom.saturating_sub(4)..bottom] {
                filled += (row.count_ones() as i32).pow(2);
            }
            let setup = 3 * filled + 20 * slope + 10 * well_depth.min(4).pow(2) - 65 * height[well];
            well_setup = well_setup.max(setup);
        }
        let checkpoint = weights.clear_bonus[lines as usize]
            - 60 * holes
            - 28 * (tallest - 10).max(0).pow(2)
            - weights.danger_cost * (tallest - weights.danger_height).max(0).pow(2)
            + well_setup;
        return base + checkpoint;
    }
    base + baseline
}
