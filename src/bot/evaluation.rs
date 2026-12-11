//! Score candidate stacks, checkpoint progress, and the time of a GM finish.
use super::movement::Landing;
use super::{Choice, entry_spawns, landing_state, query_input, settle_landing};
use crate::game::{Board, FULL_ROW, GM_CHECKPOINTS, Game, Grade, Mode, ONE_ROW};
use crate::movement_20g::{self, INPUT_WORDS, OUTPUT_WORDS};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CheckpointWeights {
    points: i64,
    urgency_cap: u32,
    clear_bonus: [i32; 5],
    height_limit: i32,
    danger_height: i32,
    danger_cost: i32,
}

const EARLY_CHECKPOINTS: CheckpointWeights = CheckpointWeights {
    points: 75,
    urgency_cap: 6,
    clear_bonus: [0, -45, 0, 115, 525],
    height_limit: 10,
    danger_height: 12,
    danger_cost: 230,
};
// A high, playable surface shortens drops during the slow opening of Master.
const MASTER_OPENING: CheckpointWeights = CheckpointWeights {
    height_limit: 15,
    danger_height: 17,
    ..EARLY_CHECKPOINTS
};
const FINAL_CHECKPOINT: CheckpointWeights = CheckpointWeights {
    points: 95,
    urgency_cap: 8,
    clear_bonus: [0, -10, 0, 115, 510],
    height_limit: 10,
    danger_height: 13,
    danger_cost: 250,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RaceTuning {
    tempo: u16,
    stack: u16,
    clear_cost: u16,
    stop_cost: u16,
    finish_clear_cost: u16,
    midgame_clear_cost: u16,
    late_clear_cost: u16,
    midgame_stack_pct: u16,
}

impl Default for RaceTuning {
    fn default() -> Self {
        Self {
            tempo: 5,
            stack: 60,
            clear_cost: 240,
            stop_cost: 150,
            finish_clear_cost: 0,
            midgame_clear_cost: 0,
            late_clear_cost: 0,
            midgame_stack_pct: 100,
        }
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
                midgame_clear_cost: 300,
                late_clear_cost: 540,
                midgame_stack_pct: 50,
                ..Self::default()
            },
        }
    }
}

pub(super) fn evaluate(origin: &Game<'_>, mut landing: Landing, tuning: RaceTuning) -> Choice {
    let value = evaluate_state(origin, &mut landing.state, tuning);
    Choice {
        after: landing.state,
        inputs: landing.inputs,
        value,
    }
}

pub(super) fn evaluate_state(origin: &Game<'_>, state: &mut Game<'_>, tuning: RaceTuning) -> i64 {
    let prior = state.level;
    settle_landing(state);
    race_value(origin, state, prior, tuning)
}

fn finish_priority(clock: u32) -> i64 {
    i64::MAX / 8 - i64::from(clock)
}

pub(crate) fn finish_score(after: &Game<'_>, value: i64, tuning: RaceTuning) -> Option<i64> {
    if after.ending.is_some() {
        return Some(if after.grade == Grade::GM {
            i64::MAX
        } else {
            -500_000 + value
        });
    }
    preview_finish(after, tuning).map(finish_priority)
}

pub(super) fn preview_finish(after: &Game<'_>, tuning: RaceTuning) -> Option<u32> {
    // One spawn and a four-line clear can reach 999 from level 994.
    if tuning.finish_clear_cost == 0 || after.level < 994 || after.gm_checks != 3 {
        return None;
    }
    let mut roots = [[0; INPUT_WORDS]; movement_20g::MAX_SPAWNS];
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
    movement_20g::search_entry(&movement_20g::batch_query(&roots[..count]), &mut moves);
    if moves[0] == movement_20g::OVERFLOW {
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

pub(crate) fn race_value(
    origin: &Game<'_>,
    after: &Game<'_>,
    prior: u16,
    tuning: RaceTuning,
) -> i64 {
    if tuning.finish_clear_cost != 0 && after.grade == Grade::GM {
        return finish_priority(after.clock_frames);
    }
    let lines = i32::from(after.level - prior);
    let stage = usize::from(prior >= 300) + usize::from(prior >= 500);
    let (level, target, _) = GM_CHECKPOINTS[stage];
    // Give the bot time to lower the stack before gravity reaches 1G at 251.
    let opening = origin.mode == Mode::Master && prior < 240;
    let weights = if opening {
        &MASTER_OPENING
    } else if stage == 2 {
        &FINAL_CHECKPOINT
    } else {
        &EARLY_CHECKPOINTS
    };
    let deficit = target.saturating_sub(origin.score);
    let needed = deficit / u32::from(level.saturating_sub(origin.level).max(1));
    let board = after.field.rows;
    let mut value = i64::from(board_value(board, lines, Some(weights)));
    if opening {
        // Keep the spawn columns open even when the sides are stacked high.
        for (row, cells) in board[..6].iter().enumerate() {
            let occupied = (cells & 0b0001111000).count_ones();
            value -= 45 * (6 - row as i64) * i64::from(occupied);
        }
    }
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
        value += i64::from(after.score - origin.score) * weights.points * urgency
            / (i64::from(after.level) + 40);
    }
    if prior < level && after.level >= level {
        let passed = if stage < 2 {
            after.gm_checkpoints()[stage]
        } else {
            after.grade == Grade::GM
        };
        value += if passed { 4_000 } else { -4_000 };
    }
    if origin.mode == Mode::Master && origin.level < 500 {
        // Summing the column heights rewards a surface where several pieces can land.
        let mut covered = 0;
        let mut surface = 0;
        for row in board {
            covered |= row;
            surface += covered.count_ones();
        }
        // Each row of stack saves less time when a drop moves several rows per frame.
        let rows_per_drop = u32::from((origin.mode.gravity(origin.level) / ONE_ROW).max(1));
        // Cap the rewarded average column height at 14 rows, then 9.
        let (weight, cap) = if opening {
            (420, 140)
        } else {
            (tuning.stack, 90)
        };
        let bonus = i64::from(weight) * i64::from(surface.min(cap)) / i64::from(9 * rows_per_drop);
        value += if midgame {
            bonus * i64::from(tuning.midgame_stack_pct) / 100
        } else {
            bonus
        };
    }
    value
}

pub(super) fn clear_readiness(field: &crate::game::Field) -> i64 {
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

pub(super) fn board_value(board: Board, lines: i32, weights: Option<&CheckpointWeights>) -> i32 {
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
            - 28 * (tallest - weights.height_limit).max(0).pow(2)
            - weights.danger_cost * (tallest - weights.danger_height).max(0).pow(2)
            + well_setup;
        return base + checkpoint;
    }
    base + baseline
}
