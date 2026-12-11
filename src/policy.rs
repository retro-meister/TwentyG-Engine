//! Heuristic and experimental policies for choosing legal placements.

mod compact20g;
mod race;
mod rollout;
mod value;
pub use value::{VALUE_FEATURES, value_samples};

pub use compact20g::{Answer as RaceAnswer, Query as RaceQuery, search_batch as search_race_query};
pub use race::{
    PREVIEW_LANES, ResidentTurn, commit_resident_turn, prepare_resident_turn,
    score_resident_preview, start_staged,
};
pub use race::{RaceResult, RaceRun, RaceTuning, landing_case, preview_lanes, race_reference};
pub use race::{ResidentGame, advance_resident, resident_pending, resident_result, start_resident};
pub use rollout::{FEATURE_NAMES, MoveRanker, TrainingPair};

use std::collections::{HashSet, VecDeque};

use crate::{
    Board, ENTRY_DELAY, GM_CHECKPOINTS, Game, Input, Mode, Observation, Phase, Piece, PieceStream,
    State,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Evaluation {
    /// Rate stack shape and line clears using the original weights.
    #[default]
    Baseline,
    /// Favor scoring pace and four-line setups. Tuned experimentally in 20G.
    Checkpoint(CheckpointTuning),
    /// Compare a shortlist of moves by playing out sampled continuations in 20G.
    Rollout,
    /// Rank the same shortlist using weights fitted to rollout comparisons.
    Learned(MoveRanker),
    /// Plan rotation and DAS during entry and evaluate placements for GM pace.
    Race(RaceTuning),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointTuning {
    early: CheckpointWeights,
    late: CheckpointWeights,
    relax_below: u16,
}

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

impl Default for CheckpointTuning {
    fn default() -> Self {
        Self {
            early: EARLY_CHECKPOINTS,
            late: FINAL_CHECKPOINT,
            relax_below: 0,
        }
    }
}

impl CheckpointTuning {
    /// For each stage, set the score multiplier, four-line bonus and tall-stack
    /// penalty. Below `relax_below` points needed per level, blend toward the
    /// safer baseline evaluation. Zero leaves scoring pressure fully enabled.
    pub fn new(early: [u16; 3], late: [u16; 3], relax_below: u16) -> Self {
        let mut tuning = Self {
            relax_below,
            ..Self::default()
        };
        for (weights, [points, tetris_bonus, danger_cost]) in
            [(&mut tuning.early, early), (&mut tuning.late, late)]
        {
            weights.points = i64::from(points);
            weights.clear_bonus[4] = i32::from(tetris_bonus);
            weights.danger_cost = i32::from(danger_cost);
        }
        tuning
    }
}

/// Issues inputs for one run, planning each piece as it enters play.
pub struct Bot {
    piece_number: Option<u16>,
    inputs: VecDeque<Input>,
    evaluation: Evaluation,
    history: [Piece; 4],
    race_entry: race::Entry,
}

impl Default for Bot {
    fn default() -> Self {
        Self::new(Evaluation::Baseline)
    }
}

impl Bot {
    pub fn new(evaluation: Evaluation) -> Self {
        Self {
            piece_number: None,
            inputs: VecDeque::new(),
            evaluation,
            history: [Piece::Z; 4],
            race_entry: race::Entry::default(),
        }
    }

    /// Return the input for the current frame. Call once before each step.
    pub fn input(&mut self, game: &Game<'_>) -> Input {
        self.input_with_examples(game, None)
    }

    /// Mix the checkpoint policy with occasional rollout decisions for training.
    pub fn training_input(&mut self, game: &Game<'_>, examples: &mut Vec<TrainingPair>) -> Input {
        self.input_with_examples(game, Some(examples))
    }

    fn input_with_examples(
        &mut self,
        game: &Game<'_>,
        examples: Option<&mut Vec<TrainingPair>>,
    ) -> Input {
        if let Evaluation::Race(tuning) = self.evaluation
            && game.ending.is_none()
            && game.observe().phase == Phase::Entry
        {
            if matches!(game.state, State::EntryDelay(ENTRY_DELAY)) {
                self.race_entry = race::plan_entry(game, tuning);
            }
            return self.race_entry.input(game.state);
        }
        let observed = game.observe();
        let Some(piece) = observed.active.filter(|_| observed.phase == Phase::Active) else {
            return Input::Neutral;
        };
        if self.piece_number != Some(piece.number) {
            self.history.rotate_right(1);
            self.history[0] = piece.kind;
            let checkpoint = Evaluation::Checkpoint(CheckpointTuning::default());
            let inputs = match (self.evaluation, examples) {
                (_, Some(examples))
                    if game.mode == Mode::TwentyG
                        && observed.level < 500
                        && piece.number % 7 == 1 =>
                {
                    rollout::plan(game, self.history, None, Some(examples))
                }
                (Evaluation::Rollout, None)
                    if game.mode == Mode::TwentyG && observed.level < 500 =>
                {
                    rollout::plan(game, self.history, None, None)
                }
                (Evaluation::Learned(ranker), None)
                    if game.mode == Mode::TwentyG && observed.level < 500 =>
                {
                    rollout::plan(game, self.history, Some(ranker), None)
                }
                (Evaluation::Race(tuning), None) if game.ending.is_none() => {
                    race::plan(game, tuning)
                }
                (Evaluation::Rollout | Evaluation::Learned(_), _) | (_, Some(_)) => {
                    plan(game, checkpoint)
                }
                (evaluation, None) => plan(game, evaluation),
            };
            self.inputs = inputs.into();
            self.piece_number = Some(piece.number);
        }
        self.inputs.pop_front().unwrap_or(Input::Down)
    }
}

fn plan(game: &Game<'_>, evaluation: Evaluation) -> Vec<Input> {
    plan_with_breadth(game, evaluation, 9)
}

fn plan_with_breadth(game: &Game<'_>, evaluation: Evaluation, breadth: usize) -> Vec<Input> {
    let mut choices: Vec<_> = placements(game)
        .into_iter()
        .map(|(inputs, landing)| {
            let (after, value) = evaluate_landing(landing, evaluation);
            (inputs, after, value)
        })
        .collect();
    choices.sort_by_key(|choice| -choice.2);

    let mut best = None;
    for (inputs, mut after, value) in choices.into_iter().take(breadth) {
        if game.ending.is_none() && after.ending.is_some() {
            return inputs;
        }
        while after.observe().phase == Phase::Entry {
            if after.step(Input::Neutral).is_err() {
                break;
            }
        }
        let observed = after.observe();
        let score = match observed.phase {
            Phase::Credits | Phase::Finished => i64::MIN,
            Phase::Active => {
                let future = placements(&after)
                    .into_iter()
                    .map(|(_, landing)| evaluate_landing(landing, evaluation).1)
                    .max()
                    .unwrap_or(-1000);
                2 * value + 3 * future - inputs.len() as i64
            }
            _ => 2 * value - inputs.len() as i64,
        };
        if best.as_ref().is_none_or(|(previous, _)| score > *previous) {
            best = Some((score, inputs));
        }
    }
    best.map_or_else(Vec::new, |(_, inputs)| inputs)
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

fn placements(game: &Game<'_>) -> Vec<(Vec<Input>, Game<'static>)> {
    search_placements(game, 10, false)
}

fn search_placements(
    game: &Game<'_>,
    max_depth: usize,
    charged_moves: bool,
) -> Vec<(Vec<Input>, Game<'static>)> {
    let actions = [
        Input::Neutral,
        Input::Left,
        Input::Right,
        Input::A,
        Input::B,
        Input::A | Input::Left,
        Input::A | Input::Right,
        Input::B | Input::Left,
        Input::B | Input::Right,
    ];
    let tap_buttons = Input::Left | Input::Right | Input::A | Input::B;
    let mut queue = VecDeque::from([(forecast(game), Vec::new())]);
    let mut seen = HashSet::new();
    let mut locked = HashSet::new();
    let mut results = Vec::new();
    while let Some((position, path)) = queue.pop_front() {
        let observed = position.observe();
        let Some(active) = observed.active.filter(|_| observed.phase == Phase::Active) else {
            continue;
        };
        if !seen.insert((
            active.cells,
            position.previous_input.0,
            charged_moves && position.das == crate::DAS_DELAY,
        )) {
            continue;
        }

        for action in [Input::Down, Input::Down | Input::A, Input::Down | Input::B] {
            let mut landing = forecast(&position);
            landing.step(action).unwrap();
            while landing.observe().phase == Phase::Active {
                landing.step(Input::Down).unwrap();
            }
            let observed = landing.observe();
            if observed.phase == Phase::Locking && locked.insert(observed.active.unwrap().cells) {
                let mut inputs = path.clone();
                inputs.push(action);
                results.push((inputs, landing));
            }
        }
        if path.len() >= max_depth {
            continue;
        }
        for action in actions {
            // Pulse directional buttons to move without waiting for DAS.
            let repeated = action.0 & position.previous_input.0 & tap_buttons.0;
            let charged = charged_moves && position.das == crate::DAS_DELAY;
            let rotation_buttons = (Input::A | Input::B).0;
            if repeated & rotation_buttons != 0 || (repeated != 0 && !charged) {
                continue;
            }
            let mut next = forecast(&position);
            next.step(action).unwrap();
            if next.observe().phase == Phase::Active {
                let mut inputs = path.clone();
                inputs.push(action);
                queue.push_back((next, inputs));
            }
        }
    }
    results
}

#[derive(Clone, Copy, Default)]
pub struct PlacementAudit {
    pub standard: usize,
    pub deeper: usize,
    pub entry: usize,
}

/// Whether evaluating every generated landing changes the two-ply decision.
pub fn audit_shortlist(game: &Game<'_>) -> bool {
    let evaluation = Evaluation::Checkpoint(CheckpointTuning::default());
    plan(game, evaluation) != plan_with_breadth(game, evaluation, usize::MAX)
}

/// Compare legal landings from the usual neutral spawn with a deeper search
/// and with entry combinations that charge DAS or rotate before gravity.
pub fn audit_move_coverage(game: &Game<'_>) -> Option<PlacementAudit> {
    if game.mode != Mode::TwentyG
        || game.ending.is_some()
        || !matches!(game.state, State::EntryDelay(ENTRY_DELAY))
        || game.piece_count % 17 != 1
    {
        return None;
    }
    let spawn = |direction, rotation| {
        let mut position = forecast(game);
        while matches!(position.state, State::EntryDelay(_) | State::EntryEnd) {
            position.step(direction).ok()?;
        }
        position.step(direction | rotation).ok()?;
        Some(position)
    };
    let cells = |(_, landing): (Vec<Input>, Game<'static>)| landing.observe().active.unwrap().cells;
    let neutral = spawn(Input::Neutral, Input::Neutral)?;
    let base: HashSet<_> = placements(&neutral).into_iter().map(cells).collect();
    let mut more = base.clone();
    more.extend(search_placements(&neutral, 20, true).into_iter().map(cells));
    let deeper = more.len();
    for direction in [Input::Neutral, Input::Left, Input::Right] {
        for rotation in [Input::Neutral, Input::A, Input::B] {
            if direction == Input::Neutral && rotation == Input::Neutral {
                continue;
            }
            if let Some(position) = spawn(direction, rotation) {
                more.extend(
                    search_placements(&position, 20, true)
                        .into_iter()
                        .map(cells),
                );
            }
        }
    }
    Some(PlacementAudit {
        standard: base.len(),
        deeper,
        entry: more.len(),
    })
}

fn evaluate_landing(mut game: Game<'static>, evaluation: Evaluation) -> (Game<'static>, i64) {
    let before = game.observe();
    let ranked = game.ending.is_none();
    let lines = settle_landing(&mut game);
    let after = game.observe();
    let value = match evaluation {
        Evaluation::Checkpoint(tuning) if ranked => {
            checkpoint_value(before, after, game.gm_checkpoints(), lines, tuning)
        }
        Evaluation::Checkpoint(tuning) if before.score < GM_CHECKPOINTS[2].1 => i64::from(
            board_value(after.board_rows, lines, Some((&tuning.late, 100))),
        ),
        _ => i64::from(board_value(after.board_rows, lines, None)),
    };
    (game, value)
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

fn checkpoint_value(
    before: Observation,
    after: Observation,
    passed: [bool; 2],
    lines: i32,
    tuning: CheckpointTuning,
) -> i64 {
    let index = match before.level {
        0..300 => 0,
        300..500 => 1,
        _ if before.score < GM_CHECKPOINTS[2].1 => 2,
        _ => return i64::from(board_value(after.board_rows, lines, None)),
    };
    let weights = if index == 2 {
        &tuning.late
    } else {
        &tuning.early
    };
    let (level, score, _) = GM_CHECKPOINTS[index];
    let needed = score.saturating_sub(before.score) / u32::from(level - before.level);
    let pressure = match tuning.relax_below {
        0 => 100,
        threshold => (100 * needed / u32::from(threshold)).min(100) as i32,
    };
    let value = i64::from(board_value(
        after.board_rows,
        lines,
        Some((weights, pressure)),
    ));
    if after.level >= level {
        let qualified = match index {
            0 | 1 => passed[index],
            _ => after.grade == crate::Grade::GM,
        };
        return value + if qualified { 5_000 } else { 0 };
    }
    // Normalize points gained per clear for the game's level-based scoring.
    let urgency = i64::from((needed / 20).clamp(2, weights.urgency_cap));
    let points = i64::from(after.score - before.score);
    value
        + points * weights.points * urgency * i64::from(pressure)
            / ((i64::from(after.level) + 40) * 100)
}

fn board_value(board: Board, lines: i32, weights: Option<(&CheckpointWeights, i32)>) -> i32 {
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
    if let Some((weights, pressure)) = weights.filter(|&(_, pressure)| pressure > 0) {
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
        return base + baseline + (checkpoint - baseline) * pressure / 100;
    }
    base + baseline
}
