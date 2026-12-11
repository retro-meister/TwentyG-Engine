//! Heuristic policy with lookahead through the visible next piece.

use std::collections::{HashSet, VecDeque};

use crate::{Board, Game, Input, Phase, PieceStream, State};

/// Issues inputs for one run, planning each piece as it enters play.
#[derive(Default)]
pub struct Bot {
    piece_number: Option<u16>,
    inputs: VecDeque<Input>,
}

impl Bot {
    /// Return the input for the current frame. Call once before each step.
    pub fn input(&mut self, game: &Game<'_>) -> Input {
        let observed = game.observe();
        let Some(piece) = observed.active.filter(|_| observed.phase == Phase::Active) else {
            return Input::Neutral;
        };
        if self.piece_number != Some(piece.number) {
            self.inputs = plan(game).into();
            self.piece_number = Some(piece.number);
        }
        self.inputs.pop_front().unwrap_or(Input::Down)
    }
}

fn plan(game: &Game<'_>) -> Vec<Input> {
    let mut choices: Vec<_> = placements(game)
        .into_iter()
        .map(|(inputs, landing)| {
            let (after, value) = evaluate_landing(landing);
            (inputs, after, value)
        })
        .collect();
    choices.sort_by_key(|choice| -choice.2);

    let mut best = None;
    for (inputs, mut after, value) in choices.into_iter().take(9) {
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
            Phase::Credits | Phase::Finished => i32::MIN,
            Phase::Active => {
                let future = placements(&after)
                    .into_iter()
                    .map(|(_, landing)| evaluate_landing(landing).1)
                    .max()
                    .unwrap_or(-1000);
                2 * value + 3 * future - inputs.len() as i32
            }
            _ => 2 * value - inputs.len() as i32,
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
        upcoming: PieceStream::PreviewOnly(game.upcoming.peek()),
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
        if !seen.insert((active.cells, position.previous_input.0)) {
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
        if path.len() >= 10 {
            continue;
        }
        for action in actions {
            // Pulse directional buttons to move without waiting for DAS.
            if action.0 & position.previous_input.0 & tap_buttons.0 != 0 {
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

fn evaluate_landing(mut game: Game<'static>) -> (Game<'static>, i32) {
    let before = game.observe().level;
    let ranked = game.ending.is_none();
    while game.observe().phase == Phase::Locking {
        game.step(Input::Neutral).unwrap();
    }
    let lines = if before == 999 {
        match game.state {
            State::Clearing { rows, .. } => rows.count_ones() as i32,
            _ => 0,
        }
    } else {
        i32::from(game.observe().level - before)
    };
    if !ranked || game.ending.is_none() {
        while game.observe().phase == Phase::Clear {
            game.step(Input::Neutral).unwrap();
        }
    }
    let value = board_value(game.observe().board_rows, lines);
    (game, value)
}

fn board_value(board: Board, lines: i32) -> i32 {
    let mut height = [0_i32; 10];
    let mut holes = 0;
    let mut depth = 0;
    let mut row_transitions = 0;
    for (row, cells) in board.into_iter().enumerate() {
        let level = 20 - row as i32;
        for (col, top) in height.iter_mut().enumerate() {
            if cells & (1 << col) != 0 {
                if *top == 0 {
                    *top = level;
                }
            } else if *top != 0 {
                holes += 1;
                depth += *top - level;
            }
        }
        let with_walls = (cells << 1) | 1 | (1 << 11);
        row_transitions += ((with_walls ^ (with_walls >> 1)) & 0x7ff).count_ones() as i32;
    }
    let tallest = *height.iter().max().unwrap();
    let aggregate: i32 = height.iter().sum();
    let bump: i32 = height.windows(2).map(|h| (h[1] - h[0]).abs()).sum();
    let edge_height: i32 = height
        .iter()
        .enumerate()
        .map(|(i, h)| h * (2 * i as i32 - 9).abs())
        .sum();
    let wells: i32 = (0..10)
        .map(|i| {
            let left = if i == 0 { 20 } else { height[i - 1] };
            let right = if i == 9 { 20 } else { height[i + 1] };
            (left.min(right) - height[i]).max(0).pow(2)
        })
        .sum();
    let column_transitions: i32 = board
        .windows(2)
        .map(|rows| (rows[0] ^ rows[1]).count_ones() as i32)
        .sum();
    [0, 35, 80, 135, 200][lines as usize]
        - 300 * holes
        - 18 * depth
        - 20 * bump
        - 25 * tallest
        - 2 * aggregate
        - 10 * wells
        - 10 * row_transitions
        - 10 * column_transitions
        - 3 * edge_height
}
