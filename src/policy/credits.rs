//! Keep the stack playable until the staff roll ends, using the visible preview.
use std::collections::{HashSet, VecDeque};

use super::{board_value, forecast, settle_landing};
use crate::{Game, Input, Phase};

fn evaluate_landing(mut game: Game<'static>) -> (Game<'static>, i64) {
    let lines = settle_landing(&mut game);
    let score = board_value(game.field.rows, lines, None);
    (game, i64::from(score))
}

pub(super) fn plan(game: &Game<'_>) -> Vec<Input> {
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
                    .map(|(_, landing)| evaluate_landing(landing).1)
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
