//! Enumerate placements and the controller inputs that reach them.
use super::{Entry, forecast_with_visible_next};
use crate::game::{DAS_DELAY, Game, Input, Piece, State};
#[cfg(test)]
use crate::movement_20g::OUTPUT_WORDS;
use crate::movement_20g::{self, INPUT_WORDS};
use std::collections::{HashMap, HashSet, VecDeque};
pub(super) struct Landing {
    pub(super) state: Game<'static>,
    pub(super) inputs: Vec<Input>,
    pub(super) entry: Entry,
}

pub(super) fn entry_spawns<'a>(
    game: &'a Game<'_>,
) -> impl Iterator<Item = (Game<'static>, Entry)> + 'a {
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

pub(crate) fn spawn(game: &Game<'_>, entry: Entry) -> Option<Game<'static>> {
    let mut position = forecast_with_visible_next(game);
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

pub(super) fn movement_depth(game: &Game<'_>) -> usize {
    if game.mode.gravity(game.level) >= 20 * crate::game::ONE_ROW {
        10
    } else {
        7
    }
}

#[cfg(test)]
pub(super) fn landing_case(
    game: &Game<'_>,
) -> Result<([u32; INPUT_WORDS], [u32; OUTPUT_WORDS]), &'static str> {
    if game.mode.gravity(game.level) != 20 * crate::game::ONE_ROW || game.ending.is_some() {
        return Err("expected a ranked 20G position");
    }
    let input = query_input(game).ok_or("expected an active piece")?;
    let mut actual = [0; OUTPUT_WORDS];
    movement_20g::search(&input, &mut actual);
    if actual[0] == movement_20g::OVERFLOW {
        return Err("compact search exceeded its buffers or received unsupported controls");
    }
    let expected = landings(
        [(forecast_with_visible_next(game), Entry::default())],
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
        let word = movement_20g::landing_word(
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

pub(crate) fn query_input(game: &Game<'_>) -> Option<[u32; INPUT_WORDS]> {
    let State::Active { piece, remaining } = game.state else {
        return None;
    };
    let mut board = [0; 21];
    board[0] = game.field.hidden;
    board[1..].copy_from_slice(&game.field.rows);
    Some(movement_20g::input_words(
        board,
        piece.kind as u8,
        [piece.x, piece.y],
        piece.rotation,
        [game.previous_input.bits(), game.das, remaining],
    ))
}

pub(crate) fn landing_state(spawn: &Game<'_>, word: u32) -> Option<Game<'static>> {
    let State::Active { mut piece, .. } = spawn.state else {
        return None;
    };
    let frames = word >> 16;
    let pose = word & 0xffff;
    piece.x = (pose / 4 % 13) as i8 - 3;
    piece.y = (pose / (4 * 13)) as i8 - 1;
    piece.rotation = (pose % 4) as u8;
    let mut state = forecast_with_visible_next(spawn);
    state.state = State::Locking {
        piece,
        remaining: crate::game::LOCK_FLASH,
    };
    state.clock_frames += frames;
    // The last 20G input soft-drops in one frame.
    state.soft_drop_frames = 1;
    state.fall_fraction = 0;
    Some(state)
}

pub(super) fn landings(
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
            let mut landing = forecast_with_visible_next(&position);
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
                let mut next = forecast_with_visible_next(&position);
                next.step(input).unwrap();
                if matches!(next.state, State::Active { .. }) {
                    let mut inputs = path.clone();
                    inputs.push(input);
                    queue.push_back((next, inputs, entry));
                }
            }
        }
        if allow_tucks
            && path.len() < 4
            && position.mode.gravity(position.level) < crate::game::ONE_ROW
        {
            let mut next = forecast_with_visible_next(&position);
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
