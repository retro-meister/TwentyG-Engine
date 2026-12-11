//! Play the timed roll using 20G reachability and the one visible preview.
use super::evaluation::board_value;
use super::settle_landing;
use super::{Entry, entry_spawns, forecast_with_visible_next, query_input};
use crate::game::{Game, Input, Phase, State};
use crate::movement_20g;

struct Placement {
    inputs: Vec<Input>,
    after: Game<'static>,
    value: i64,
}

fn placements<'a>(game: &'a Game<'_>) -> impl Iterator<Item = Placement> + 'a {
    let mut moves = [0; movement_20g::BATCH_OUTPUT_WORDS];
    if let Some(query) = query_input(game) {
        movement_20g::search_batch(&movement_20g::batch_query(&[query]), &mut moves);
    }
    let count = if moves[0] == movement_20g::OVERFLOW {
        0
    } else {
        moves[0] as usize
    };
    (0..count).map(move |index| {
        let packed = movement_20g::packed_landing(&moves, index);
        let (_, word) = movement_20g::landing_metadata((packed >> 32) as u32);
        let path = movement_20g::landing_inputs(packed, word);
        let mut after = forecast_with_visible_next(game);
        let mut inputs = Vec::new();
        for &bits in &path[..(word >> 16) as usize] {
            // At 20G the last rotation already lands on the stack. Let the
            // normal lock delay use up roll time instead of pressing Down.
            let input = Input(bits & !Input::Down.bits());
            after.step(input).unwrap();
            inputs.push(input);
            if !matches!(after.state, State::Active { .. }) {
                break;
            }
        }
        while matches!(after.state, State::Active { .. }) {
            after.step(Input::Neutral).unwrap();
        }
        let lines = settle_landing(&mut after);
        // Occupied cells near the spawn leave few recovery moves at 20G.
        // Clearing also consumes part of the fixed roll before the next spawn.
        let danger: i32 = after.field.rows[..8]
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let height = 8 - i as i32;
                let center = row & 0b0001111000;
                height * height * (row.count_ones() + center.count_ones()) as i32
            })
            .sum();
        let value =
            i64::from(board_value(after.field.rows, lines, None) + 200 * lines - 12 * danger);
        Placement {
            inputs,
            after,
            value,
        }
    })
}

fn best_entry(game: &Game<'_>) -> Option<(i64, Entry)> {
    entry_spawns(game)
        .filter_map(|(active, entry)| {
            let best = placements(&active).map(|p| p.value).max()?;
            Some((best, entry))
        })
        .max_by_key(|&(value, _)| value)
}

pub(super) fn entry(game: &Game<'_>) -> Entry {
    best_entry(game).map_or_else(Entry::default, |(_, entry)| entry)
}

pub(super) fn plan(game: &Game<'_>) -> Vec<Input> {
    let mut choices: Vec<_> = placements(game).collect();
    choices.sort_by_key(|p| std::cmp::Reverse(p.value));
    let mut best = None;
    for candidate in choices.into_iter().take(9) {
        if candidate.after.observe().phase == Phase::Finished {
            return candidate.inputs;
        }
        let score = best_entry(&candidate.after)
            .map_or(i64::MIN, |(value, _)| 2 * candidate.value + 3 * value);
        if best.as_ref().is_none_or(|(old, _)| score > *old) {
            best = Some((score, candidate.inputs));
        }
    }
    best.map_or_else(Vec::new, |(_, inputs)| inputs)
}
