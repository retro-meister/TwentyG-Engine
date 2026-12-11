//! Split a turn so the shortlist's preview searches can run independently.

use super::{
    MASTER_MODE, MAX_SHORTLIST_SIZE, OFFSET, ResidentGame, UNSUPPORTED, digest, enter_turn,
    finished, master, mode, move_inputs, play_placement, preview_value, restore, save, shortlist,
};
use crate::{FallingPiece, Game, Input, Mode, Piece, State};

use super::{RaceTuning, query_input, resident_pending};

pub const PREVIEW_LANES: usize = MAX_SHORTLIST_SIZE.next_power_of_two();
const INVALID_SCORE: i64 = i64::MIN;

// The active piece and controls, the shortlist length, then the packed
// path and immediate score for each shortlisted placement.
pub type ResidentTurn = [u64; 2 + 2 * MAX_SHORTLIST_SIZE];

pub fn start_staged(mode: Mode) -> ResidentGame {
    let mut memory = [0; 21];
    if mode == Mode::Master {
        memory[20] = MASTER_MODE;
    }
    memory
}

pub fn prepare_resident_turn<const LOW: bool>(
    seed: u16,
    memory: &mut ResidentGame,
    turn: &mut ResidentTurn,
) {
    turn[1] = 0;
    if !resident_pending(memory) {
        return;
    }
    let (mut game, mut digest) = if memory[0] == super::INITIAL {
        (Game::seeded(mode(memory), seed), OFFSET)
    } else {
        (restore(memory), digest(memory))
    };
    let tuning = RaceTuning::for_mode(game.mode);
    if enter_turn::<LOW>(&mut game, &mut digest, tuning).is_none() {
        memory[0] = UNSUPPORTED;
        return;
    }
    save(&game, digest, memory);
    if finished(&game) {
        return;
    }
    let Some(query) = query_input(&game) else {
        memory[0] = UNSUPPORTED;
        return;
    };
    let mut answer = [0; master::MAX_LANDINGS];
    let mut choices = [(0, 0); MAX_SHORTLIST_SIZE];
    let Some(count) = shortlist::<LOW>(&game, tuning, &mut answer, &mut choices) else {
        memory[0] = UNSUPPORTED;
        return;
    };
    turn[0] = u64::from(query[11]) | (u64::from(query[12]) << 32);
    turn[1] = count as u64;
    for (slot, &(index, score)) in choices[..count].iter().enumerate() {
        turn[2 + 2 * slot] = answer[index];
        turn[3 + 2 * slot] = score as u64;
    }
}

pub fn score_resident_preview<const LOW: bool>(
    memory: &ResidentGame,
    turn: &ResidentTurn,
    candidate: usize,
) -> i64 {
    if candidate >= turn[1] as usize {
        return INVALID_SCORE;
    }
    let packed = turn[2 + 2 * candidate];
    let value = turn[3 + 2 * candidate] as i64;
    preview_value::<LOW>(
        &restore_turn(memory, turn),
        packed,
        value,
        RaceTuning::for_mode(mode(memory)),
    )
    .unwrap_or(INVALID_SCORE)
}

pub fn commit_resident_turn(memory: &mut ResidentGame, turn: &ResidentTurn, previews: &[i64]) {
    if !resident_pending(memory) {
        return;
    }
    let mut best = INVALID_SCORE;
    let mut winner = 0;
    let mut failed = false;
    for (index, &value) in previews[..turn[1] as usize].iter().enumerate() {
        failed |= value == INVALID_SCORE;
        if value > best {
            best = value;
            winner = index;
        }
    }
    if failed && best != i64::MAX {
        memory[0] = UNSUPPORTED;
        return;
    }
    let mut game = restore_turn(memory, turn);
    let mut digest = digest(memory);
    if turn[1] == 0 {
        play_placement(&mut game, &mut digest, &[]);
    } else {
        let packed = turn[2 + 2 * winner];
        let (path, count) = move_inputs(packed);
        play_placement(&mut game, &mut digest, &path[..count]);
    }
    save(&game, digest, memory);
}

fn restore_turn(memory: &ResidentGame, turn: &ResidentTurn) -> Game<'static> {
    let mut game = restore(memory);
    let [x, y, rotation, kind] = (turn[0] as u32).to_le_bytes();
    let [previous, das, remaining, _] = ((turn[0] >> 32) as u32).to_le_bytes();
    game.previous_input = Input(previous);
    game.das = das;
    game.state = State::Active {
        piece: FallingPiece {
            kind: Piece::ALL[usize::from(kind)],
            x: x as i8,
            y: y as i8,
            rotation,
        },
        remaining,
    };
    game
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{RaceTuning, race_reference, resident_result};

    #[test]
    fn staged_turns_match_reference_runs() {
        for (mode, seed) in [(Mode::TwentyG, 60011), (Mode::Master, 39745)] {
            let mut memory = start_staged(mode);
            let mut turn = [0; 2 + 2 * MAX_SHORTLIST_SIZE];
            for _ in 0..2048 {
                if !resident_pending(&memory) {
                    break;
                }
                if mode == Mode::Master {
                    prepare_resident_turn::<true>(seed, &mut memory, &mut turn);
                } else {
                    prepare_resident_turn::<false>(seed, &mut memory, &mut turn);
                }
                assert_ne!(
                    memory[0], UNSUPPORTED,
                    "prepare at level {}",
                    memory[17] as u16
                );
                let scores = core::array::from_fn::<_, PREVIEW_LANES, _>(|lane| {
                    if mode == Mode::Master {
                        score_resident_preview::<true>(&memory, &turn, lane)
                    } else {
                        score_resident_preview::<false>(&memory, &turn, lane)
                    }
                });
                commit_resident_turn(&mut memory, &turn, &scores);
                assert_ne!(
                    memory[0], UNSUPPORTED,
                    "preview at level {}",
                    memory[17] as u16
                );
            }
            assert_eq!(
                resident_result(seed, &memory),
                Some(race_reference(mode, seed, RaceTuning::for_mode(mode)))
            );
        }
    }
}
