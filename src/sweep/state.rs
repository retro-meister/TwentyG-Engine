//! The packed game state carried between device launches.
use super::{ENTRY_DELAY, RaceResult, finished, movement_20g};
use crate::game::{Field, Game, Grade, Input, Mode, Piece, PieceStream, Randomizer, State};
pub(super) const INITIAL: u32 = 0;
pub(super) const RUNNING: u32 = 1;
pub(super) const FINISHED: u32 = 2;
pub(super) const UNSUPPORTED: u32 = 3;
pub(super) const MASTER_MODE: u32 = 1 << 31;
/// Packed state at the beginning of entry delay. The device retains these words
/// between launches, and the host only needs them for completed results.
pub type ResidentGame = [u32; 21];
pub(super) fn digest(memory: &ResidentGame) -> u64 {
    u64::from(memory[18]) | (u64::from(memory[19]) << 32)
}

pub(super) fn save(game: &Game<'_>, digest: u64, memory: &mut ResidentGame) {
    let Some((preview, rng)) = game.upcoming.seeded_parts() else {
        memory[0] = UNSUPPORTED;
        return;
    };
    memory[0] = if finished(game) { FINISHED } else { RUNNING };
    memory[1..12].copy_from_slice(
        &movement_20g::input_words(
            core::array::from_fn(|row| {
                if row == 0 {
                    game.field.hidden
                } else {
                    game.field.rows[row - 1]
                }
            }),
            0,
            [0; 2],
            0,
            [0; 3],
        )[..11],
    );
    let (seed, history) = rng.state();
    memory[12] = seed;
    memory[13] = history[0] as u32
        | ((history[1] as u32) << 4)
        | ((history[2] as u32) << 8)
        | ((history[3] as u32) << 12)
        | ((preview as u32) << 16);
    memory[14] = game.score;
    memory[15] = game.clock_frames;
    memory[16] = game.combo;
    memory[17] =
        u32::from(game.level) | (u32::from(game.grade.0) << 16) | (u32::from(game.gm_checks) << 24);
    memory[18] = digest as u32;
    memory[19] = (digest >> 32) as u32;
    memory[20] = u32::from(game.piece_count)
        | (u32::from(game.das) << 16)
        | if game.mode == Mode::Master {
            MASTER_MODE
        } else {
            0
        };
}

pub(super) fn mode(memory: &ResidentGame) -> Mode {
    if memory[20] & MASTER_MODE != 0 {
        Mode::Master
    } else {
        Mode::TwentyG
    }
}

pub(super) fn restore(memory: &ResidentGame) -> Game<'static> {
    let deal = memory[13];
    let field = Field {
        rows: core::array::from_fn(|row| {
            (memory[1 + row.div_ceil(2)] >> (16 * ((row + 1) % 2))) as u16
        }),
        hidden: memory[1] as u16,
        #[cfg(feature = "gui")]
        pieces: [[None; crate::WIDTH]; crate::HEIGHT],
        #[cfg(feature = "gui")]
        hidden_pieces: [None; crate::WIDTH],
    };
    Game {
        mode: mode(memory),
        field,
        upcoming: PieceStream::seeded(
            Piece::ALL[(deal >> 16) as usize],
            Randomizer::from_history(
                core::array::from_fn(|index| Piece::ALL[((deal >> (index * 4)) & 15) as usize]),
                memory[12],
            ),
        ),
        state: State::EntryDelay(ENTRY_DELAY),
        piece_count: memory[20] as u16,
        previous_input: Input::Neutral,
        das: (memory[20] >> 16) as u8,
        fall_fraction: 0,
        soft_drop_frames: 0,
        level: memory[17] as u16,
        clock_frames: memory[15],
        score: memory[14],
        combo: memory[16],
        grade: Grade((memory[17] >> 16) as u8),
        gm_checks: (memory[17] >> 24) as u8,
        ending: None,
    }
}

pub fn resident_result(seed: u16, memory: &ResidentGame) -> Option<RaceResult> {
    (memory[0] == FINISHED).then(|| RaceResult {
        seed,
        level: memory[17] as u16,
        score: memory[14],
        grade: Grade((memory[17] >> 16) as u8),
        frames: memory[15],
        checkpoints: [memory[17] & (1 << 24) != 0, memory[17] & (1 << 25) != 0],
        input_digest: digest(memory),
    })
}

pub fn resident_pending(memory: &ResidentGame) -> bool {
    memory[0] < FINISHED
}
