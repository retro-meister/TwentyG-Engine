//! Frame-by-frame TGM1 rules, live bot, and seeded sweeps.
pub mod bot;
mod game;
mod movement_20g;
pub mod sweep;

pub use game::{
    ActivePiece, Board, Cell, Ending, Game, Grade, HEIGHT, Input, Mode, Observation, Phase, Piece,
    SPAWN_COLUMN, StepError, WIDTH,
};

/// Original import path for the live bot and sweep API.
pub mod policy {
    pub use crate::bot::{Bot, preview_lanes};
    pub use crate::sweep::{
        RaceResult, ResidentGame, ResidentTurn, commit_resident_turn, prepare_resident_turn,
        race_reference, resident_pending, resident_result, score_resident_preview, start_staged,
    };
}
