//! Frame-by-frame reference for validating staged sweeps.
use crate::policy::Bot;
use crate::{Game, Grade, Mode, State};

pub(super) const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub(super) const PRIME: u64 = 0x100_0000_01b3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaceResult {
    pub seed: u16,
    pub level: u16,
    pub score: u32,
    pub grade: Grade,
    pub frames: u32,
    pub checkpoints: [bool; 2],
    pub input_digest: u64,
}

fn result(game: &Game<'_>, seed: u16, input_digest: u64) -> RaceResult {
    RaceResult {
        seed,
        level: game.level,
        score: game.score,
        grade: game.grade,
        frames: game.clock_frames,
        checkpoints: game.gm_checkpoints(),
        input_digest,
    }
}

pub(super) fn finished(game: &Game<'_>) -> bool {
    game.level >= 999 || matches!(game.state, State::Finished)
}

pub fn race_reference(mode: Mode, seed: u16) -> RaceResult {
    let mut game = Game::seeded(mode, seed);
    let mut bot = Bot::default();
    let mut digest = OFFSET;
    while !finished(&game) {
        let input = bot.input(&game);
        digest = (digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
        game.step(input).unwrap();
    }
    result(&game, seed, digest)
}
