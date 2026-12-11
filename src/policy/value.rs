//! Outcome targets for the race policy, sampled immediately after a placement.
use super::{Bot, Evaluation, RaceTuning, forecast};
use crate::randomizer::Randomizer;
use crate::{ENTRY_DELAY, Game, Grade, Mode, Piece, PieceStream, State};

pub const VALUE_FEATURES: [&str; 11] = [
    "progress",
    "past_300",
    "past_500",
    "score",
    "max_height",
    "surface",
    "holes",
    "roughness",
    "near_full",
    "clock_deviation",
    "missed_check",
];

const SCALES: [i64; 11] = [999, 699, 499, 126000, 20, 200, 20, 40, 10, 3000, 1];

fn raw_features(game: &Game<'_>) -> [i64; VALUE_FEATURES.len()] {
    let mut heights = [0u32; crate::WIDTH];
    let mut covered = 0;
    let mut holes = 0;
    let mut near_full = 0;
    for &row in &game.field.rows {
        covered |= row;
        holes += (covered & !row).count_ones();
        near_full += u32::from(row.count_ones() >= 8);
        for (column, height) in heights.iter_mut().enumerate() {
            *height += u32::from((covered >> column) & 1);
        }
    }
    let level = i64::from(game.level);
    let missed = (game.level >= 300 && game.gm_checks & 1 == 0)
        || (game.level >= 500 && game.gm_checks & 2 == 0);
    [
        level,
        (level - 300).max(0),
        (level - 500).max(0),
        i64::from(game.score),
        i64::from(*heights.iter().max().unwrap()),
        i64::from(heights.iter().sum::<u32>()),
        i64::from(holes),
        i64::from(heights.windows(2).map(|p| p[0].abs_diff(p[1])).sum::<u32>()),
        i64::from(near_full),
        i64::from(game.clock_frames) - 33 * level,
        i64::from(missed),
    ]
}

fn features(game: &Game<'_>) -> [f32; 11] {
    let raw = raw_features(game);
    core::array::from_fn(|i| raw[i] as f32 / SCALES[i] as f32)
}

#[cfg(feature = "learned-value")]
mod coefficients;

#[cfg(feature = "learned-value")]
pub(super) fn leaf_bonus(game: &Game<'_>) -> i64 {
    if game.ending.is_some() {
        return 0;
    }
    // Integer inference keeps CPU and CUDA decisions identical at close ties.
    const UNIT: i64 = 1_000_000;
    let x = raw_features(game);
    let heads = &coefficients::COEFFICIENTS[usize::from(game.mode == Mode::Master)];
    let predict = |weights: &[i64; 12]| {
        let mut value = weights[0];
        for i in 0..x.len() {
            let w = weights[i + 1];
            let scale = SCALES[i];
            value += (w / scale) * x[i] + (w % scale) * x[i] / scale;
        }
        value
    };
    let gm_probability = predict(&heads[0]).clamp(0, UNIT);
    let frames_left = (33 * i64::from(999 - game.level) * UNIT + predict(&heads[1])).max(0);
    (6000 * gm_probability - 2 * frames_left / 5) / UNIT
}

#[cfg(not(feature = "learned-value"))]
pub(super) fn leaf_bonus(_: &Game<'_>) -> i64 {
    0
}

pub struct ValueSample {
    pub features: [f32; VALUE_FEATURES.len()],
    pub gm: bool,
    pub remaining_frames: u32,
}

/// Fork at a reproducible placement, keeping the visible preview and replacing
/// the entire hidden deal independently for each continuation.
pub fn value_samples(mode: Mode, seed: u16) -> Vec<ValueSample> {
    let mut game = Game::seeded(mode, seed);
    let tuning = RaceTuning::for_mode(mode);
    let mut bot = Bot::new(Evaluation::Race(tuning));
    let fork_at = 1 + u32::from(seed) * 137 % 400;
    let mut history = [Piece::Z; 4];
    let mut seen = None;
    while game.ending.is_none() && !matches!(game.state, State::Finished) {
        if matches!(game.state, State::Active { .. }) && seen != Some(game.piece_count) {
            seen = Some(game.piece_count);
            if let State::Active { piece, .. } = game.state {
                history.rotate_right(1);
                history[0] = piece.kind;
            }
        }
        if matches!(game.state, State::EntryDelay(ENTRY_DELAY))
            && u32::from(game.piece_count) >= fork_at
        {
            break;
        }
        game.step(bot.input(&game)).unwrap();
    }
    if game.ending.is_some() || matches!(game.state, State::Finished) {
        return Vec::new();
    }
    let preview = game.upcoming.peek().unwrap();
    history.rotate_right(1);
    history[0] = preview;
    let mut samples = Vec::new();
    for branch in 0..2 {
        let mut future = forecast(&game);
        let salt = u32::from(seed).wrapping_mul(0x9e3779b9) ^ [0x3676ab17, 0xa24baed5][branch];
        future.upcoming = PieceStream::seeded(preview, Randomizer::from_history(history, salt));
        let mut bot = Bot::new(Evaluation::Race(tuning));
        let mut positions = Vec::new();
        while future.ending.is_none() && !matches!(future.state, State::Finished) {
            if matches!(future.state, State::EntryDelay(ENTRY_DELAY))
                && (future.piece_count - game.piece_count).is_multiple_of(24)
            {
                positions.push((features(&future), future.clock_frames));
            }
            future.step(bot.input(&future)).unwrap();
        }
        samples.extend(positions.into_iter().map(|(features, clock)| ValueSample {
            features,
            gm: future.grade == Grade::GM,
            remaining_frames: future.clock_frames - clock,
        }));
    }
    samples
}
