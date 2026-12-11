use super::{CheckpointTuning, Evaluation, board_value, evaluate_landing, forecast, placements};
use crate::{
    Board, GM_CHECKPOINTS, Game, HEIGHT, Input, Observation, Phase, Piece, PieceStream, Randomizer,
    WIDTH,
};

const SHORTLIST: usize = 4;
const SAMPLES: usize = 4;
const HORIZON: usize = 3;

pub const FEATURE_NAMES: [&str; 17] = [
    "heuristic",
    "points",
    "gain_under_pressure",
    "height",
    "center_height",
    "holes",
    "hole_depth",
    "roughness",
    "well_rows",
    "reachable_tetris",
    "preview_landings",
    "combo",
    "frames",
    "levels",
    "checkpoint_passed",
    "checkpoint_missed",
    "top_out",
];

type Features = [f32; FEATURE_NAMES.len()];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveRanker(Features);

impl MoveRanker {
    pub fn new(weights: [f32; FEATURE_NAMES.len()]) -> Option<Self> {
        weights
            .iter()
            .all(|weight| weight.is_finite())
            .then_some(Self(weights))
    }

    fn score(self, features: Features) -> f64 {
        self.0
            .into_iter()
            .zip(features)
            .map(|(weight, value)| f64::from(weight) * f64::from(value))
            .sum()
    }
}

#[derive(Debug, PartialEq)]
pub struct TrainingPair {
    pub difference: [f32; FEATURE_NAMES.len()],
    pub prefer_first: bool,
}

struct Candidate {
    inputs: Vec<Input>,
    after: Game<'static>,
    prior: i64,
    preview_landings: usize,
}

pub(super) fn plan(
    game: &Game<'_>,
    history: [Piece; 4],
    ranker: Option<MoveRanker>,
    examples: Option<&mut Vec<TrainingPair>>,
) -> Vec<Input> {
    let tuning = CheckpointTuning::default();
    let policy = Evaluation::Checkpoint(tuning);
    let mut first_moves: Vec<_> = placements(game)
        .into_iter()
        .map(|(inputs, landing)| {
            let (after, value) = evaluate_landing(landing, policy);
            (inputs, after, value)
        })
        .collect();
    first_moves.sort_by_key(|(_, _, value)| -*value);

    let mut candidates: Vec<_> = first_moves
        .into_iter()
        .take(9)
        .map(|(inputs, mut after, value)| {
            let mut preview_landings = 0;
            let prior = if spawn_preview(&mut after).is_some() {
                let (best, count) = greedy_lock(&after, policy);
                preview_landings = count;
                if let Some((position, future)) = best {
                    after = position;
                    2 * value + 3 * future - inputs.len() as i64
                } else {
                    2 * value - 1000 - inputs.len() as i64
                }
            } else {
                -100_000
            };
            Candidate {
                inputs,
                after,
                prior,
                preview_landings,
            }
        })
        .collect();
    candidates.sort_by_key(|candidate| -candidate.prior);
    candidates.truncate(SHORTLIST);

    let origin = game.observe();
    let best = if let Some(ranker) = ranker {
        let can_survive_preview = candidates
            .iter()
            .any(|candidate| candidate.preview_landings != 0);
        candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| !can_survive_preview || candidate.preview_landings != 0)
            .map(|(index, candidate)| (index, ranker.score(features(game, origin, candidate))))
            .max_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| right.0.cmp(&left.0))
            })
            .map(|(index, _)| index)
    } else {
        let futures = sampled_futures(origin, history);
        let scores: Vec<_> = candidates
            .iter()
            .map(|candidate| {
                candidate.prior / 3
                    + futures
                        .iter()
                        .map(|future| {
                            outcome(origin, game.gm_checkpoints(), candidate, future, tuning)
                        })
                        .sum::<i64>()
                        / SAMPLES as i64
            })
            .collect();
        if let Some(examples) = examples {
            let features: Vec<_> = candidates
                .iter()
                .map(|candidate| features(game, origin, candidate))
                .collect();
            for first in 0..features.len() {
                for second in first + 1..features.len() {
                    if scores[first] != scores[second] {
                        examples.push(TrainingPair {
                            difference: std::array::from_fn(|i| {
                                features[first][i] - features[second][i]
                            }),
                            prefer_first: scores[first] > scores[second],
                        });
                    }
                }
            }
        }
        scores
            .iter()
            .enumerate()
            .max_by_key(|&(index, score)| (*score, std::cmp::Reverse(index)))
            .map(|(index, _)| index)
    };
    best.map_or_else(Vec::new, |index| candidates.swap_remove(index).inputs)
}

fn spawn_preview(position: &mut Game<'_>) -> Option<()> {
    while position.observe().phase == Phase::Entry {
        position.step(Input::Neutral).ok()?;
    }
    (position.observe().phase == Phase::Active).then_some(())
}

fn greedy_lock(game: &Game<'_>, policy: Evaluation) -> (Option<(Game<'static>, i64)>, usize) {
    let moves = placements(game);
    let count = moves.len();
    let best = moves
        .into_iter()
        .map(|(_, landing)| evaluate_landing(landing, policy))
        .reduce(|best, candidate| {
            if candidate.1 > best.1 {
                candidate
            } else {
                best
            }
        });
    (best, count)
}

fn sampled_futures(
    observation: Observation,
    mut history: [Piece; 4],
) -> [[Piece; HORIZON]; SAMPLES] {
    if let Some(preview) = observation.next {
        history.rotate_right(1);
        history[0] = preview;
    }
    // Generate independent hypothetical deals from the visible four-piece history.
    // Using this observation-derived seed only makes repeated decisions reproducible.
    let seed = observation
        .board_rows
        .into_iter()
        .fold(observation.level.into(), |seed: u32, row| {
            (seed ^ u32::from(row)).wrapping_mul(16_777_619)
        });
    std::array::from_fn(|sample| {
        let mut randomizer = Randomizer::from_history(
            history,
            seed.wrapping_add((sample as u32 + 1).wrapping_mul(0x9e37_79b9)),
        );
        std::array::from_fn(|_| randomizer.next())
    })
}

fn outcome(
    origin: Observation,
    passed: [bool; 2],
    candidate: &Candidate,
    future: &[Piece],
    tuning: CheckpointTuning,
) -> i64 {
    let mut position = forecast(&candidate.after);
    for &piece in future {
        position.upcoming = PieceStream::preview_only(Some(piece));
        if spawn_preview(&mut position).is_none() {
            return -8_000;
        }
        let (Some((after, _)), _) = greedy_lock(&position, Evaluation::Checkpoint(tuning)) else {
            return -8_000;
        };
        position = after;
    }
    let observation = position.observe();
    let (qualified, missed) =
        checkpoint_changes(origin, passed, observation, position.gm_checkpoints());
    let gain = i64::from(observation.score - origin.score);
    let pressure = i64::from(points_needed(origin).clamp(20, 100));
    i64::from(board_value(
        observation.board_rows,
        0,
        Some((&tuning.early, 100)),
    )) + gain * (80 + 3 * pressure) / (i64::from(origin.level) + 40)
        + 2_500 * i64::from(qualified - missed)
        - i64::from(observation.clock_frames - origin.clock_frames)
}

fn points_needed(origin: Observation) -> u32 {
    let (level, score, _) = GM_CHECKPOINTS[usize::from(origin.level >= 300)];
    score.saturating_sub(origin.score) / u32::from(level - origin.level)
}

fn checkpoint_changes(
    origin: Observation,
    passed: [bool; 2],
    after: Observation,
    flags: [bool; 2],
) -> (i32, i32) {
    let mut qualified = 0;
    let mut missed = 0;
    for (index, &(level, _, _)) in GM_CHECKPOINTS[..2].iter().enumerate() {
        if origin.level < level && after.level >= level {
            qualified += i32::from(flags[index] && !passed[index]);
            missed += i32::from(!flags[index]);
        }
    }
    (qualified, missed)
}

fn features(game: &Game<'_>, origin: Observation, candidate: &Candidate) -> Features {
    let after = candidate.after.observe();
    let mut heights = [0; WIDTH];
    let mut holes = 0;
    let mut depth = 0;
    for (index, row) in after.board_rows.into_iter().enumerate() {
        let height = HEIGHT - index;
        for (column, top) in heights.iter_mut().enumerate() {
            if row & (1 << column) != 0 {
                *top = (*top).max(height);
            } else if *top > height {
                holes += 1;
                depth += *top - height;
            }
        }
    }
    let max_height = *heights.iter().max().unwrap();
    let center_height = *heights[3..7].iter().max().unwrap();
    let roughness: usize = heights
        .windows(2)
        .map(|pair| pair[0].abs_diff(pair[1]))
        .sum();
    let well_rows = [0, WIDTH - 1]
        .into_iter()
        .map(|column| almost_full_rows(after.board_rows, column))
        .max()
        .unwrap();
    let reachable_tetris = well_rows >= 4 && can_clear_tetris(&candidate.after);
    let gain = (after.score - origin.score) as f32 / (f32::from(origin.level) + 40.0);
    let (passed, missed) = checkpoint_changes(
        origin,
        game.gm_checkpoints(),
        after,
        candidate.after.gm_checkpoints(),
    );
    [
        candidate.prior.max(-10_000) as f32 / 1500.0,
        gain,
        gain * points_needed(origin).min(150) as f32 / 75.0,
        max_height as f32 / 8.0,
        center_height as f32 / 8.0,
        holes as f32 / 4.0,
        depth as f32 / 24.0,
        roughness as f32 / 12.0,
        well_rows as f32 / 4.0,
        u8::from(reachable_tetris).into(),
        candidate.preview_landings as f32 / 20.0,
        candidate.after.combo as f32 / 5.0,
        (after.clock_frames - origin.clock_frames) as f32 / 100.0,
        f32::from(after.level - origin.level) / 4.0,
        passed as f32,
        missed as f32,
        u8::from(after.phase == Phase::Finished).into(),
    ]
}

fn almost_full_rows(board: Board, column: usize) -> usize {
    let mask = crate::FULL_ROW ^ (1 << column);
    let mut streak = 0;
    let mut best = 0;
    for row in board {
        if row == mask {
            streak += 1;
            best = best.max(streak);
        } else {
            streak = 0;
        }
    }
    best
}

fn can_clear_tetris(game: &Game<'_>) -> bool {
    let mut position = forecast(game);
    position.upcoming = PieceStream::preview_only(Some(Piece::I));
    spawn_preview(&mut position).is_some()
        && placements(&position).into_iter().any(|(_, landing)| {
            evaluate_landing(landing, Evaluation::Baseline).0.level == position.level + 4
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_randomizer_does_not_affect_rollouts_or_training_labels() {
        let hidden_piece = |seed| {
            let (_, mut randomizer) = Randomizer::new(seed);
            randomizer.next();
            randomizer.next()
        };
        let first = Game::seeded_20g(0);
        let second = (1..=u16::MAX)
            .find_map(|seed| {
                let game = Game::seeded_20g(seed);
                (game.observe() == first.observe() && hidden_piece(seed) != hidden_piece(0))
                    .then_some(game)
            })
            .unwrap();
        let history = [
            first.observe().active.unwrap().kind,
            Piece::Z,
            Piece::Z,
            Piece::Z,
        ];
        let mut first_pairs = Vec::new();
        let mut second_pairs = Vec::new();
        assert_eq!(
            plan(&first, history, None, Some(&mut first_pairs)),
            plan(&second, history, None, Some(&mut second_pairs)),
        );
        assert!(!first_pairs.is_empty());
        assert_eq!(first_pairs, second_pairs);
        let ranker = MoveRanker::new([1.0; FEATURE_NAMES.len()]);
        assert_eq!(
            plan(&first, history, ranker, None),
            plan(&second, history, ranker, None)
        );
    }
}
