//! Drive the race policy a batch of independent landing queries at a time.

use super::{
    Choice, Entry, Landing, RaceTuning, compact20g, entry_spawns, evaluate_state, forecast,
    landing_state, landings, query_input, shortlist, spawn,
};
use crate::policy::{Bot, Evaluation};
use crate::{Game, Grade, Input, Mode, State};
use compact20g::{Answer, Query};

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

pub fn race_reference(mode: Mode, seed: u16, tuning: RaceTuning) -> RaceResult {
    let mut game = Game::seeded(mode, seed);
    let mut bot = Bot::new(Evaluation::Race(tuning));
    let mut digest = OFFSET;
    while !finished(&game) {
        let input = bot.input(&game);
        digest = (digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
        game.step(input).unwrap();
    }
    result(&game, seed, digest)
}

enum Pending {
    Start,
    Entry(Vec<(Game<'static>, Entry)>),
    Active,
    Preview(Vec<(Choice, Option<Game<'static>>)>),
    Done,
}

/// One offline game. Its piece generator stays with the frame simulator and
/// never travels with the masked boards and controls sent to the backend.
pub struct RaceRun {
    seed: u16,
    game: Game<'static>,
    digest: u64,
    tuning: RaceTuning,
    cpu: Bot,
    pending: Pending,
    queries: Vec<Query>,
    fallbacks: u32,
}

impl RaceRun {
    pub fn new(mode: Mode, seed: u16, tuning: RaceTuning) -> Self {
        Self {
            seed,
            game: Game::seeded(mode, seed),
            digest: OFFSET,
            tuning,
            cpu: Bot::new(Evaluation::Race(tuning)),
            pending: Pending::Start,
            queries: Vec::with_capacity(7),
            fallbacks: 0,
        }
    }

    pub fn queries(&self) -> &[Query] {
        &self.queries
    }

    pub fn result(&self) -> Option<RaceResult> {
        matches!(self.pending, Pending::Done).then(|| result(&self.game, self.seed, self.digest))
    }

    pub fn fallbacks(&self) -> u32 {
        self.fallbacks
    }

    pub fn advance(&mut self, answers: &[Answer]) -> Result<(), &'static str> {
        if answers.len() != self.queries.len() {
            return Err("answer count differs from the pending queries");
        }
        self.queries.clear();
        match std::mem::replace(&mut self.pending, Pending::Start) {
            Pending::Done => {
                self.pending = Pending::Done;
                return Ok(());
            }
            Pending::Start => {}
            Pending::Entry(spawns) => {
                let mut best = None;
                visit_values(
                    &self.game,
                    &spawns,
                    &answers[0],
                    self.tuning,
                    &mut self.fallbacks,
                    |score, entry| {
                        // The existing entry planner keeps the last tied move.
                        if best.as_ref().is_none_or(|(value, _)| score >= *value) {
                            best = Some((score, entry));
                        }
                    },
                )?;
                self.apply_entry(best.map_or_else(Entry::default, |(_, entry)| entry));
            }
            Pending::Active => {
                let sources = [(forecast(&self.game), Entry::default())];
                let moves = self.decode(&sources, &answers[0])?;
                let choices = shortlist(&self.game, moves, self.tuning);
                if cfg!(feature = "entry-preview")
                    || choices.is_empty()
                    || choices.iter().any(|c| {
                        c.after.ending.is_some() || super::can_preview_finish(&c.after, self.tuning)
                    })
                {
                    self.apply_active(&super::choose_move(choices, self.tuning));
                } else {
                    let previews = choices
                        .into_iter()
                        .map(|choice| {
                            let preview = spawn(&choice.after, Entry::default());
                            if let Some(game) = &preview {
                                self.queries.push(single_query(game));
                            }
                            (choice, preview)
                        })
                        .collect();
                    self.pending = Pending::Preview(previews);
                    if !self.queries.is_empty() {
                        return Ok(());
                    }
                    // Every forecast has ended or topped out. Rank the remaining
                    // choices with the same penalty as the synchronous planner.
                    return self.advance(&[]);
                }
            }
            Pending::Preview(choices) => {
                let mut replies = answers.iter();
                let mut best = None;
                for (choice, preview) in choices {
                    let score = if let Some(preview) = preview {
                        let mut future = None;
                        visit_values(
                            &choice.after,
                            &[(preview, Entry::default())],
                            replies.next().unwrap(),
                            self.tuning,
                            &mut self.fallbacks,
                            |score, _| {
                                future = Some(future.map_or(score, |value: i64| value.max(score)))
                            },
                        )?;
                        future.map_or(-500_000, |value| 2 * choice.value + 3 * value)
                    } else {
                        -500_000 + choice.value
                    };
                    if best.as_ref().is_none_or(|(value, _)| score > *value) {
                        best = Some((score, choice.inputs));
                    }
                }
                if let Some((_, inputs)) = best {
                    self.apply_active(&inputs);
                }
            }
        }
        self.prepare();
        Ok(())
    }

    fn decode(
        &mut self,
        spawns: &[(Game<'static>, Entry)],
        answer: &Answer,
    ) -> Result<Vec<Landing>, &'static str> {
        if answer[0] == compact20g::OVERFLOW {
            return Ok(reference_landings(spawns, &mut self.fallbacks));
        }
        materialize(spawns, answer)
    }

    fn apply_entry(&mut self, entry: Entry) {
        while matches!(
            self.game.state,
            State::EntryDelay(_) | State::EntryEnd | State::Spawn
        ) {
            self.step(entry.input(self.game.state));
        }
    }

    fn apply_active(&mut self, inputs: &[Input]) {
        for &input in inputs {
            self.step(input);
        }
        while matches!(self.game.state, State::Active { .. }) {
            self.step(Input::Down);
        }
    }

    fn step(&mut self, input: Input) {
        self.digest = (self.digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
        self.game.step(input).unwrap();
    }

    fn prepare(&mut self) {
        loop {
            if finished(&self.game) {
                self.pending = Pending::Done;
                return;
            }
            if self.game.mode.gravity(self.game.level) != crate::ONE_ROW * 20 {
                let input = self.cpu.input(&self.game);
                self.step(input);
                continue;
            }
            match self.game.state {
                State::EntryDelay(crate::ENTRY_DELAY) => {
                    let spawns: Vec<_> = entry_spawns(&self.game).collect();
                    if spawns.is_empty() {
                        self.apply_entry(Entry::default());
                        continue;
                    }
                    let roots: Vec<_> = spawns
                        .iter()
                        .map(|(game, _)| query_input(game).unwrap())
                        .collect();
                    self.queries.push(compact20g::batch_query(&roots));
                    self.pending = Pending::Entry(spawns);
                    return;
                }
                State::Active { .. } => {
                    self.queries.push(single_query(&self.game));
                    self.pending = Pending::Active;
                    return;
                }
                _ => self.step(Input::Neutral),
            }
        }
    }
}

fn single_query(game: &Game<'_>) -> Query {
    compact20g::batch_query(&[query_input(game).unwrap()])
}

fn reference_landings(spawns: &[(Game<'static>, Entry)], fallbacks: &mut u32) -> Vec<Landing> {
    *fallbacks += 1;
    landings(
        spawns.iter().map(|(game, entry)| (forecast(game), *entry)),
        10,
        false,
    )
}

fn visit_values(
    origin: &Game<'_>,
    spawns: &[(Game<'static>, Entry)],
    answer: &Answer,
    tuning: RaceTuning,
    fallbacks: &mut u32,
    mut visit: impl FnMut(i64, Entry),
) -> Result<(), &'static str> {
    if answer[0] == compact20g::OVERFLOW {
        for mut landing in reference_landings(spawns, fallbacks) {
            visit(
                evaluate_state(origin, &mut landing.state, tuning),
                landing.entry,
            );
        }
        return Ok(());
    }
    for index in 0..landing_count(answer)? {
        let (source, word) = compact20g::landing(answer, index);
        let (spawn, entry) = spawns
            .get(source)
            .ok_or("landing references an unknown spawn")?;
        let mut state = landing_state(spawn, word).ok_or("inactive landing source")?;
        visit(evaluate_state(origin, &mut state, tuning), *entry);
    }
    Ok(())
}

fn landing_count(answer: &Answer) -> Result<usize, &'static str> {
    let count = answer[0] as usize;
    (count < compact20g::OUTPUT_WORDS)
        .then_some(count)
        .ok_or("invalid landing count")
}

fn materialize(
    spawns: &[(Game<'static>, Entry)],
    answer: &Answer,
) -> Result<Vec<Landing>, &'static str> {
    (0..landing_count(answer)?)
        .map(|index| {
            let (source, word, path) = compact20g::path(answer, index);
            let (spawn, entry) = spawns
                .get(source)
                .ok_or("landing references an unknown spawn")?;
            let state = landing_state(spawn, word).ok_or("inactive landing source")?;
            let frames = word >> 16;
            let inputs = path[..frames as usize].iter().copied().map(Input).collect();
            Ok(Landing {
                state,
                inputs,
                entry: *entry,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_master_finishes_with_the_visible_i() {
        use crate::{ENTRY_DELAY, FULL_ROW, GM_CHECKPOINTS, HEIGHT, Piece, PieceStream};

        let tuning = RaceTuning::for_mode(Mode::Master);
        let position = || {
            let mut before = Game::seeded(Mode::Master, 0);
            before.state = State::EntryDelay(ENTRY_DELAY);
            before.level = 997;
            before.score = GM_CHECKPOINTS[2].1;
            before.gm_checks = 3;
            before.field.rows[HEIGHT - 1] = FULL_ROW ^ (0b1111 << 2);
            before.upcoming = PieceStream::preview_only(Some(Piece::O));
            let mut active = spawn(&before, Entry::default()).unwrap();
            active.upcoming = PieceStream::scripted(&[Piece::I, Piece::T, Piece::L, Piece::Z]);
            active
        };
        let mut run = RaceRun::new(Mode::Master, 0, tuning);
        run.game = position();
        let actual = complete(run);
        let mut game = position();
        let mut bot = Bot::new(Evaluation::Race(tuning));
        let mut digest = OFFSET;
        while !finished(&game) {
            let input = bot.input(&game);
            digest = (digest ^ u64::from(input.bits())).wrapping_mul(PRIME);
            game.step(input).unwrap();
        }
        assert_eq!(game.grade, Grade::GM);
        assert_eq!(actual, result(&game, 0, digest));
    }

    #[test]
    fn batched_race_replays_the_reference_inputs() {
        for (mode, seed) in [
            (Mode::TwentyG, 16152),
            (Mode::TwentyG, 36598),
            (Mode::Master, 39745),
        ] {
            let tuning = RaceTuning::for_mode(mode);
            assert_eq!(
                complete(RaceRun::new(mode, seed, tuning)),
                race_reference(mode, seed, tuning)
            );
        }
    }

    fn complete(mut run: RaceRun) -> RaceResult {
        while run.result().is_none() {
            let answers: Vec<_> = run
                .queries()
                .iter()
                .map(|query| {
                    let mut answer = [0; compact20g::BATCH_OUTPUT_WORDS];
                    compact20g::search_batch(query, &mut answer);
                    answer
                })
                .collect();
            run.advance(&answers).unwrap();
        }
        run.result().unwrap()
    }
}
