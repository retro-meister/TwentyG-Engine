//! Frame-by-frame rules for solo TGM1 Master and 20G play.

mod ending;
mod gravity;
mod piece;
pub mod policy;
mod randomizer;
mod shape_masks;

#[cfg(test)]
mod scoring_tests;
#[cfg(test)]
mod view_tests;

use std::ops::BitOr;

pub use ending::Ending;
use ending::{EndingClock, EndingTick};
pub use gravity::Mode;
use gravity::ONE_ROW;
use piece::FallingPiece;
pub use piece::Piece;
use randomizer::{PieceStream, Randomizer};

pub const WIDTH: usize = 10;
pub const HEIGHT: usize = 20;
/// Left edge of a newly spawned piece's 4×4 box.
pub const SPAWN_COLUMN: i8 = 3;

const FULL_ROW: u16 = (1 << WIDTH) - 1;
const LOCK_DELAY: u8 = 30;
const LOCK_FLASH: u8 = 4;
const CLEAR_DELAY: u8 = 40;
const ENTRY_DELAY: u8 = 25;
const DAS_DELAY: u8 = 14;
const GRADE_SCORES: [u32; 17] = [
    400, 800, 1400, 2000, 3500, 5500, 8000, 12_000, 16_000, 22_000, 30_000, 40_000, 52_000, 66_000,
    82_000, 100_000, 120_000,
];
const GM_CHECKPOINTS: [(u16, u32, u32); 3] = [
    (300, 12_000, 15_300),
    (500, 40_000, 27_000),
    (999, 126_000, 48_599),
];

pub type Board = [u16; HEIGHT];
/// Zero-based column and row, with negative rows above the visible board.
pub type Cell = [i8; 2];

/// Buttons held during an update. Combine buttons with `|`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Input(u8);

#[allow(non_upper_case_globals)]
impl Input {
    pub const Neutral: Self = Self(0);
    pub const Down: Self = Self(1 << 0);
    pub const Left: Self = Self(1 << 1);
    pub const Right: Self = Self(1 << 2);
    pub const Up: Self = Self(1 << 3);
    pub const A: Self = Self(1 << 4);
    pub const B: Self = Self(1 << 5);
    pub const C: Self = Self(1 << 6);
    pub const Start: Self = Self(1 << 7);

    const DIRECTIONS: u8 = Self::Down.0 | Self::Left.0 | Self::Right.0 | Self::Up.0;

    /// Return the engine's held-button mask for replay export.
    pub fn bits(self) -> u8 {
        self.0
    }

    fn has(self, button: Self) -> bool {
        self.0 & button.0 != 0
    }

    fn pressed_since(self, previous: Self) -> Self {
        Self(self.0 & !previous.0)
    }

    fn soft_drop(self) -> bool {
        self.0 & Self::DIRECTIONS == Self::Down.0
    }
}

impl BitOr for Input {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    Active,
    Locking,
    Clear,
    Entry,
    /// The credits are still scrolling after a top-out.
    Credits,
    Finished,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepError {
    PieceStreamExhausted,
    Finished,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct Grade(u8);

impl Grade {
    pub const GM: Self = Self(18);

    pub fn label(self) -> &'static str {
        const LABELS: [&str; 19] = [
            "9", "8", "7", "6", "5", "4", "3", "2", "1", "S1", "S2", "S3", "S4", "S5", "S6", "S7",
            "S8", "S9", "GM",
        ];
        LABELS[usize::from(self.0)]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivePiece {
    pub number: u16,
    pub kind: Piece,
    pub cells: [Cell; 4],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Observation {
    pub board_rows: Board,
    pub active: Option<ActivePiece>,
    pub next: Option<Piece>,
    pub phase: Phase,
    pub level: u16,
    pub clock_frames: u32,
    pub score: u32,
    pub grade: Grade,
}

#[derive(Clone, Copy)]
enum State {
    Active { piece: FallingPiece, remaining: u8 },
    Locking { piece: FallingPiece, remaining: u8 },
    Clearing { rows: u32, remaining: u8 },
    EntryDelay(u8),
    EntryEnd,
    Spawn,
    CreditsTopOut(Option<FallingPiece>),
    Finished,
}

#[derive(Clone, Default)]
struct Field {
    rows: Board,
    hidden: u16,
    #[cfg(feature = "gui")]
    pieces: [[Option<Piece>; WIDTH]; HEIGHT],
    #[cfg(feature = "gui")]
    hidden_pieces: [Option<Piece>; WIDTH],
}

impl Field {
    fn occupied(&self, x: i8, y: i8) -> bool {
        if y < -1 {
            return false;
        }
        if !(0..WIDTH as i8).contains(&x) || y >= HEIGHT as i8 {
            return true;
        }
        let row = if y == -1 {
            self.hidden
        } else {
            self.rows[y as usize]
        };
        row & (1 << x) != 0
    }

    fn fits(&self, piece: FallingPiece) -> bool {
        piece.cells().iter().all(|&[x, y]| !self.occupied(x, y))
    }

    fn rotate(&self, piece: FallingPiece, turn: u8) -> FallingPiece {
        let rotated = piece.rotated(turn);
        // ARS chooses whether kicks are allowed using the first blocked cell
        // in row order. Only the two wall columns participate in this scan.
        let blocked = rotated
            .kind
            .offsets(rotated.rotation)
            .into_iter()
            .find(|&[col, row]| {
                let x = rotated.x + col;
                (-1..=WIDTH as i8).contains(&x) && self.occupied(x, rotated.y + row)
            });
        match blocked {
            None => rotated,
            Some(_) if piece.kind == Piece::I => piece,
            Some([1, _]) => piece,
            Some(_) => [1, -1]
                .into_iter()
                .map(|dx| FallingPiece {
                    x: rotated.x + dx,
                    ..rotated
                })
                .find(|&kicked| self.fits(kicked))
                .unwrap_or(piece),
        }
    }

    fn drop(&self, mut piece: FallingPiece, rows: u8) -> FallingPiece {
        for _ in 0..rows {
            let below = FallingPiece {
                y: piece.y + 1,
                ..piece
            };
            if !self.fits(below) {
                break;
            }
            piece = below;
        }
        piece
    }

    fn place(&mut self, piece: FallingPiece) {
        for [x, y] in piece.cells() {
            if !(0..WIDTH as i8).contains(&x) {
                continue;
            }
            match y {
                -1 => {
                    self.hidden |= 1 << x;
                    #[cfg(feature = "gui")]
                    {
                        self.hidden_pieces[x as usize] = Some(piece.kind);
                    }
                }
                0..=19 => {
                    self.rows[y as usize] |= 1 << x;
                    #[cfg(feature = "gui")]
                    {
                        self.pieces[y as usize][x as usize] = Some(piece.kind);
                    }
                }
                _ => {}
            }
        }
    }

    fn lock(&mut self, piece: FallingPiece) -> u32 {
        self.place(piece);
        let mut cleared = 0;
        for (row, cells) in self.rows.iter_mut().enumerate() {
            if *cells == FULL_ROW {
                *cells = 0;
                #[cfg(feature = "gui")]
                self.pieces[row].fill(None);
                cleared |= 1 << row;
            }
        }
        cleared
    }

    fn collapse(&mut self, cleared: u32) {
        let mut write = HEIGHT;
        for read in (0..HEIGHT).rev() {
            if cleared & (1 << read) == 0 {
                write -= 1;
                self.rows[write] = self.rows[read];
                #[cfg(feature = "gui")]
                {
                    self.pieces[write] = self.pieces[read];
                }
            }
        }
        for row in &mut self.rows[..write] {
            *row = 0;
        }
        self.rows[write - 1] = std::mem::take(&mut self.hidden);
        #[cfg(feature = "gui")]
        {
            self.pieces[..write].fill([None; WIDTH]);
            self.pieces[write - 1] = std::mem::take(&mut self.hidden_pieces);
        }
    }
}

pub struct Game<'a> {
    mode: Mode,
    field: Field,
    upcoming: PieceStream<'a>,
    state: State,
    piece_count: u16,
    previous_input: Input,
    das: u8,
    fall_fraction: u8,
    soft_drop_frames: u8,
    level: u16,
    clock_frames: u32,
    score: u32,
    combo: u32,
    grade: Grade,
    gm_checks: u8,
    ending: Option<EndingClock>,
}

impl Game<'static> {
    /// Start at the first spawn from a captured or chosen 16-bit game seed.
    /// The seed and the generator state are private to the game.
    pub fn seeded_20g(seed: u16) -> Self {
        Self::seeded(Mode::TwentyG, seed)
    }

    /// Start at the first spawn, with the specified buttons held on that update.
    pub fn seeded_20g_with_input(seed: u16, input: Input) -> Self {
        Self::seeded_with_input(Mode::TwentyG, seed, input)
    }

    /// Start the selected mode at the first spawn with neutral buttons.
    pub fn seeded(mode: Mode, seed: u16) -> Self {
        Self::seeded_with_input(mode, seed, Input::Neutral)
    }

    /// Start at the first spawn with the specified buttons held on that update.
    pub fn seeded_with_input(mode: Mode, seed: u16, input: Input) -> Self {
        let (first, mut rng) = Randomizer::new(seed);
        let preview = rng.next();
        Self::first_spawn(mode, first, PieceStream::seeded(preview, rng), 2, input)
    }
}

impl<'a> Game<'a> {
    /// Start 20G at the first spawn with a supplied piece sequence.
    pub fn at_first_spawn(first: Piece, upcoming: &'a [Piece], clock_frames: u32) -> Self {
        Self::scripted(Mode::TwentyG, first, upcoming, clock_frames)
    }

    /// Start the selected mode with a supplied piece sequence. The upcoming
    /// slice begins with the piece shown in the preview.
    pub fn scripted(mode: Mode, first: Piece, upcoming: &'a [Piece], clock_frames: u32) -> Self {
        Self::first_spawn(
            mode,
            first,
            PieceStream::scripted(upcoming),
            clock_frames,
            Input::Neutral,
        )
    }

    fn first_spawn(
        mode: Mode,
        first: Piece,
        upcoming: PieceStream<'a>,
        clock_frames: u32,
        input: Input,
    ) -> Self {
        let field = Field::default();
        let state = Self::spawn(&field, first, input, mode.gravity(0), false);
        Self {
            mode,
            field,
            upcoming,
            state,
            piece_count: 1,
            previous_input: input,
            das: 0,
            fall_fraction: 0,
            soft_drop_frames: 0,
            level: 0,
            clock_frames,
            score: 0,
            combo: 1,
            grade: Grade::default(),
            gm_checks: 0,
            ending: None,
        }
    }

    /// Apply held buttons for one game update. An error leaves the state unchanged.
    pub fn step(&mut self, input: Input) -> Result<(), StepError> {
        // Stage the ending tick so a missing piece in a scripted run leaves
        // both the playfield and credits at the same point for the caller.
        let mut ending = self.ending;
        if let Some(clock) = ending.as_mut() {
            if matches!(self.state, State::Finished) {
                return Err(StepError::Finished);
            }
            match clock.advance(input.has(Input::Start)) {
                EndingTick::Play => {}
                EndingTick::Wait => {
                    self.ending = ending;
                    self.previous_input = input;
                    return Ok(());
                }
                EndingTick::Finish => {
                    if let State::Active { piece, .. }
                    | State::Locking { piece, .. }
                    | State::CreditsTopOut(Some(piece)) = self.state
                    {
                        self.field.place(piece);
                    }
                    self.ending = ending;
                    self.state = State::Finished;
                    self.previous_input = input;
                    return Ok(());
                }
            }
        }
        self.state = match self.state {
            State::Active { piece, remaining } => self.update_active(piece, remaining, input),
            State::Locking {
                piece,
                remaining: 1,
            } => self.commit(piece),
            State::Locking { piece, remaining } => State::Locking {
                piece,
                remaining: remaining - 1,
            },
            State::Clearing { rows, remaining: 0 } => {
                self.field.collapse(rows);
                self.das = 0;
                State::EntryDelay(ENTRY_DELAY)
            }
            State::Clearing { rows, remaining } => State::Clearing {
                rows,
                remaining: remaining - 1,
            },
            State::EntryDelay(remaining) => self.update_entry(remaining, input),
            State::EntryEnd => State::Spawn,
            State::Spawn => {
                let next = self
                    .upcoming
                    .take()
                    .ok_or(StepError::PieceStreamExhausted)?;
                self.piece_count += 1;
                self.fall_fraction = 0;
                self.soft_drop_frames = 0;
                Self::spawn(
                    &self.field,
                    next,
                    input,
                    self.mode.gravity(self.level),
                    matches!(ending, Some(EndingClock::Credits(_))),
                )
            }
            State::CreditsTopOut(piece) => {
                if let Some(piece) = piece {
                    self.field.place(piece);
                }
                State::CreditsTopOut(None)
            }
            State::Finished => return Err(StepError::Finished),
        };
        if ending.is_some() {
            self.ending = ending;
        }
        self.previous_input = input;
        if self.ending.is_none() && !matches!(self.state, State::Finished) {
            self.clock_frames += 1;
        }
        Ok(())
    }

    fn spawn(field: &Field, kind: Piece, input: Input, gravity: u16, credits: bool) -> State {
        let mut piece = FallingPiece::new(kind);
        let turn = if input.has(Input::A | Input::C) {
            1
        } else if input.has(Input::B) {
            3
        } else {
            0
        };
        let rotated = piece.rotated(turn);
        if field.fits(rotated) {
            piece = rotated;
        }
        if !field.fits(piece) {
            return if credits {
                State::CreditsTopOut(Some(piece))
            } else {
                State::Finished
            };
        }
        State::Active {
            // The spawn update drops at whole-row speeds only.
            piece: field.drop(piece, (gravity / ONE_ROW) as u8),
            remaining: LOCK_DELAY,
        }
    }

    fn update_active(&mut self, mut piece: FallingPiece, mut remaining: u8, input: Input) -> State {
        let pressed = input.pressed_since(self.previous_input);
        let mut dx = 0;
        for (button, direction) in [(Input::Right, 1), (Input::Left, -1)] {
            if input.has(button) {
                if pressed.has(button) {
                    self.das = 0;
                    dx = direction;
                } else if self.das == DAS_DELAY {
                    dx = direction;
                } else {
                    self.das += 1;
                }
            }
        }
        if pressed.has(Input::A | Input::C) {
            piece = self.field.rotate(piece, 1);
        }
        if pressed.has(Input::B) {
            piece = self.field.rotate(piece, 3);
        }
        let shifted = FallingPiece {
            x: piece.x + dx,
            ..piece
        };
        if dx != 0 && self.field.fits(shifted) {
            piece = shifted;
        }
        let soft_drop = input.soft_drop();
        let gravity = self.mode.gravity(self.level);
        let rate = if soft_drop {
            self.soft_drop_frames = self.soft_drop_frames.wrapping_add(1);
            gravity.max(ONE_ROW)
        } else {
            gravity
        };
        let dropped = self.apply_gravity(piece, rate);
        if dropped.y != piece.y {
            remaining = LOCK_DELAY;
        }
        if !self.field.fits(FallingPiece {
            y: dropped.y + 1,
            ..dropped
        }) {
            self.fall_fraction = 0;
            remaining -= 1;
            if soft_drop {
                remaining = 0;
            }
        }
        if remaining == 0 {
            State::Locking {
                piece: dropped,
                remaining: LOCK_FLASH,
            }
        } else {
            State::Active {
                piece: dropped,
                remaining,
            }
        }
    }

    fn apply_gravity(&mut self, piece: FallingPiece, rate: u16) -> FallingPiece {
        if rate >= ONE_ROW {
            // Integer speeds preserve the fractional offset until ground contact.
            return if self.field.fits(piece) {
                self.field.drop(piece, (rate / ONE_ROW) as u8)
            } else {
                piece
            };
        }

        // All TGM1 rates are exact multiples of 1/256 row. Adding the
        // remainder makes, for example, 64 updates at 1/64G fall one row.
        let distance = u16::from(self.fall_fraction) + rate;
        let candidate = FallingPiece {
            y: piece.y + (distance / ONE_ROW) as i8,
            ..piece
        };
        if self.field.fits(candidate) {
            self.fall_fraction = (distance % ONE_ROW) as u8;
            candidate
        } else {
            piece
        }
    }

    fn update_entry(&mut self, remaining: u8, input: Input) -> State {
        // Horizontal charge counts during entry, and follows the piece into play.
        if input.has(Input::Left | Input::Right) {
            self.das = (self.das + 1).min(DAS_DELAY);
        } else {
            self.das = 0;
        }
        if remaining != 1 {
            return State::EntryDelay(remaining - 1);
        }
        if self.level < 998 && self.level % 100 != 99 {
            self.level += 1;
        }
        State::EntryEnd
    }

    fn commit(&mut self, piece: FallingPiece) -> State {
        let rows = self.field.lock(piece);
        if rows == 0 {
            if self.ending.is_none() {
                self.combo = 1;
            }
            return State::EntryDelay(ENTRY_DELAY);
        }
        let clearing = State::Clearing {
            rows,
            remaining: CLEAR_DELAY,
        };
        if self.ending.is_some() {
            return clearing;
        }

        let lines = rows.count_ones();
        let previous = self.level;
        self.level += lines as u16;
        self.combo += 2 * (lines - 1);
        let bravo = if self.field.rows.iter().all(|&row| row == 0) {
            4
        } else {
            1
        };
        self.score += (u32::from(self.level).div_ceil(4) + u32::from(self.soft_drop_frames))
            * lines
            * self.combo
            * bravo;
        self.grade = Grade(GRADE_SCORES.partition_point(|&score| self.score >= score) as u8);

        for (index, &(level, score, time)) in GM_CHECKPOINTS[..2].iter().enumerate() {
            if previous < level
                && self.level >= level
                && self.score >= score
                && self.clock_frames <= time
            {
                self.gm_checks |= 1 << index;
            }
        }
        let (final_level, final_score, final_time) = GM_CHECKPOINTS[2];
        if self.level >= final_level {
            self.level = final_level;
            if self.score >= final_score && self.clock_frames <= final_time && self.gm_checks == 3 {
                self.grade = Grade::GM;
            }
            self.ending = Some(EndingClock::new(self.grade == Grade::GM));
        }
        clearing
    }

    /// The ending triggered by the level-999 clear, if reached.
    pub fn ending(&self) -> Option<Ending> {
        self.ending.map(EndingClock::observe)
    }

    /// Whether the GM requirements were met when crossing levels 300 and 500.
    pub fn gm_checkpoints(&self) -> [bool; 2] {
        [self.gm_checks & 1 != 0, self.gm_checks & 2 != 0]
    }

    /// The default landing guide, visible below level 100 while the piece can
    /// still fall straight down.
    pub fn landing_preview(&self) -> Option<[Cell; 4]> {
        if self.level >= 100 {
            return None;
        }
        let State::Active { piece, .. } = self.state else {
            return None;
        };
        let landing = self.field.drop(piece, HEIGHT as u8);
        (landing.y > piece.y).then(|| landing.cells())
    }

    /// Piece kind at each visible locked cell. Available when built with the GUI.
    #[cfg(feature = "gui")]
    pub fn locked_pieces(&self) -> &[[Option<Piece>; WIDTH]; HEIGHT] {
        &self.field.pieces
    }

    pub fn observe(&self) -> Observation {
        let (phase, piece) = match self.state {
            State::Active { piece, .. } => (Phase::Active, Some(piece)),
            State::Locking { piece, .. } => (Phase::Locking, Some(piece)),
            State::Clearing { .. } => (Phase::Clear, None),
            State::EntryDelay(_) | State::EntryEnd | State::Spawn => (Phase::Entry, None),
            State::CreditsTopOut(_) => (Phase::Credits, None),
            State::Finished => (Phase::Finished, None),
        };
        Observation {
            board_rows: self.field.rows,
            active: piece.map(|piece| ActivePiece {
                number: self.piece_count,
                kind: piece.kind,
                cells: piece.cells(),
            }),
            next: if matches!(phase, Phase::Credits | Phase::Finished) {
                None
            } else {
                self.upcoming.peek()
            },
            phase,
            level: self.level,
            clock_frames: self.clock_frames,
            score: self.score,
            grade: self.grade,
        }
    }
}
