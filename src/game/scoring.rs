use super::{CLEAR_DELAY, ENTRY_DELAY, EndingClock, FallingPiece, Game, Grade, State};
const GRADE_SCORES: [u32; 17] = [
    400, 800, 1400, 2000, 3500, 5500, 8000, 12_000, 16_000, 22_000, 30_000, 40_000, 52_000, 66_000,
    82_000, 100_000, 120_000,
];
pub(crate) const GM_CHECKPOINTS: [(u16, u32, u32); 3] = [
    (300, 12_000, 15_300),
    (500, 40_000, 27_000),
    (999, 126_000, 48_599),
];

impl Game<'_> {
    pub(super) fn commit(&mut self, piece: FallingPiece) -> State {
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
}
