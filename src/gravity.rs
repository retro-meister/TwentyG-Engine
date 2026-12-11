/// Solo game modes. The 20G code overrides the normal level-based gravity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Master,
    TwentyG,
}

pub(crate) const ONE_ROW: u16 = 256;

impl Mode {
    /// Downward speed in units of 1/256 row per update.
    pub(crate) fn gravity(self, level: u16) -> u16 {
        if self == Self::TwentyG {
            return 20 * ONE_ROW;
        }
        match level {
            0..=29 => 4,
            30..=34 => 6,
            35..=39 => 8,
            40..=49 => 10,
            50..=59 => 12,
            60..=69 => 16,
            70..=79 => 32,
            80..=89 => 48,
            90..=99 => 64,
            100..=119 => 80,
            120..=139 => 96,
            140..=159 => 112,
            160..=169 => 128,
            170..=199 => 144,
            200..=219 => 4,
            220..=229 => 32,
            230..=232 => 64,
            233..=235 => 96,
            236..=238 => 128,
            239..=242 => 160,
            243..=246 => 192,
            247..=250 => 224,
            251..=299 => ONE_ROW,
            300..=329 => 2 * ONE_ROW,
            330..=359 | 450..=499 => 3 * ONE_ROW,
            360..=399 | 420..=449 => 4 * ONE_ROW,
            400..=419 => 5 * ONE_ROW,
            _ => 20 * ONE_ROW,
        }
    }
}
