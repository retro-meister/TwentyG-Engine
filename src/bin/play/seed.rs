use macroquad::prelude::*;

const DEMO_SEED: u16 = 11_317;
pub(super) const SEED_RANGE: &str = "Use a seed from 0 to 65535.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SeedChoice {
    Fixed(u16),
    Random,
}

impl SeedChoice {
    pub(super) fn draw(self) -> u16 {
        match self {
            Self::Fixed(seed) => seed,
            Self::Random => rand::gen_range(0_u32, 1 << 16) as u16,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Fixed(_) => "FIXED",
            Self::Random => "RANDOM",
        }
    }
}

fn parse_seed(value: &str) -> Result<u16, &'static str> {
    if !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(SEED_RANGE);
    }
    value.parse().map_err(|_| SEED_RANGE)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Options {
    pub(super) bot: bool,
    pub(super) seed: SeedChoice,
}

impl Options {
    pub(super) fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, &'static str> {
        let mut bot = false;
        let mut seed = None;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bot" if !bot => bot = true,
                "--random" if seed.is_none() => seed = Some(SeedChoice::Random),
                "--seed" if seed.is_none() => {
                    let value = args.next().ok_or(SEED_RANGE)?;
                    seed = Some(SeedChoice::Fixed(parse_seed(&value)?));
                }
                _ => return Err("Usage: play [--bot] [--seed NUMBER | --random]"),
            }
        }
        Ok(Self {
            bot,
            seed: seed.unwrap_or(if bot {
                SeedChoice::Fixed(DEMO_SEED)
            } else {
                SeedChoice::Random
            }),
        })
    }
}

pub(super) struct SeedEditor {
    pub(super) text: String,
    pub(super) focused: bool,
    pub(super) replace: bool,
    pub(super) invalid: bool,
}

impl SeedEditor {
    pub(super) fn new(seed: u16) -> Self {
        Self {
            text: seed.to_string(),
            focused: false,
            replace: false,
            invalid: false,
        }
    }

    pub(super) fn focus(&mut self) {
        self.focused = true;
        self.replace = true;
        self.invalid = false;
        while get_char_pressed().is_some() {}
    }

    pub(super) fn value(&mut self) -> Option<u16> {
        if self.invalid {
            return None;
        }
        let seed = parse_seed(&self.text).ok();
        self.invalid = seed.is_none();
        seed
    }

    pub(super) fn read_input(&mut self) {
        let command = [
            KeyCode::LeftSuper,
            KeyCode::RightSuper,
            KeyCode::LeftControl,
            KeyCode::RightControl,
        ]
        .into_iter()
        .any(is_key_down);
        if command && is_key_pressed(KeyCode::A) {
            self.replace = true;
        }
        if command
            && is_key_pressed(KeyCode::V)
            && let Some(text) = miniquad::window::clipboard_get()
        {
            if let Ok(seed) = parse_seed(text.trim()) {
                self.text = seed.to_string();
                self.replace = false;
                self.invalid = false;
            } else {
                self.invalid = true;
            }
        }
        if is_key_pressed(KeyCode::Backspace) || is_key_pressed(KeyCode::Delete) {
            if self.replace {
                self.text.clear();
                self.replace = false;
            } else {
                self.text.pop();
            }
            self.invalid = false;
        }
        while let Some(key) = get_char_pressed() {
            if !command && key.is_ascii_digit() {
                if self.replace {
                    self.text.clear();
                    self.replace = false;
                }
                if self.text.len() < 6 {
                    self.text.push(key);
                }
                self.invalid = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options, &'static str> {
        Options::parse(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn accepts_full_seed_range_and_keeps_bot_demo_as_default() {
        assert_eq!(
            parse(&["--bot"]).unwrap().seed,
            SeedChoice::Fixed(DEMO_SEED)
        );
        assert_eq!(parse(&["--seed", "0"]).unwrap().seed, SeedChoice::Fixed(0));
        assert_eq!(
            parse(&["--seed", "65535", "--bot"]).unwrap(),
            Options {
                bot: true,
                seed: SeedChoice::Fixed(65535)
            }
        );
        assert_eq!(
            parse(&["--bot", "--random"]).unwrap().seed,
            SeedChoice::Random
        );
    }

    #[test]
    fn rejects_invalid_or_conflicting_seed_choices() {
        for args in [
            vec!["--seed"],
            vec!["--seed", "-1"],
            vec!["--seed", "65536"],
            vec!["--seed", "wat"],
            vec!["--seed", "10", "--random"],
        ] {
            assert!(parse(&args).is_err());
        }
    }
}
