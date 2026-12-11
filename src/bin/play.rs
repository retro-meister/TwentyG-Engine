use std::time::{SystemTime, UNIX_EPOCH};

use macroquad::prelude::*;
use twentyg_engine::bot::Bot;
use twentyg_engine::{Game, Input, Mode, Phase};

#[path = "play/seed.rs"]
mod seed;
use seed::{Options, SeedChoice, SeedEditor};

const FRAME_SECONDS: f64 = 1.0 / 59.826_097_856_5;
#[path = "play/render.rs"]
mod render;
use render::{BACKGROUND, Canvas, STAGE, draw};
const BOT_SPEEDS: [f64; 9] = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
const REAL_TIME: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Screen {
    Ready,
    Playing,
    Paused,
    Finished,
}

#[derive(Clone, Copy)]
enum Action {
    TogglePlay,
    Restart,
    Select(Mode),
    SetSeed(u16),
    Randomize,
}

struct Session {
    mode: Mode,
    game: Game<'static>,
    screen: Screen,
    elapsed: f64,
    pending: Input,
    bot: Option<BotPlayback>,
    seed: u16,
    seed_choice: SeedChoice,
    seed_editor: SeedEditor,
}

struct BotPlayback {
    speed: usize,
    dragging: bool,
    controller: Bot,
}

impl Session {
    fn new(mode: Mode, bot_speed: Option<usize>, seed_choice: SeedChoice) -> Self {
        let seed = seed_choice.draw();
        Self {
            mode,
            game: Game::seeded(mode, seed),
            screen: Screen::Ready,
            elapsed: 0.0,
            pending: Input::Neutral,
            bot: bot_speed.map(|speed| BotPlayback {
                speed,
                dragging: false,
                controller: Bot::default(),
            }),
            seed,
            seed_choice,
            seed_editor: SeedEditor::new(seed),
        }
    }

    fn reset(&mut self, seed: u16) {
        self.seed = seed;
        self.seed_editor = SeedEditor::new(seed);
        self.game = Game::seeded(self.mode, seed);
        self.screen = Screen::Ready;
        if let Some(bot) = &mut self.bot {
            bot.dragging = false;
            bot.controller = Bot::default();
        }
    }

    fn act(&mut self, action: Action) {
        match action {
            Action::TogglePlay => {
                self.screen = match self.screen {
                    Screen::Ready | Screen::Paused => Screen::Playing,
                    Screen::Playing => Screen::Paused,
                    Screen::Finished => {
                        self.reset(self.seed_choice.draw());
                        Screen::Playing
                    }
                };
            }
            Action::Restart => {
                self.reset(self.seed_choice.draw());
                self.screen = Screen::Playing;
            }
            Action::Select(mode) if mode != self.mode => {
                self.mode = mode;
                self.reset(self.seed);
            }
            Action::Select(_) => return,
            Action::SetSeed(seed) => {
                self.seed_choice = SeedChoice::Fixed(seed);
                self.reset(seed);
            }
            Action::Randomize => {
                self.seed_choice = SeedChoice::Random;
                self.reset(self.seed_choice.draw());
            }
        }
        self.elapsed = 0.0;
        self.pending = Input::Neutral;
    }

    fn advance(&mut self, seconds: f64, held: Input, pressed: Input) {
        if self.screen != Screen::Playing {
            return;
        }
        // Keep short taps until the next game tick on high-refresh displays.
        self.pending = self.pending | pressed;
        // Avoid advancing through a long burst of stale input after a stall.
        let rate = self.bot.as_ref().map_or(1.0, |bot| BOT_SPEEDS[bot.speed]);
        self.elapsed += seconds.min(0.1) * rate;
        while self.elapsed >= FRAME_SECONDS {
            let human_input = held | self.pending;
            let input = self.bot.as_mut().map_or(human_input, |bot| {
                let skip = if is_key_down(KeyCode::Space) {
                    Input::Start
                } else {
                    Input::Neutral
                };
                bot.controller.input(&self.game) | skip
            });
            self.game
                .step(input)
                .expect("a running seeded game can advance");
            self.elapsed -= FRAME_SECONDS;
            self.pending = Input::Neutral;
            let observed = self.game.observe();
            if observed.phase == Phase::Finished {
                self.screen = Screen::Finished;
                if self.bot.is_some() {
                    println!(
                        "Bot finished at level {}, grade {}, score {}, after {} game frames",
                        observed.level,
                        observed.grade.label(),
                        observed.score,
                        observed.clock_frames
                    );
                }
                break;
            }
        }
    }
}

fn game_buttons(check: fn(KeyCode) -> bool) -> Input {
    let mut buttons = Input::Neutral;
    for (key, button) in [
        (KeyCode::Left, Input::Left),
        (KeyCode::Right, Input::Right),
        (KeyCode::Down, Input::Down),
        (KeyCode::Z, Input::A),
        (KeyCode::X, Input::B),
        (KeyCode::Space, Input::Start),
    ] {
        if check(key) {
            buttons = buttons | button;
        }
    }
    buttons
}

fn window() -> Conf {
    Conf {
        window_title: "TwentyG".to_string(),
        window_width: STAGE.x as i32,
        window_height: STAGE.y as i32,
        high_dpi: true,
        platform: miniquad::conf::Platform {
            apple_gfx_api: miniquad::conf::AppleGfxApi::Metal,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[macroquad::main(window)]
async fn main() {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    rand::srand(seed.as_nanos() as u64);

    let options = Options::parse(std::env::args().skip(1)).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    let mut session = Session::new(Mode::Master, options.bot.then_some(REAL_TIME), options.seed);
    if options.bot {
        session.act(Action::TogglePlay);
    }
    let mut last_frame = get_time();
    loop {
        let now = get_time();
        let keyboard_action = if session.seed_editor.focused {
            session.seed_editor.read_input();
            if is_key_pressed(KeyCode::Escape) {
                session.seed_editor = SeedEditor::new(session.seed);
                None
            } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
                session.seed_editor.value().map(Action::SetSeed)
            } else {
                None
            }
        } else if is_key_pressed(KeyCode::R) {
            Some(Action::Restart)
        } else if is_key_pressed(KeyCode::Enter)
            || ((is_key_pressed(KeyCode::P) || is_key_pressed(KeyCode::Escape))
                && matches!(session.screen, Screen::Playing | Screen::Paused))
        {
            Some(Action::TogglePlay)
        } else {
            None
        };

        if let Some(action) = keyboard_action {
            session.act(action);
        } else {
            session.advance(
                now - last_frame,
                game_buttons(is_key_down),
                game_buttons(is_key_pressed),
            );
        }
        last_frame = now;
        clear_background(BACKGROUND);
        if let Some(action) = draw(&Canvas::fit(), &mut session) {
            session.act(action);
        }
        next_frame().await;
    }
}
