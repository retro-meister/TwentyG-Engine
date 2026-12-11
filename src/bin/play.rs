use std::time::{SystemTime, UNIX_EPOCH};

use macroquad::prelude::*;
use twentyg_engine::{
    Cell, Game, HEIGHT, Input, Mode, Observation, Phase, Piece, SPAWN_COLUMN, WIDTH,
};

const FRAME_SECONDS: f64 = 1.0 / 59.826_097_856_5;
const STAGE: Vec2 = vec2(720.0, 808.0);
const BLOCK: f32 = 28.0;
const BOARD: Rect = Rect::new(54.0, 166.0, BLOCK * WIDTH as f32, BLOCK * HEIGHT as f32);
const SIDE: f32 = 380.0;
const SIDE_WIDTH: f32 = 286.0;
const CONTROLS_Y: f32 = BOARD.y + 184.0;
const ACTION_Y: f32 = CONTROLS_Y + 182.0;

const BACKGROUND: Color = color_u8!(16, 21, 25, 255);
const PANEL: Color = color_u8!(23, 31, 36, 255);
const EDGE: Color = color_u8!(51, 67, 75, 255);
const WELL: Color = color_u8!(10, 15, 18, 255);
const GRID: Color = color_u8!(25, 35, 41, 255);
const TEXT: Color = color_u8!(236, 245, 244, 255);
const MUTED: Color = color_u8!(165, 186, 192, 255);
const ACCENT: Color = color_u8!(207, 250, 112, 255);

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
}

struct Session {
    mode: Mode,
    game: Game<'static>,
    screen: Screen,
    elapsed: f64,
    pending: Input,
}

impl Session {
    fn new(mode: Mode) -> Self {
        let seed = rand::gen_range(0_u32, 1 << 16) as u16;
        Self {
            mode,
            game: Game::seeded(mode, seed),
            screen: Screen::Ready,
            elapsed: 0.0,
            pending: Input::Neutral,
        }
    }

    fn act(&mut self, action: Action) {
        match action {
            Action::TogglePlay => {
                self.screen = match self.screen {
                    Screen::Ready | Screen::Paused => Screen::Playing,
                    Screen::Playing => Screen::Paused,
                    Screen::Finished => {
                        *self = Self::new(self.mode);
                        Screen::Playing
                    }
                };
            }
            Action::Restart => {
                *self = Self::new(self.mode);
                self.screen = Screen::Playing;
            }
            Action::Select(mode) if mode != self.mode => *self = Self::new(mode),
            Action::Select(_) => return,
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
        self.elapsed += seconds.min(0.1);
        while self.elapsed >= FRAME_SECONDS {
            self.game
                .step(held | self.pending)
                .expect("a running seeded game can advance");
            self.elapsed -= FRAME_SECONDS;
            self.pending = Input::Neutral;
            if self.game.observe().phase == Phase::Finished {
                self.screen = Screen::Finished;
                break;
            }
        }
    }
}

struct Canvas {
    origin: Vec2,
    scale: f32,
    pointer: Vec2,
}

impl Canvas {
    fn fit() -> Self {
        let size = vec2(screen_width(), screen_height());
        let scale = (size.x / STAGE.x).min(size.y / STAGE.y).max(0.001);
        let origin = (size - STAGE * scale) * 0.5;
        let (x, y) = mouse_position();
        Self {
            origin,
            scale,
            pointer: (vec2(x, y) - origin) / scale,
        }
    }

    fn rect(&self, rect: Rect, color: Color) {
        let position = self.origin + vec2(rect.x, rect.y) * self.scale;
        draw_rectangle(
            position.x,
            position.y,
            rect.w * self.scale,
            rect.h * self.scale,
            color,
        );
    }

    fn panel(&self, rect: Rect, color: Color) {
        self.rect(rect, EDGE);
        self.rect(
            Rect::new(rect.x + 1.0, rect.y + 1.0, rect.w - 2.0, rect.h - 2.0),
            color,
        );
    }

    fn outline(&self, rect: Rect, color: Color) {
        let position = self.origin + vec2(rect.x, rect.y) * self.scale;
        draw_rectangle_lines(
            position.x,
            position.y,
            rect.w * self.scale,
            rect.h * self.scale,
            2.0 * self.scale,
            color,
        );
    }

    fn text(&self, text: &str, x: f32, y: f32, size: u16, color: Color) {
        let position = self.origin + vec2(x, y) * self.scale;
        draw_text(
            text,
            position.x,
            position.y,
            f32::from(size) * self.scale,
            color,
        );
    }

    fn centered(&self, text: &str, x: f32, y: f32, size: u16, color: Color) {
        let pixels = (f32::from(size) * self.scale) as u16;
        let width = measure_text(text, None, pixels.max(1), 1.0).width / self.scale;
        self.text(text, x - width * 0.5, y, size, color);
    }

    fn button(&self, rect: Rect, label: &str, highlighted: bool) -> bool {
        let hovered = rect.contains(self.pointer);
        let (background, text) = if highlighted {
            (
                if hovered {
                    color_u8!(227, 255, 166, 255)
                } else {
                    ACCENT
                },
                WELL,
            )
        } else {
            (if hovered { EDGE } else { PANEL }, TEXT)
        };
        self.panel(rect, background);
        self.centered(
            label,
            rect.x + rect.w / 2.0,
            rect.y + rect.h / 2.0 + 6.0,
            20,
            text,
        );
        hovered && is_mouse_button_pressed(MouseButton::Left)
    }

    fn tile(&self, x: f32, y: f32, size: f32, color: Color) {
        self.rect(Rect::new(x + 1.0, y + 1.0, size - 2.0, size - 2.0), color);
        self.rect(
            Rect::new(x + 2.0, y + 2.0, size - 4.0, 2.0),
            Color::new(1.0, 1.0, 1.0, 0.24),
        );
        self.rect(
            Rect::new(x + 2.0, y + size - 4.0, size - 4.0, 3.0),
            Color::new(0.0, 0.0, 0.0, 0.22),
        );
    }
}

fn piece_color(piece: Piece) -> Color {
    match piece {
        Piece::I => color_u8!(96, 223, 241, 255),
        Piece::Z => color_u8!(241, 109, 127, 255),
        Piece::S => color_u8!(135, 219, 124, 255),
        Piece::J => color_u8!(118, 151, 245, 255),
        Piece::L => color_u8!(250, 166, 94, 255),
        Piece::O => color_u8!(245, 218, 105, 255),
        Piece::T => color_u8!(204, 150, 243, 255),
    }
}

fn board_cell([x, y]: Cell) -> Option<Vec2> {
    ((0..WIDTH as i8).contains(&x) && (0..HEIGHT as i8).contains(&y)).then(|| {
        vec2(
            BOARD.x + f32::from(x) * BLOCK,
            BOARD.y + f32::from(y) * BLOCK,
        )
    })
}

fn draw_board(canvas: &Canvas, game: &Game<'_>, observation: Observation) {
    canvas.panel(
        Rect::new(BOARD.x - 6.0, BOARD.y - 6.0, BOARD.w + 12.0, BOARD.h + 12.0),
        PANEL,
    );
    canvas.rect(BOARD, WELL);
    for (y, row) in game.locked_pieces().iter().enumerate() {
        for (x, piece) in row.iter().enumerate() {
            let left = BOARD.x + x as f32 * BLOCK;
            let top = BOARD.y + y as f32 * BLOCK;
            if let Some(piece) = piece {
                canvas.tile(left, top, BLOCK, piece_color(*piece));
            } else {
                canvas.rect(
                    Rect::new(left + 1.0, top + 1.0, BLOCK - 2.0, BLOCK - 2.0),
                    GRID,
                );
            }
        }
    }
    if let Some(piece) = observation.active {
        if let Some(landing) = game.landing_preview() {
            let mut outline = piece_color(piece.kind);
            outline.a = 0.55;
            for position in landing.into_iter().filter_map(board_cell) {
                canvas.outline(
                    Rect::new(position.x + 2.5, position.y + 2.5, BLOCK - 5.0, BLOCK - 5.0),
                    outline,
                );
            }
        }
        let color = if observation.phase == Phase::Locking {
            TEXT
        } else {
            piece_color(piece.kind)
        };
        for position in piece.cells.into_iter().filter_map(board_cell) {
            canvas.tile(position.x, position.y, BLOCK, color);
        }
    }
}

fn draw_playfield_hud(canvas: &Canvas, observation: Observation) {
    if let Some(piece) = observation.next {
        canvas.text("NEXT", BOARD.x, BOARD.y - 28.0, 18, MUTED);
        let top = BOARD.y - 3.0 * BLOCK - 14.0;
        for [x, y] in piece.spawn_offsets() {
            canvas.tile(
                BOARD.x + f32::from(SPAWN_COLUMN + x) * BLOCK,
                top + f32::from(y) * BLOCK,
                BLOCK,
                piece_color(piece),
            );
        }
    }
    let clock = observation.clock_frames;
    let time = format!(
        "{:02}:{:02}.{:02}",
        clock / 3600,
        clock / 60 % 60,
        clock % 60 * 5 / 3
    );
    canvas.centered(
        &time,
        BOARD.x + BOARD.w / 2.0,
        BOARD.y + BOARD.h + 44.0,
        32,
        TEXT,
    );
}

fn draw_sidebar(canvas: &Canvas, observation: Observation) {
    let stats_y = BOARD.y - 6.0;
    canvas.panel(Rect::new(SIDE, stats_y, SIDE_WIDTH, 174.0), PANEL);
    canvas.rect(
        Rect::new(SIDE + 20.0, stats_y + 86.0, SIDE_WIDTH - 40.0, 1.0),
        EDGE,
    );
    let stat_right = SIDE + 147.0;
    for (x, y, label, value, color) in [
        (
            SIDE + 20.0,
            stats_y + 30.0,
            "LEVEL",
            format!("{:03}", observation.level),
            TEXT,
        ),
        (
            stat_right,
            stats_y + 30.0,
            "GRADE",
            observation.grade.label().to_string(),
            ACCENT,
        ),
        (
            SIDE + 20.0,
            stats_y + 117.0,
            "SCORE",
            observation.score.to_string(),
            TEXT,
        ),
    ] {
        canvas.text(label, x, y, 17, MUTED);
        canvas.text(&value, x, y + 36.0, 30, color);
    }

    canvas.panel(Rect::new(SIDE, CONTROLS_Y, SIDE_WIDTH, 166.0), PANEL);
    canvas.text("CONTROLS", SIDE + 20.0, CONTROLS_Y + 29.0, 18, MUTED);
    for (index, (action, keys)) in [
        ("Move", "Left / Right"),
        ("Soft drop", "Down"),
        ("Rotate", "Z / X"),
        ("Pause", "P / Esc"),
    ]
    .into_iter()
    .enumerate()
    {
        let baseline = CONTROLS_Y + 57.0 + index as f32 * 28.0;
        canvas.text(action, SIDE + 20.0, baseline, 20, TEXT);
        canvas.centered(keys, SIDE + 223.0, baseline, 20, ACCENT);
    }
}

fn draw(canvas: &Canvas, session: &Session) -> Option<Action> {
    let observation = session.game.observe();
    canvas.tile(54.0, 48.0, 15.0, ACCENT);
    canvas.tile(54.0, 63.0, 15.0, ACCENT);
    canvas.tile(69.0, 63.0, 15.0, ACCENT);
    canvas.text("TwentyG", 98.0, 73.0, 44, TEXT);
    let selected = [Mode::Master, Mode::TwentyG]
        .into_iter()
        .zip(["Master", "20G"]);
    let mut action = None;
    for (index, (mode, label)) in selected.enumerate() {
        let rect = Rect::new(SIDE + index as f32 * 145.0, 42.0, 141.0, 44.0);
        if canvas.button(rect, label, session.mode == mode) {
            action = Some(Action::Select(mode));
        }
    }

    draw_board(canvas, &session.game, observation);
    draw_playfield_hud(canvas, observation);
    draw_sidebar(canvas, observation);

    if canvas.button(
        Rect::new(SIDE + 145.0, ACTION_Y, 141.0, 52.0),
        "Restart  ·  R",
        false,
    ) {
        action = Some(Action::Restart);
    }
    let (title, button) = match session.screen {
        Screen::Ready => ("", "Start"),
        Screen::Playing => ("", "Pause"),
        Screen::Paused => ("Paused", "Resume"),
        Screen::Finished if observation.level >= 999 => ("Level 999", "Play again"),
        Screen::Finished => ("Top-out", "Play again"),
    };
    if canvas.button(Rect::new(SIDE, ACTION_Y, 141.0, 52.0), button, true) {
        action = Some(Action::TogglePlay);
    }
    if session.screen != Screen::Playing {
        canvas.rect(BOARD, color_u8!(8, 14, 17, 188));
        let center_x = BOARD.x + BOARD.w / 2.0;
        let center_y = BOARD.y + BOARD.h / 2.0;
        if !title.is_empty() {
            canvas.centered(title, center_x, center_y - 35.0, 42, TEXT);
        }
        if canvas.button(
            Rect::new(center_x - 86.0, center_y - 8.0, 172.0, 48.0),
            button,
            true,
        ) {
            action = Some(Action::TogglePlay);
        }
        canvas.centered("Enter", center_x, center_y + 65.0, 18, MUTED);
    }
    action
}

fn game_buttons(check: fn(KeyCode) -> bool) -> Input {
    let mut buttons = Input::Neutral;
    for (key, button) in [
        (KeyCode::Left, Input::Left),
        (KeyCode::Right, Input::Right),
        (KeyCode::Down, Input::Down),
        (KeyCode::Z, Input::A),
        (KeyCode::X, Input::B),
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

    let mut session = Session::new(Mode::Master);
    let mut last_frame = get_time();
    loop {
        let now = get_time();
        let keyboard_action = if is_key_pressed(KeyCode::R) {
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
        if let Some(action) = draw(&Canvas::fit(), &session) {
            session.act(action);
        }
        next_frame().await;
    }
}
