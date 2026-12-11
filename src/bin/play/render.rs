use super::seed::{SEED_RANGE, SeedEditor};
use super::{Action, BOT_SPEEDS, BotPlayback, Screen, Session};
use macroquad::prelude::*;
use twentyg_engine::{
    Cell, Ending, Game, HEIGHT, Mode, Observation, Phase, Piece, SPAWN_COLUMN, WIDTH,
};

pub(super) const STAGE: Vec2 = vec2(720.0, 808.0);
const BLOCK: f32 = 28.0;
const BOARD: Rect = Rect::new(54.0, 166.0, BLOCK * WIDTH as f32, BLOCK * HEIGHT as f32);
const SIDE: f32 = 380.0;
const SIDE_WIDTH: f32 = 286.0;
const CONTROLS_Y: f32 = BOARD.y + 184.0;
const ACTION_Y: f32 = CONTROLS_Y + 182.0;
const SEED_Y: f32 = ACTION_Y + 68.0;
pub(super) const BACKGROUND: Color = color_u8!(16, 21, 25, 255);
const PANEL: Color = color_u8!(23, 31, 36, 255);
const EDGE: Color = color_u8!(51, 67, 75, 255);
const WELL: Color = color_u8!(10, 15, 18, 255);
const GRID: Color = color_u8!(25, 35, 41, 255);
const TEXT: Color = color_u8!(236, 245, 244, 255);
const MUTED: Color = color_u8!(165, 186, 192, 255);
const ACCENT: Color = color_u8!(207, 250, 112, 255);
pub(super) struct Canvas {
    origin: Vec2,
    scale: f32,
    pointer: Vec2,
}

impl Canvas {
    pub(super) fn fit() -> Self {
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

fn draw_credits(canvas: &Canvas, progress: f32, opacity: f32) {
    let entries = [
        ("CREDITS", 20),
        ("TwentyG Engine", 28),
        ("Rules reference", 18),
        ("tgmj-decomp", 22),
        ("Grand Master", 30),
    ];
    let spacing = 77.0;
    let distance = BOARD.h * 0.5 + (entries.len() - 1) as f32 * spacing;
    let bottom = BOARD.y + BOARD.h;
    for (i, (label, size)) in entries.into_iter().enumerate() {
        let baseline = bottom + i as f32 * spacing - distance * progress;
        if (BOARD.y + f32::from(size)..bottom).contains(&baseline) {
            let mut color = if i == entries.len() - 1 { ACCENT } else { TEXT };
            color.a = opacity * 0.55;
            canvas.centered(label, BOARD.x + BOARD.w / 2.0, baseline, size, color);
        }
    }
}

fn draw_board(canvas: &Canvas, game: &Game<'_>, observation: Observation) {
    canvas.panel(
        Rect::new(BOARD.x - 6.0, BOARD.y - 6.0, BOARD.w + 12.0, BOARD.h + 12.0),
        PANEL,
    );
    canvas.rect(BOARD, WELL);
    for (y, row) in game.locked_pieces().iter().enumerate() {
        for (x, piece) in row.iter().enumerate() {
            if piece.is_none() {
                canvas.rect(
                    Rect::new(
                        BOARD.x + x as f32 * BLOCK + 1.0,
                        BOARD.y + y as f32 * BLOCK + 1.0,
                        BLOCK - 2.0,
                        BLOCK - 2.0,
                    ),
                    GRID,
                );
            }
        }
    }
    if let Some(Ending::Credits { progress, opacity }) = game.ending() {
        draw_credits(canvas, progress, opacity);
    }
    for (y, row) in game.locked_pieces().iter().enumerate() {
        for (x, piece) in row.iter().enumerate() {
            if let Some(piece) = piece {
                canvas.tile(
                    BOARD.x + x as f32 * BLOCK,
                    BOARD.y + y as f32 * BLOCK,
                    BLOCK,
                    piece_color(*piece),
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

fn slider(canvas: &Canvas, bot: &mut BotPlayback) {
    let left = SIDE + 22.0;
    let width = SIDE_WIDTH - 44.0;
    let y = CONTROLS_Y + 93.0;
    let last = BOT_SPEEDS.len() - 1;
    let hit_area = Rect::new(left - 8.0, y - 14.0, width + 16.0, 28.0);
    let clicked = is_mouse_button_pressed(MouseButton::Left) && hit_area.contains(canvas.pointer);
    bot.dragging = (bot.dragging || clicked) && is_mouse_button_down(MouseButton::Left);
    if clicked || bot.dragging {
        let position = ((canvas.pointer.x - left) / width).clamp(0.0, 1.0);
        bot.speed = (position * last as f32).round() as usize;
    }

    canvas.text("Speed", left, CONTROLS_Y + 63.0, 20, TEXT);
    canvas.centered(
        &format!("{}x", BOT_SPEEDS[bot.speed]),
        left + width - 20.0,
        CONTROLS_Y + 63.0,
        24,
        ACCENT,
    );
    canvas.rect(Rect::new(left, y - 2.0, width, 4.0), EDGE);
    let selected = width * bot.speed as f32 / last as f32;
    canvas.rect(Rect::new(left, y - 2.0, selected, 4.0), ACCENT);
    let thumb = canvas.origin + vec2(left + selected, y) * canvas.scale;
    draw_circle(thumb.x, thumb.y, 7.0 * canvas.scale, ACCENT);
    for (index, label) in [(0, "0.5x"), (2, "1x"), (4, "2x"), (6, "4x"), (8, "8x")] {
        canvas.centered(
            label,
            left + width * index as f32 / last as f32,
            y + 26.0,
            15,
            MUTED,
        );
    }
    canvas.text("P / Esc to pause", left, CONTROLS_Y + 148.0, 17, MUTED);
}

fn draw_sidebar(canvas: &Canvas, observation: Observation, bot: Option<&mut BotPlayback>) {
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
    if let Some(bot) = bot {
        canvas.text("BOT PLAYBACK", SIDE + 20.0, CONTROLS_Y + 29.0, 18, MUTED);
        slider(canvas, bot);
        return;
    }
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

fn draw_seed_controls(canvas: &Canvas, session: &mut Session) -> Option<Action> {
    let field = Rect::new(SIDE + 16.0, SEED_Y + 38.0, 107.0, 38.0);
    let apply = Rect::new(SIDE + 129.0, field.y, 56.0, field.h);
    let random = Rect::new(SIDE + 191.0, field.y, 79.0, field.h);
    if is_mouse_button_pressed(MouseButton::Left) {
        if field.contains(canvas.pointer) {
            if session.screen == Screen::Playing {
                session.act(Action::TogglePlay);
            }
            session.seed_editor.focus();
        } else if session.seed_editor.focused && !apply.contains(canvas.pointer) {
            session.seed_editor = SeedEditor::new(session.seed);
        }
    }

    canvas.panel(Rect::new(SIDE, SEED_Y, SIDE_WIDTH, 108.0), PANEL);
    canvas.text("SEED", SIDE + 16.0, SEED_Y + 25.0, 18, MUTED);
    canvas.centered(
        session.seed_choice.label(),
        SIDE + 230.0,
        SEED_Y + 25.0,
        16,
        MUTED,
    );
    let editor = &mut session.seed_editor;
    canvas.panel(field, WELL);
    if editor.focused {
        canvas.outline(field, ACCENT);
    }
    let text = if editor.focused && !editor.replace {
        format!("{}|", editor.text)
    } else {
        editor.text.clone()
    };
    canvas.text(
        &text,
        field.x + 9.0,
        field.y + 26.0,
        21,
        if editor.replace { ACCENT } else { TEXT },
    );
    if canvas.button(apply, "Use", editor.focused) {
        return editor.value().map(Action::SetSeed);
    }
    if canvas.button(random, "Random", false) {
        return Some(Action::Randomize);
    }
    if editor.invalid {
        canvas.text(
            SEED_RANGE,
            SIDE + 16.0,
            SEED_Y + 97.0,
            16,
            color_u8!(255, 164, 143, 255),
        );
    }
    None
}

pub(super) fn draw(canvas: &Canvas, session: &mut Session) -> Option<Action> {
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
    draw_sidebar(canvas, observation, session.bot.as_mut());
    if let Some(seed_action) = draw_seed_controls(canvas, session) {
        action = Some(seed_action);
    }
    if session.screen != Screen::Finished {
        match session.game.ending() {
            Some(Ending::Credits { .. }) => {
                let y = SEED_Y + 137.0;
                if observation.phase == Phase::Credits {
                    canvas.text("Top-out · credits continue", SIDE, y, 20, ACCENT);
                }
                canvas.text(
                    "Hold Space to speed up credits",
                    SIDE,
                    if observation.phase == Phase::Credits {
                        y + 24.0
                    } else {
                        y
                    },
                    17,
                    MUTED,
                );
            }
            Some(Ending::Excellent) => {
                canvas.text("Excellent · Level 999", SIDE, SEED_Y + 137.0, 20, ACCENT)
            }
            None => {}
        }
    }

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
