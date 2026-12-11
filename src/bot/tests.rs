use super::evaluation::{clear_readiness, preview_finish};
use super::movement::landing_case;
use super::*;
use crate::game::{DAS_DELAY, FULL_ROW, GM_CHECKPOINTS, Grade, Piece};

#[test]
fn plan_depends_only_on_the_visible_deal() {
    for mode in [Mode::Master, Mode::TwentyG] {
        let decide = |hidden| {
            let upcoming = [Piece::L, hidden];
            let game = Game::scripted(mode, Piece::T, &upcoming, 2);
            plan(&game, RaceTuning::for_mode(mode))
        };
        assert_eq!(decide(Piece::I), decide(Piece::Z));
    }
}

#[test]
fn a_blocked_spawn_penalizes_the_current_move() {
    let mut game = Game::seeded(Mode::TwentyG, 0);
    game.state = State::EntryDelay(crate::game::ENTRY_DELAY);
    game.field.rows.fill(FULL_ROW);
    game.field.hidden = FULL_ROW;
    assert_eq!(
        entry_preview(&game, -100, RaceTuning::default()),
        Some(-500_100)
    );
}

#[test]
fn entry_preview_matches_frame_search_and_only_sees_one_piece() {
    for mode in [Mode::TwentyG, Mode::Master] {
        let tuning = RaceTuning::for_mode(mode);
        let mut scores = Vec::new();
        for hidden in [Piece::S, Piece::I] {
            let upcoming = [Piece::L, hidden];
            let mut game = Game::scripted(mode, Piece::T, &upcoming, 100);
            game.state = State::EntryDelay(crate::game::ENTRY_DELAY);
            game.field.rows[crate::HEIGHT - 1] = FULL_ROW ^ 0b111;
            let actual = entry_preview(&game, 0, tuning).unwrap();
            assert_eq!(actual, reference_entry_preview(&game, 0, tuning));
            scores.push(actual);
        }
        assert_eq!(scores[0], scores[1]);
    }
}

#[test]
fn master_leaves_the_fastest_finish_for_the_visible_i() {
    let mut before = Game::seeded(Mode::Master, 0);
    before.state = State::EntryDelay(crate::game::ENTRY_DELAY);
    before.level = 997;
    before.score = GM_CHECKPOINTS[2].1;
    before.gm_checks = 3;
    before.field.rows[crate::HEIGHT - 1] = FULL_ROW ^ (0b1111 << 2);
    before.upcoming = crate::game::PieceStream::preview_only(Some(Piece::O));
    let mut game = spawn(&before, Entry::default()).unwrap();
    game.upcoming = crate::game::PieceStream::scripted(&[Piece::I, Piece::T, Piece::L, Piece::Z]);
    let mut bot = crate::bot::Bot::default();
    while !crate::sweep::finished(&game) {
        game.step(bot.input(&game)).unwrap();
    }
    assert_eq!((game.grade, game.clock_frames), (Grade::GM, 134));
}

#[test]
fn preview_finish_predicts_the_clock_of_the_visible_piece() {
    let mut game = Game::seeded(Mode::Master, 0);
    game.state = State::EntryDelay(crate::game::ENTRY_DELAY);
    game.upcoming = crate::game::PieceStream::preview_only(Some(Piece::I));
    game.level = 998;
    game.score = GM_CHECKPOINTS[2].1;
    game.gm_checks = 3;
    game.field.rows[crate::HEIGHT - 1] = FULL_ROW ^ (0b1111 << 3);

    let mut played = spawn(&game, Entry::default()).unwrap();
    played.step(Input::Down).unwrap();
    settle_landing(&mut played);
    assert_eq!(played.grade, Grade::GM);
    assert_eq!(
        preview_finish(&game, RaceTuning::for_mode(Mode::Master)),
        Some(played.clock_frames)
    );
}

#[test]
fn level_stop_readiness_ignores_holes_covered_from_above() {
    let mut field = crate::game::Field::default();
    let bottom = field.rows.len() - 1;
    field.rows[bottom] = FULL_ROW ^ 0b11;
    assert_eq!(clear_readiness(&field), 1);
    field.rows[bottom] |= 0b10;
    assert_eq!(clear_readiness(&field), 2);
    field.hidden = 0b1;
    assert_eq!(clear_readiness(&field), 0);
}

#[test]
fn compact_search_matches_frame_search_after_entry_inputs() {
    for seed in [0, 17, 16152, 39745] {
        for input in [
            Input::Neutral,
            Input::Left | Input::A,
            Input::Right | Input::B,
        ] {
            let mut game = Game::seeded_20g_with_input(seed, input);
            game.das = DAS_DELAY;
            let (_, output) = landing_case(&game).unwrap();
            assert!(output[0] > 0);
        }
    }
}
