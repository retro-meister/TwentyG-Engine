use super::*;

fn tetris_at(level: u16, score: u32, time: u32, checks: u8) -> Game<'static> {
    let mut game = Game::seeded_20g(11_317);
    game.level = level;
    game.score = score;
    game.clock_frames = time;
    game.gm_checks = checks;
    game.field.rows[HEIGHT - 4..].fill(FULL_ROW ^ (1 << 5));
    game.state = State::Active {
        piece: FallingPiece {
            kind: Piece::I,
            x: 3,
            y: 16,
            rotation: 1,
        },
        remaining: LOCK_DELAY,
    };
    game.step(Input::Down).unwrap();
    for _ in 0..4 {
        game.step(Input::Neutral).unwrap();
    }
    game
}

#[test]
fn a_clear_can_make_grade_and_cross_a_checkpoint_on_the_same_update() {
    // Scores and clocks from the port with a four-line all-clear prepared.
    // Checkpoint time is sampled before the update advances the clock.
    for (level, start_score, time_limit, previous, qualified, grade, below_grade) in [
        (299, 3_376, 15_300, 0, 1, "1", "2"),
        (499, 25_776, 27_000, 1, 3, "S4", "S3"),
    ] {
        let on_time = tetris_at(level, start_score, time_limit - 4, previous);
        let below = tetris_at(level, start_score - 1, time_limit - 4, previous);
        let late = tetris_at(level, start_score, time_limit - 3, previous);

        let observed = on_time.observe();
        assert_eq!(observed.level, level + 4);
        assert_eq!(observed.grade.label(), grade);
        assert_eq!(observed.clock_frames, time_limit + 1);
        assert_eq!(observed.phase, Phase::Clear);
        assert_eq!(observed.board_rows, [0; HEIGHT]);
        assert_eq!(on_time.gm_checks, qualified);
        assert_eq!(below.observe().grade.label(), below_grade);
        assert_eq!(below.gm_checks, previous);
        assert_eq!(late.observe().grade.label(), grade);
        assert_eq!(late.gm_checks, previous);
    }
}

#[test]
fn the_final_clear_awards_gm_at_the_inclusive_limits() {
    // The last clear scores at level 1002 before the displayed level caps at 999.
    let game = tetris_at(998, 97_776, 48_595, 3);
    let gm = game.observe();
    assert_eq!(gm.level, 999);
    assert_eq!(gm.grade, Grade::GM);
    assert_eq!(gm.score, 126_000);
    assert_eq!(gm.clock_frames, 48_599);
    assert_eq!(gm.phase, Phase::Clear);
    assert!(matches!(game.ending(), Some(Ending::Credits { .. })));
    assert_eq!(gm.board_rows, [0; HEIGHT]);
    assert!(gm.next.is_some());

    for (score, time, checks) in [
        (97_775, 48_595, 3),
        (97_776, 48_596, 3),
        (97_776, 48_595, 1),
    ] {
        let game = tetris_at(998, score, time, checks);
        let ending = game.observe();
        assert_eq!(ending.level, 999);
        assert_eq!(ending.phase, Phase::Clear);
        assert_eq!(game.ending(), Some(Ending::Excellent));
        assert_eq!(ending.grade.label(), "S9");
    }
}

#[test]
fn a_non_gm_finish_settles_the_last_clear_and_shows_excellent() {
    let mut game = tetris_at(998, 97_775, 48_595, 3);
    let result = game.observe();
    for _ in 0..661 {
        game.step(Input::Down).unwrap();
        assert!(matches!(game.observe().phase, Phase::Clear | Phase::Entry));
    }
    game.step(Input::Neutral).unwrap();
    let finish = game.observe();
    assert_eq!(finish.phase, Phase::Finished);
    assert_eq!(finish.next, None);
    assert_eq!(
        (finish.score, finish.grade, finish.clock_frames),
        (result.score, result.grade, result.clock_frames)
    );
}

#[test]
fn gm_continues_to_play_without_rescoring() {
    let mut game = tetris_at(998, 97_776, 48_595, 3);
    let result = game.observe();
    // The ranked clear takes 41 updates to settle, then another 27 to spawn.
    for _ in 0..68 {
        game.step(Input::Neutral).unwrap();
    }
    assert_eq!(game.observe().active.unwrap().number, 2);

    // Set up a second four-line clear while the credits are already rolling.
    game.field.rows[HEIGHT - 4..].fill(FULL_ROW ^ (1 << 5));
    game.state = State::Active {
        piece: FallingPiece {
            kind: Piece::I,
            x: 3,
            y: 16,
            rotation: 1,
        },
        remaining: LOCK_DELAY,
    };
    game.step(Input::Down).unwrap();
    for _ in 0..4 {
        game.step(Input::Neutral).unwrap();
    }
    let cleared = game.observe();
    assert_eq!(cleared.board_rows, [0; HEIGHT]);
    assert_eq!(cleared.phase, Phase::Clear);
    assert_eq!(cleared.level, 999);
    assert_eq!(
        (cleared.score, cleared.grade, cleared.clock_frames),
        (result.score, result.grade, result.clock_frames)
    );
}

#[test]
fn the_staff_roll_keeps_arcade_timing_and_continues_after_top_out() {
    // Captured from the port after the same level-998 clear. With no input
    // the stack eventually tops out, but the remaining credits still scroll.
    for (input, expected_finish, expected_top_out) in
        [(Input::Neutral, 2968, Some(739)), (Input::Start, 341, None)]
    {
        let mut game = tetris_at(998, 97_776, 48_595, 3);
        let mut top_out = None;
        for frame in 1..expected_finish {
            game.step(input).unwrap();
            let observed = game.observe();
            assert_ne!(observed.phase, Phase::Finished);
            if observed.phase == Phase::Credits && top_out.is_none() {
                top_out = Some(frame);
                assert!(observed.active.is_none() && observed.next.is_none());
            }
        }
        assert_eq!(top_out, expected_top_out);
        game.step(input).unwrap();
        let finish = game.observe();
        assert_eq!(finish.phase, Phase::Finished);
        assert_eq!(
            (
                finish.level,
                finish.score,
                finish.grade,
                finish.clock_frames
            ),
            (999, 126_000, Grade::GM, 48_599)
        );
        if input == Input::Start {
            // An active piece settles when the accelerated roll expires.
            assert_eq!(finish.board_rows[11..14], [56, 16, 56]);
        }
        assert_eq!(game.step(input), Err(StepError::Finished));
    }
}
