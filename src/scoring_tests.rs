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
    let gm = tetris_at(998, 97_776, 48_595, 3).observe();
    assert_eq!(gm.level, 999);
    assert_eq!(gm.grade, Grade::GM);
    assert_eq!(gm.score, 126_000);
    assert_eq!(gm.clock_frames, 48_599);
    assert_eq!(gm.phase, Phase::Finished);
    assert_eq!(gm.board_rows, [0; HEIGHT]);
    assert!(gm.next.is_some());

    for (score, time, checks) in [
        (97_775, 48_595, 3),
        (97_776, 48_596, 3),
        (97_776, 48_595, 1),
    ] {
        let ending = tetris_at(998, score, time, checks).observe();
        assert_eq!(ending.level, 999);
        assert_eq!(ending.phase, Phase::Finished);
        assert_eq!(ending.grade.label(), "S9");
    }
}
