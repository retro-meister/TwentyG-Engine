use super::*;

#[test]
fn landing_guide_uses_the_stack_and_disappears_at_level_100() {
    let mut game = Game::scripted(Mode::Master, Piece::O, &[], 2);
    game.field.rows[HEIGHT - 1] = 1 << 4;
    game.level = 99;
    assert_eq!(
        game.landing_preview(),
        Some([[4, 17], [5, 17], [4, 18], [5, 18]])
    );
    game.level = 100;
    assert_eq!(game.landing_preview(), None);
}

#[test]
fn grounded_piece_has_no_separate_landing_guide() {
    let game = Game::scripted(Mode::TwentyG, Piece::O, &[], 2);
    assert_eq!(game.landing_preview(), None);
}

#[cfg(feature = "gui")]
#[test]
fn locked_colors_clear_and_collapse_with_their_cells() {
    let mut field = Field::default();
    assert_eq!(
        field.lock(FallingPiece {
            kind: Piece::I,
            x: 0,
            y: -2,
            rotation: 0
        }),
        0
    );
    assert_eq!(
        field.lock(FallingPiece {
            kind: Piece::I,
            x: 0,
            y: 18,
            rotation: 0
        }),
        0
    );
    assert_eq!(
        field.lock(FallingPiece {
            kind: Piece::I,
            x: 4,
            y: 18,
            rotation: 0
        }),
        0
    );
    assert_eq!(field.pieces[19][..8], [Some(Piece::I); 8]);

    let cleared = field.lock(FallingPiece {
        kind: Piece::O,
        x: 7,
        y: 17,
        rotation: 0,
    });
    assert_eq!(cleared, 1 << 19);
    assert_eq!(field.pieces[19], [None; WIDTH]);
    assert_eq!(field.pieces[18][8..], [Some(Piece::O); 2]);

    field.collapse(cleared);
    assert_eq!(field.pieces[19][8..], [Some(Piece::O); 2]);
    assert_eq!(field.pieces[0][..4], [Some(Piece::I); 4]);
    assert_eq!(field.pieces[18], [None; WIDTH]);
    assert_eq!(field.hidden_pieces, [None; WIDTH]);
    for (mask, row) in field.rows.into_iter().zip(field.pieces) {
        let colors = row.into_iter().enumerate().fold(0, |mask, (x, piece)| {
            mask | (u16::from(piece.is_some()) << x)
        });
        assert_eq!(mask, colors);
    }
}
