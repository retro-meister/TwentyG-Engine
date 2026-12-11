use super::{Board, FULL_ROW, FallingPiece, HEIGHT, Piece, WIDTH};
#[derive(Clone, Default)]
pub(crate) struct Field {
    pub(crate) rows: Board,
    pub(crate) hidden: u16,
    #[cfg(feature = "gui")]
    pub(crate) pieces: [[Option<Piece>; WIDTH]; HEIGHT],
    #[cfg(feature = "gui")]
    pub(crate) hidden_pieces: [Option<Piece>; WIDTH],
}

impl Field {
    fn occupied(&self, x: i8, y: i8) -> bool {
        if y < -1 {
            return false;
        }
        if !(0..WIDTH as i8).contains(&x) || y >= HEIGHT as i8 {
            return true;
        }
        let row = if y == -1 {
            self.hidden
        } else {
            self.rows[y as usize]
        };
        row & (1 << x) != 0
    }

    pub(super) fn fits(&self, piece: FallingPiece) -> bool {
        piece.cells().iter().all(|&[x, y]| !self.occupied(x, y))
    }

    pub(super) fn rotate(&self, piece: FallingPiece, turn: u8) -> FallingPiece {
        let rotated = piece.rotated(turn);
        // ARS chooses whether kicks are allowed using the first blocked cell
        // in row order. Only the two wall columns participate in this scan.
        let blocked = rotated
            .kind
            .offsets(rotated.rotation)
            .into_iter()
            .find(|&[col, row]| {
                let x = rotated.x + col;
                (-1..=WIDTH as i8).contains(&x) && self.occupied(x, rotated.y + row)
            });
        match blocked {
            None => rotated,
            Some(_) if piece.kind == Piece::I => piece,
            Some([1, _]) => piece,
            Some(_) => [1, -1]
                .into_iter()
                .map(|dx| FallingPiece {
                    x: rotated.x + dx,
                    ..rotated
                })
                .find(|&kicked| self.fits(kicked))
                .unwrap_or(piece),
        }
    }

    pub(super) fn drop(&self, mut piece: FallingPiece, rows: u8) -> FallingPiece {
        for _ in 0..rows {
            let below = FallingPiece {
                y: piece.y + 1,
                ..piece
            };
            if !self.fits(below) {
                break;
            }
            piece = below;
        }
        piece
    }

    pub(super) fn place(&mut self, piece: FallingPiece) {
        for [x, y] in piece.cells() {
            if !(0..WIDTH as i8).contains(&x) {
                continue;
            }
            match y {
                -1 => {
                    self.hidden |= 1 << x;
                    #[cfg(feature = "gui")]
                    {
                        self.hidden_pieces[x as usize] = Some(piece.kind);
                    }
                }
                0..=19 => {
                    self.rows[y as usize] |= 1 << x;
                    #[cfg(feature = "gui")]
                    {
                        self.pieces[y as usize][x as usize] = Some(piece.kind);
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn lock(&mut self, piece: FallingPiece) -> u32 {
        self.place(piece);
        let mut cleared = 0;
        for (row, cells) in self.rows.iter_mut().enumerate() {
            if *cells == FULL_ROW {
                *cells = 0;
                #[cfg(feature = "gui")]
                self.pieces[row].fill(None);
                cleared |= 1 << row;
            }
        }
        cleared
    }

    pub(super) fn collapse(&mut self, cleared: u32) {
        let mut write = HEIGHT;
        for read in (0..HEIGHT).rev() {
            if cleared & (1 << read) == 0 {
                write -= 1;
                self.rows[write] = self.rows[read];
                #[cfg(feature = "gui")]
                {
                    self.pieces[write] = self.pieces[read];
                }
            }
        }
        for row in &mut self.rows[..write] {
            *row = 0;
        }
        self.rows[write - 1] = std::mem::take(&mut self.hidden);
        #[cfg(feature = "gui")]
        {
            self.pieces[..write].fill([None; WIDTH]);
            self.pieces[write - 1] = std::mem::take(&mut self.hidden_pieces);
        }
    }
}
