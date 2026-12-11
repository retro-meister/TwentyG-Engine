use crate::Piece;

pub(crate) struct Randomizer {
    seed: u32,
    history: [Piece; 4],
}

impl Randomizer {
    pub(crate) fn from_history(history: [Piece; 4], seed: u32) -> Self {
        Self { seed, history }
    }

    pub fn new(seed: u16) -> (Piece, Self) {
        let mut randomizer = Self {
            seed: u32::from(seed),
            history: [Piece::Z; 4],
        };
        let first = loop {
            let piece = randomizer.draw();
            if !matches!(piece, Piece::Z | Piece::S | Piece::O) {
                break piece;
            }
        };
        randomizer.history[0] = first;
        (first, randomizer)
    }

    fn draw(&mut self) -> Piece {
        self.seed = self.seed.wrapping_mul(0x41c64e6d).wrapping_add(12_345);
        let value = (self.seed >> 10) & 0x7fff;
        Piece::ALL[(value % 7) as usize]
    }

    pub fn next(&mut self) -> Piece {
        let mut piece = Piece::Z;
        // The game consumes a fallback draw on every history hit. Another
        // attempt supersedes that fallback, except on the final hit.
        for _ in 0..3 {
            piece = self.draw();
            if !self.history.contains(&piece) {
                break;
            }
            piece = self.draw();
        }
        self.history.rotate_right(1);
        self.history[0] = piece;
        piece
    }
}

pub(crate) enum PieceStream<'a> {
    Scripted(&'a [Piece]),
    Seeded { preview: Piece, rng: Randomizer },
    PreviewOnly(Option<Piece>),
}

impl PieceStream<'_> {
    pub fn peek(&self) -> Option<Piece> {
        match self {
            Self::Scripted(pieces) => pieces.first().copied(),
            Self::Seeded { preview, .. } => Some(*preview),
            Self::PreviewOnly(piece) => *piece,
        }
    }

    pub fn take(&mut self) -> Option<Piece> {
        match self {
            Self::Scripted(pieces) => {
                let (&piece, remaining) = pieces.split_first()?;
                *pieces = remaining;
                Some(piece)
            }
            Self::Seeded { preview, rng } => Some(std::mem::replace(preview, rng.next())),
            Self::PreviewOnly(piece) => piece.take(),
        }
    }
}
