use crate::Piece;

pub(crate) struct Randomizer {
    seed: u32,
    history: [Piece; 4],
}

impl Randomizer {
    pub(crate) fn state(&self) -> (u32, [Piece; 4]) {
        (self.seed, self.history)
    }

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

enum PieceSource {
    Scripted,
    Seeded { preview: Piece, rng: Randomizer },
    PreviewOnly(Option<Piece>),
}

pub(crate) struct PieceStream<'a> {
    // Keep the slice pointer separate from the seeded stream's numeric state.
    scripted: &'a [Piece],
    source: PieceSource,
}

impl<'a> PieceStream<'a> {
    pub fn scripted(pieces: &'a [Piece]) -> Self {
        Self {
            scripted: pieces,
            source: PieceSource::Scripted,
        }
    }

    pub fn seeded(preview: Piece, rng: Randomizer) -> Self {
        Self {
            scripted: &[],
            source: PieceSource::Seeded { preview, rng },
        }
    }

    pub fn preview_only(piece: Option<Piece>) -> Self {
        Self {
            scripted: &[],
            source: PieceSource::PreviewOnly(piece),
        }
    }

    pub(crate) fn seeded_parts(&self) -> Option<(Piece, &Randomizer)> {
        match &self.source {
            PieceSource::Seeded { preview, rng } => Some((*preview, rng)),
            _ => None,
        }
    }

    pub fn peek(&self) -> Option<Piece> {
        match &self.source {
            PieceSource::Scripted => self.scripted.first().copied(),
            PieceSource::Seeded { preview, .. } => Some(*preview),
            PieceSource::PreviewOnly(piece) => *piece,
        }
    }

    pub fn take(&mut self) -> Option<Piece> {
        match &mut self.source {
            PieceSource::Scripted => {
                let (&piece, remaining) = self.scripted.split_first()?;
                self.scripted = remaining;
                Some(piece)
            }
            PieceSource::Seeded { preview, rng } => Some(std::mem::replace(preview, rng.next())),
            PieceSource::PreviewOnly(piece) => piece.take(),
        }
    }
}
