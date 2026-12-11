use crate::game::{Cell, SPAWN_COLUMN};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Piece {
    I,
    Z,
    S,
    J,
    L,
    O,
    T,
}

impl Piece {
    pub(crate) const ALL: [Self; 7] = [
        Self::I,
        Self::Z,
        Self::S,
        Self::J,
        Self::L,
        Self::O,
        Self::T,
    ];

    /// Cells in the spawn orientation, relative to the piece's 4×4 box.
    pub fn spawn_offsets(self) -> [Cell; 4] {
        self.offsets(0)
    }

    fn shape(self, rotation: u8) -> u16 {
        crate::game::shape_masks::SHAPES[self as usize][usize::from(rotation)]
    }

    pub(crate) fn offsets(self, rotation: u8) -> [Cell; 4] {
        let mut shape = self.shape(rotation);
        std::array::from_fn(|_| {
            let bit = shape.trailing_zeros() as i8;
            shape &= shape - 1;
            [bit % 4, bit / 4]
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FallingPiece {
    pub kind: Piece,
    pub x: i8,
    pub y: i8,
    pub rotation: u8,
}

impl FallingPiece {
    pub fn new(kind: Piece) -> Self {
        Self {
            kind,
            x: SPAWN_COLUMN,
            y: -1,
            rotation: 0,
        }
    }

    pub fn cells(self) -> [Cell; 4] {
        self.kind
            .offsets(self.rotation)
            .map(|[x, y]| [self.x + x, self.y + y])
    }

    pub fn rotated(self, turn: u8) -> Self {
        Self {
            rotation: (self.rotation + turn) % 4,
            ..self
        }
    }
}
