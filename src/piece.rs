use crate::{Cell, SPAWN_COLUMN};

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
        // Each hex digit is one row of the 4×4 ARS box, starting at the top
        // with the least significant digit. Bit 0 is the leftmost column.
        let rows = match self {
            Self::I => [0x00f0, 0x4444, 0x00f0, 0x4444],
            Self::Z => [0x0630, 0x0264, 0x0630, 0x0264],
            Self::S => [0x0360, 0x0231, 0x0360, 0x0231],
            Self::J => [0x0470, 0x0226, 0x0710, 0x0322],
            Self::L => [0x0170, 0x0622, 0x0740, 0x0223],
            Self::O => [0x0660; 4],
            Self::T => [0x0270, 0x0262, 0x0720, 0x0232],
        };
        rows[usize::from(rotation)]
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
