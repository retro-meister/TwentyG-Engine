//! Bounded, allocation-free search for an already spawned piece at 20G.
//!
//! The device benchmark compiles this same source. Inputs are 21 board rows
//! (including row -1), packed into 11 words, followed by the piece and controls.

use crate::shape_masks::SHAPES;

pub const INPUT_WORDS: usize = 13;
pub const OUTPUT_WORDS: usize = 129;
pub const OVERFLOW: u32 = u32::MAX;

const MAX_NODES: usize = 1024;
const POSES: usize = 21 * 13 * 4;
const CONTROLS: usize = 3 * 4 * 2;

#[derive(Clone, Copy)]
struct Node {
    x: i8,
    y: i8,
    rotation: u8,
    direction: u8,
    turn: u8,
    charged: bool,
    lock: u8,
    depth: u8,
}

impl Node {
    fn pack(self) -> u32 {
        u32::from((self.x + 3) as u8)
            | (u32::from((self.y + 1) as u8) << 4)
            | (u32::from(self.rotation) << 9)
            | (u32::from(self.direction) << 11)
            | (u32::from(self.turn) << 13)
            | (u32::from(self.charged) << 15)
            | (u32::from(self.lock) << 16)
            | (u32::from(self.depth) << 21)
    }

    fn unpack(word: u32) -> Self {
        Self {
            x: (word & 15) as i8 - 3,
            y: ((word >> 4) & 31) as i8 - 1,
            rotation: ((word >> 9) & 3) as u8,
            direction: ((word >> 11) & 3) as u8,
            turn: ((word >> 13) & 3) as u8,
            charged: word & (1 << 15) != 0,
            lock: ((word >> 16) & 31) as u8,
            depth: ((word >> 21) & 15) as u8,
        }
    }

    fn key(self) -> usize {
        pose_key(self.x, self.y, self.rotation) * CONTROLS
            + usize::from(self.direction) * 8
            + usize::from(self.turn) * 2
            + usize::from(self.charged)
    }
}

fn pose_key(x: i8, y: i8, rotation: u8) -> usize {
    ((y + 1) as usize * 13 + (x + 3) as usize) * 4 + usize::from(rotation)
}

pub fn landing_word(kind: usize, x: i8, y: i8, rotation: u8, frames: u32) -> u32 {
    let rotation = match kind {
        0..=2 => rotation & 1,
        5 => 0,
        _ => rotation,
    };
    (frames << 16) | pose_key(x, y, rotation) as u32
}

fn insert(bits: &mut [u32], key: usize) -> bool {
    let word = &mut bits[key / 32];
    let bit = 1 << (key % 32);
    let fresh = *word & bit == 0;
    *word |= bit;
    fresh
}

fn occupied(rows: &[u16; 21], x: i8, y: i8) -> bool {
    y >= -1 && (!(0..10).contains(&x) || y >= 20 || rows[(y + 1) as usize] & (1 << x) != 0)
}

fn blocked(rows: &[u16; 21], x: i8, y: i8, mut shape: u16, kick_scan: bool) -> Option<i8> {
    while shape != 0 {
        let bit = shape.trailing_zeros() as i8;
        shape &= shape - 1;
        let column = bit % 4;
        let cell_x = x + column;
        if (!kick_scan || (-1..=10).contains(&cell_x)) && occupied(rows, cell_x, y + bit / 4) {
            return Some(column);
        }
    }
    None
}

fn move_piece(rows: &[u16; 21], kind: usize, mut node: Node, direction: u8, turn: u8) -> Node {
    if turn != 0 {
        let rotation = (node.rotation + if turn == 2 { 3 } else { 1 }) & 3;
        let shape = SHAPES[kind][usize::from(rotation)];
        match blocked(rows, node.x, node.y, shape, true) {
            None => node.rotation = rotation,
            Some(column) if kind != 0 && column != 1 => {
                for shift in [1, -1] {
                    if blocked(rows, node.x + shift, node.y, shape, false).is_none() {
                        node.x += shift;
                        node.rotation = rotation;
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    let shape = SHAPES[kind][usize::from(node.rotation)];
    if direction != 0 {
        let shift = if direction == 1 { -1 } else { 1 };
        if blocked(rows, node.x + shift, node.y, shape, false).is_none() {
            node.x += shift;
        }
        node.charged = node.charged && node.direction == direction;
    }
    let y = node.y;
    while blocked(rows, node.x, node.y + 1, shape, false).is_none() {
        node.y += 1;
    }
    node.lock = if node.y != y { 29 } else { node.lock - 1 };
    node.direction = direction;
    node.turn = turn;
    node.depth += 1;
    node
}

pub fn input_words(
    rows: [u16; 21],
    kind: u8,
    pose: [i8; 2],
    rotation: u8,
    controls: [u8; 3],
) -> [u32; INPUT_WORDS] {
    let mut words = [0; INPUT_WORDS];
    for (index, row) in rows.into_iter().enumerate() {
        words[index / 2] |= u32::from(row) << (16 * (index % 2));
    }
    words[11] = u32::from_le_bytes([pose[0] as u8, pose[1] as u8, rotation, kind]);
    words[12] = u32::from_le_bytes([controls[0], controls[1], controls[2], 0]);
    words
}

/// Write a count followed by the packed landings in CPU search order.
/// An unsupported position or insufficient scratch space produces OVERFLOW.
pub fn search(words: &[u32], result: &mut [u32]) {
    let mut rows = [0; 21];
    for (index, row) in rows.iter_mut().enumerate() {
        *row = (words[index / 2] >> (16 * (index % 2))) as u16;
    }
    let [x, y, rotation, kind] = words[11].to_le_bytes();
    let kind = usize::from(kind);
    let [previous, das, lock, _] = words[12].to_le_bytes();
    let direction = (previous >> 1) & 3;
    result[0] = OVERFLOW;
    let turn = match previous >> 4 {
        4 => 3,
        turn @ 0..=2 => turn,
        _ => return,
    };
    let root = Node {
        x: x as i8,
        y: y as i8,
        rotation,
        direction,
        turn,
        charged: das == 14,
        lock,
        depth: 0,
    };
    if kind >= 7
        || rotation >= 4
        || direction == 3
        || lock == 0
        || lock > 30
        || previous & 0x89 != 0
        || !(-3..=9).contains(&root.x)
        || !(-1..20).contains(&root.y)
    {
        return;
    }
    if blocked(
        &rows,
        root.x,
        root.y,
        SHAPES[kind][usize::from(rotation)],
        false,
    )
    .is_some()
    {
        return;
    }

    let mut queue = [0; MAX_NODES];
    let mut visited = [0; (POSES * CONTROLS).div_ceil(32)];
    let mut found = [0; POSES.div_ceil(32)];
    let mut read = 0;
    let mut end = 1;
    let mut written = 0;
    queue[0] = root.pack();
    insert(&mut visited, root.key());
    while read < end {
        let node = Node::unpack(queue[read]);
        read += 1;
        let clockwise = if node.turn == 1 { 3 } else { 1 };
        for turn in [0, clockwise, 2] {
            if turn != 0 && node.turn == turn {
                continue;
            }
            let placed = move_piece(&rows, kind, node, 0, turn);
            let word = landing_word(
                kind,
                placed.x,
                placed.y,
                placed.rotation,
                u32::from(placed.depth),
            );
            if insert(&mut found, (word & 0xffff) as usize) {
                written += 1;
                if written >= result.len() {
                    return;
                }
                result[written] = word;
            }
        }
        if node.depth == 10 {
            continue;
        }
        for direction in [0, 1, 2] {
            if direction != 0 && node.direction == direction && !node.charged {
                continue;
            }
            for turn in [0, clockwise, 2] {
                if turn != 0 && (node.turn == turn || kind == 5) {
                    continue;
                }
                let next = move_piece(&rows, kind, node, direction, turn);
                if next.lock != 0 && insert(&mut visited, next.key()) {
                    if end == MAX_NODES {
                        return;
                    }
                    queue[end] = next.pack();
                    end += 1;
                }
            }
        }
    }
    result[0] = written as u32;
}
