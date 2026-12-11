//! Bounded, allocation-free search for an already spawned piece at 20G.
//!
//! The device benchmark compiles this same source. Inputs are 21 board rows
//! (including row -1), packed into 11 words, followed by the piece and controls.

use crate::shape_masks::SHAPES;

pub const INPUT_WORDS: usize = 13;
pub const OUTPUT_WORDS: usize = 129;
pub const OVERFLOW: u32 = u32::MAX;
pub const MAX_SPAWNS: usize = 9;
pub const BATCH_INPUT_WORDS: usize = 12 + MAX_SPAWNS * 2;
pub const BATCH_OUTPUT_WORDS: usize = 1 + (OUTPUT_WORDS - 1) * 2;
pub type Query = [u32; BATCH_INPUT_WORDS];
pub type Answer = [u32; BATCH_OUTPUT_WORDS];

const MAX_NODES: usize = 1024;
const POSES: usize = 21 * 13 * 4;
const CONTROLS: usize = 3 * 4 * 2;
const ROOT_LINK: u16 = 0x8000;
const SOURCE_SHIFT: u32 = 44;
const POSE_SHIFT: u32 = 48;
const FRAMES_SHIFT: u32 = 59;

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

pub fn pose_key(x: i8, y: i8, rotation: u8) -> usize {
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

pub fn fits_at(rows: &[u16; 21], x: i8, y: i8, shape: u16) -> bool {
    blocked(rows, x, y, shape, false).is_none()
}

pub fn rotate_at(rows: &[u16; 21], kind: usize, x: i8, y: i8, from: u8, turn: u8) -> (i8, u8) {
    let rotation = (from + turn) & 3;
    let shape = SHAPES[kind][usize::from(rotation)];
    match blocked(rows, x, y, shape, true) {
        None => return (x, rotation),
        Some(column) if kind != 0 && column != 1 => {
            for shift in [1, -1] {
                if fits_at(rows, x + shift, y, shape) {
                    return (x + shift, rotation);
                }
            }
        }
        _ => {}
    }
    (x, from)
}

fn move_piece(
    rows: &[u16; 21],
    columns: &[u32; 10],
    kind: usize,
    mut node: Node,
    direction: u8,
    turn: u8,
) -> Node {
    if turn != 0 {
        (node.x, node.rotation) = rotate_at(
            rows,
            kind,
            node.x,
            node.y,
            node.rotation,
            if turn == 2 { 3 } else { 1 },
        );
    }
    let shape = SHAPES[kind][usize::from(node.rotation)];
    if direction != 0 {
        let shift = if direction == 1 { -1 } else { 1 };
        if fits_at(rows, node.x + shift, node.y, shape) {
            node.x += shift;
        }
        node.charged = node.charged && node.direction == direction;
    }
    let drop = drop_distance(columns, node.x, node.y, shape);
    node.y += drop;
    node.lock = if drop != 0 { 29 } else { node.lock - 1 };
    node.direction = direction;
    node.turn = turn;
    node.depth += 1;
    node
}

pub fn drop_distance(columns: &[u32; 10], x: i8, y: i8, mut cells: u16) -> i8 {
    let mut drop = 20;
    // Each column has a floor bit. The first set bit below a piece cell
    // gives its drop distance, so the closest collision sets the limit.
    while cells != 0 && drop != 0 {
        let bit = cells.trailing_zeros() as i8;
        cells &= cells - 1;
        let cell_x = x + bit % 4;
        let cell_y = y + bit / 4;
        if !(0..10).contains(&cell_x) || cell_y >= 19 {
            drop = 0;
        } else {
            drop = drop.min((columns[cell_x as usize] >> (cell_y + 2)).trailing_zeros() as i8);
        }
    }
    drop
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

fn root_node(rows: &[u16; 21], pose: u32, controls: u32) -> Option<Node> {
    let [x, y, rotation, kind] = pose.to_le_bytes();
    let kind = usize::from(kind);
    let [previous, das, lock, _] = controls.to_le_bytes();
    let direction = (previous >> 1) & 3;
    let turn = match previous >> 4 {
        4 => 3,
        turn @ 0..=2 => turn,
        _ => return None,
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
        return None;
    }
    if blocked(
        rows,
        root.x,
        root.y,
        SHAPES[kind][usize::from(rotation)],
        false,
    )
    .is_some()
    {
        return None;
    }
    Some(root)
}

/// Write a count followed by the packed landings in CPU search order.
/// An unsupported position or insufficient scratch space produces OVERFLOW.
pub fn search(words: &[u32], result: &mut [u32]) {
    walk::<false, false>(&words[..11], words[11] >> 24, &words[11..13], result);
}

/// Pack entry variants for a shared board in the same order used by the CPU.
pub fn batch_query(spawns: &[[u32; INPUT_WORDS]]) -> Query {
    let mut query = [0; BATCH_INPUT_WORDS];
    query[..11].copy_from_slice(&spawns[0][..11]);
    query[11] = spawns[0][11] >> 24;
    for (root, spawn) in query[12..].chunks_exact_mut(2).zip(spawns) {
        root.copy_from_slice(&spawn[11..13]);
    }
    query[11] |= (spawns.len() as u32) << 8;
    query
}

/// Each landing includes its shortest input path and selected entry variant.
pub fn search_batch(query: &Query, result: &mut Answer) {
    walk_batch::<true, false>(query, result);
}

/// Search entry rotations and DAS, returning the root in bits 12–15 of each landing.
pub fn search_entry(query: &Query, result: &mut [u32; OUTPUT_WORDS]) {
    walk_batch::<false, true>(query, result);
}

fn walk_batch<const PATHS: bool, const ROOTS: bool>(query: &Query, result: &mut [u32]) {
    let roots = (query[11] >> 8) as usize;
    if !(1..=MAX_SPAWNS).contains(&roots) {
        result[0] = OVERFLOW;
        return;
    }
    walk::<PATHS, ROOTS>(
        &query[..11],
        query[11] & 255,
        &query[12..12 + 2 * roots],
        result,
    );
}

pub fn path(answer: &Answer, index: usize) -> (usize, u32, [u8; 11]) {
    let packed = packed_landing(answer, index);
    let (source, word) = landing_metadata((packed >> 32) as u32);
    (source, word, landing_inputs(packed, word))
}

pub fn packed_landing(answer: &Answer, index: usize) -> u64 {
    let at = 1 + index * 2;
    u64::from(answer[at]) | (u64::from(answer[at + 1]) << 32)
}

pub fn landing_inputs(packed: u64, word: u32) -> [u8; 11] {
    let frames = (word >> 16) as usize;
    assert!((1..=11).contains(&frames));
    let mut inputs = [0; 11];
    for (index, input) in inputs[..frames].iter_mut().enumerate() {
        let code = (packed >> (index * 4)) as usize & 15;
        *input = [0, 2, 4][code & 3] | [0, 16, 32, 64][code >> 2];
    }
    inputs[frames - 1] |= 1;
    inputs
}

pub fn landing(answer: &Answer, index: usize) -> (usize, u32) {
    landing_metadata(answer[2 + index * 2])
}

pub fn landing_metadata(high: u32) -> (usize, u32) {
    let source = ((high >> (SOURCE_SHIFT - 32)) & 15) as usize;
    let pose = (high >> (POSE_SHIFT - 32)) & 0x7ff;
    let frames = high >> (FRAMES_SHIFT - 32);
    (source, (frames << 16) | pose)
}

fn packed_path(queue: &[u32], links: &[u16], mut index: usize, placed: Node) -> u64 {
    let mut packed = u64::from(placed.turn) << ((u32::from(placed.depth) - 1) * 4 + 2);
    let mut link = links[index];
    while link & ROOT_LINK == 0 {
        let node = Node::unpack(queue[index]);
        let code = node.direction | (node.turn << 2);
        packed |= u64::from(code) << ((u32::from(node.depth) - 1) * 4);
        index = usize::from(link);
        link = links[index];
    }
    packed | (u64::from(link & !ROOT_LINK) << SOURCE_SHIFT)
}

fn walk<const PATHS: bool, const ROOTS: bool>(
    board: &[u32],
    kind: u32,
    roots: &[u32],
    result: &mut [u32],
) {
    let mut rows = [0; 21];
    let mut columns = [1 << 21; 10];
    for (index, row) in rows.iter_mut().enumerate() {
        *row = (board[index / 2] >> (16 * (index % 2))) as u16;
        let mut cells = *row & 0x3ff;
        while cells != 0 {
            columns[cells.trailing_zeros() as usize] |= 1 << index;
            cells &= cells - 1;
        }
    }
    let kind = kind as usize;
    result[0] = OVERFLOW;

    let mut queue = [0; MAX_NODES];
    let mut links = [0; MAX_NODES];
    let mut visited = [0; (POSES * CONTROLS).div_ceil(32)];
    let mut found = [0; POSES.div_ceil(32)];
    let mut read = 0;
    let mut end = 0;
    let mut written = 0;
    for (source, root) in roots.chunks_exact(2).enumerate() {
        if (root[0] >> 24) as usize != kind {
            return;
        }
        let Some(node) = root_node(&rows, root[0], root[1]) else {
            return;
        };
        if insert(&mut visited, node.key()) {
            queue[end] = node.pack();
            if PATHS {
                links[end] = ROOT_LINK | source as u16;
            } else if ROOTS {
                links[end] = source as u16;
            }
            end += 1;
        }
    }
    while read < end {
        let node = Node::unpack(queue[read]);
        read += 1;
        let clockwise = if node.turn == 1 { 3 } else { 1 };
        for turn in [0, clockwise, 2] {
            if turn != 0 && node.turn == turn {
                continue;
            }
            let placed = move_piece(&rows, &columns, kind, node, 0, turn);
            let word = landing_word(
                kind,
                placed.x,
                placed.y,
                placed.rotation,
                u32::from(placed.depth),
            );
            if insert(&mut found, (word & 0xffff) as usize) {
                let index = 1 + if PATHS { written * 2 } else { written };
                if index + usize::from(PATHS) >= result.len() {
                    return;
                }
                if PATHS {
                    let packed = packed_path(&queue, &links, read - 1, placed)
                        | (u64::from(word & 0xffff) << POSE_SHIFT)
                        | (u64::from(placed.depth) << FRAMES_SHIFT);
                    result[index] = packed as u32;
                    result[index + 1] = (packed >> 32) as u32;
                } else if ROOTS {
                    result[index] = word | (u32::from(links[read - 1]) << 12);
                } else {
                    result[index] = word;
                }
                written += 1;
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
                let next = move_piece(&rows, &columns, kind, node, direction, turn);
                if next.lock != 0 && insert(&mut visited, next.key()) {
                    if end == MAX_NODES {
                        return;
                    }
                    queue[end] = next.pack();
                    if PATHS {
                        links[end] = (read - 1) as u16;
                    } else if ROOTS {
                        links[end] = links[read - 1];
                    }
                    end += 1;
                }
            }
        }
    }
    result[0] = written as u32;
}
