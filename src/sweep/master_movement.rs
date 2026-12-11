//! Fixed-size breadth-first search for the Master policy before 20G.

use core::mem::MaybeUninit;

use super::movement_20g::{self, OUTPUT_WORDS};
#[cfg(test)]
use crate::bot::forecast_with_visible_next;
use crate::game::shape_masks::SHAPES;
use crate::game::{DAS_DELAY, FallingPiece, Game, Input, ONE_ROW, Piece, State};

const MAX_NODES: usize = 2048;
const POSES: usize = 21 * 13 * 4;
const DEPTH: u8 = 7;
const TAG: u64 = 1 << 63;
const NO_INDEX: u8 = u8::MAX;
pub(super) const MAX_LANDINGS: usize = OUTPUT_WORDS - 1;

#[derive(Clone, Copy)]
pub(super) struct Root {
    piece: FallingPiece,
    input: Input,
    lock: u8,
    charged: bool,
    fraction: u8,
    soft: u8,
}

impl Root {
    pub(super) fn from_game(game: &Game<'_>) -> Option<Self> {
        let State::Active { piece, remaining } = game.state else {
            return None;
        };
        Some(Self {
            piece,
            input: game.previous_input,
            lock: remaining,
            charged: game.das == DAS_DELAY,
            fraction: game.fall_fraction,
            soft: game.soft_drop_frames,
        })
    }
}

#[derive(Clone, Copy)]
struct Node {
    motion: Root,
    buttons: u32,
    depth: u8,
    source: u8,
}

impl Node {
    fn pack(self) -> u64 {
        let p = self.motion.piece;
        u64::from(self.buttons)
            | (u64::from((p.x + 3) as u8) << 28)
            | (u64::from((p.y + 1) as u8) << 32)
            | (u64::from(p.rotation) << 37)
            | (u64::from(self.motion.lock) << 39)
            | (u64::from(self.motion.charged) << 44)
            | (u64::from(self.motion.fraction) << 45)
            | (u64::from(self.motion.soft) << 53)
            | (u64::from(self.depth) << 56)
            | (u64::from(self.source) << 59)
    }

    fn unpack(word: u64, kind: Piece, roots: &[Root]) -> Self {
        let buttons = (word & ((1 << 28) - 1)) as u32;
        let source = ((word >> 59) & 15) as u8;
        let depth = ((word >> 56) & 7) as u8;
        Self {
            motion: Root {
                piece: FallingPiece {
                    kind,
                    x: ((word >> 28) & 15) as i8 - 3,
                    y: ((word >> 32) & 31) as i8 - 1,
                    rotation: ((word >> 37) & 3) as u8,
                },
                input: if depth == 0 {
                    roots[usize::from(source)].input
                } else {
                    decode((buttons >> ((depth - 1) * 4)) as u8 & 15)
                },
                lock: ((word >> 39) & 31) as u8,
                charged: (word >> 44) & 1 != 0,
                fraction: ((word >> 45) & 255) as u8,
                soft: ((word >> 53) & 7) as u8,
            },
            buttons,
            depth,
            source,
        }
    }
}

fn decode(code: u8) -> Input {
    Input([0, 2, 4, 1][usize::from(code & 3)] | [0, 16, 32, 64][usize::from(code >> 2)])
}

fn encode(input: Input) -> u8 {
    let direction = if input.has(Input::Down) {
        3
    } else {
        (input.bits() >> 1) & 3
    };
    let rotation = if input.has(Input::C) {
        3
    } else {
        input.bits() >> 4
    };
    direction | (rotation << 2)
}

struct Physics {
    rows: [u16; 21],
    blocked: [[u32; 13]; 4],
    gravity: u16,
    #[cfg(test)]
    oracle: Game<'static>,
}

impl Physics {
    fn new(game: &Game<'_>, kind: Piece) -> Self {
        let mut rows = [0; 21];
        rows[0] = game.field.hidden;
        rows[1..].copy_from_slice(&game.field.rows);
        // A bit names the origin row of a collision. Include every row
        // below the floor so the result stays valid for shifted shapes.
        let mut columns = [u32::MAX << 21; 10];
        for (row, mut cells) in rows.into_iter().enumerate() {
            while cells != 0 {
                columns[cells.trailing_zeros() as usize] |= 1 << row;
                cells &= cells - 1;
            }
        }
        let mut blocked = [[0; 13]; 4];
        for (rotation, poses) in blocked.iter_mut().enumerate() {
            let shape = SHAPES[kind as usize][rotation];
            for (index, mask) in poses.iter_mut().enumerate() {
                let x = index as i8 - 3;
                let mut cells = shape;
                while cells != 0 {
                    let cell = cells.trailing_zeros() as i8;
                    let column = x + cell % 4;
                    if !(0..10).contains(&column) {
                        *mask = u32::MAX;
                        break;
                    }
                    *mask |= columns[column as usize] >> (cell / 4);
                    cells &= cells - 1;
                }
            }
        }
        Self {
            rows,
            blocked,
            gravity: game.mode.gravity(game.level),
            #[cfg(test)]
            oracle: forecast_with_visible_next(game),
        }
    }

    fn fits(&self, x: i8, y: i8, rotation: u8) -> bool {
        (-3..=9).contains(&x)
            && (-1..20).contains(&y)
            && self.blocked[usize::from(rotation)][(x + 3) as usize] & (1 << (y + 1)) == 0
    }

    fn drop_distance(&self, piece: FallingPiece) -> i8 {
        (self.blocked[usize::from(piece.rotation)][(piece.x + 3) as usize] >> (piece.y + 2))
            .trailing_zeros() as i8
    }

    fn step(&mut self, motion: Root, input: Input) -> Root {
        let next = self.move_piece(motion, input);
        #[cfg(test)]
        self.check_frame(motion, input, next);
        next
    }

    fn move_piece(&self, mut motion: Root, input: Input) -> Root {
        let pressed = input.pressed_since(motion.input);
        motion.input = input;
        let p = &mut motion.piece;
        let kind = p.kind as usize;
        if pressed.has(Input::A | Input::B | Input::C) {
            let turn = if pressed.has(Input::B) { 3 } else { 1 };
            let rotation = (p.rotation + turn) & 3;
            if self.fits(p.x, p.y, rotation) {
                p.rotation = rotation;
            } else {
                (p.x, p.rotation) =
                    movement_20g::rotate_at(&self.rows, kind, p.x, p.y, p.rotation, turn);
            }
        }
        let horizontal = Input::Left | Input::Right;
        if input.has(horizontal) {
            let shifted = p.x + if input.has(Input::Left) { -1 } else { 1 };
            if self.fits(shifted, p.y, p.rotation) {
                p.x = shifted;
            }
            // Only a direction press or a charged hold can reach this branch.
            if pressed.has(horizontal) {
                motion.charged = false;
            }
        }
        let soft = input.soft_drop();
        let rate = if soft {
            self.gravity.max(ONE_ROW)
        } else {
            self.gravity
        };
        motion.soft += u8::from(soft);
        let old_y = p.y;
        let grounded = if rate >= ONE_ROW && self.fits(p.x, p.y, p.rotation) {
            let available = self.drop_distance(*p);
            let step = (rate / ONE_ROW) as i8;
            p.y += available.min(step);
            available <= step
        } else {
            if rate < ONE_ROW {
                let distance = u16::from(motion.fraction) + rate;
                let y = p.y + (distance / ONE_ROW) as i8;
                if self.fits(p.x, y, p.rotation) {
                    p.y = y;
                    motion.fraction = (distance % ONE_ROW) as u8;
                }
            }
            !self.fits(p.x, p.y + 1, p.rotation)
        };
        if p.y != old_y {
            motion.lock = crate::game::LOCK_DELAY;
        }
        if grounded {
            motion.fraction = 0;
            motion.lock = if soft { 0 } else { motion.lock - 1 };
        }
        motion
    }

    #[cfg(test)]
    fn check_frame(&mut self, start: Root, input: Input, next: Root) {
        let game = &mut self.oracle;
        game.previous_input = start.input;
        game.das = if start.charged { DAS_DELAY } else { 0 };
        game.fall_fraction = start.fraction;
        game.soft_drop_frames = start.soft;
        let (piece, lock) = match game.update_active(start.piece, start.lock, input) {
            State::Active { piece, remaining } => (piece, remaining),
            State::Locking { piece, .. } => (piece, 0),
            _ => unreachable!(),
        };
        assert_eq!(
            (
                next.piece.x,
                next.piece.y,
                next.piece.rotation,
                next.lock,
                next.charged,
                next.fraction,
                next.soft
            ),
            (
                piece.x,
                piece.y,
                piece.rotation,
                lock,
                game.das == DAS_DELAY,
                game.fall_fraction,
                game.soft_drop_frames
            ),
            "frame disagreed at Master level {}",
            game.level,
        );
    }
}

struct Queue {
    nodes: [MaybeUninit<u64>; MAX_NODES],
    seen: [u32; POSES],
    read: usize,
    end: usize,
}

impl Queue {
    fn enqueue(&mut self, node: Node) -> Option<()> {
        let p = node.motion.piece;
        let pose = movement_20g::pose_key(p.x, p.y, p.rotation);
        let bit = 1 << (2 * encode(node.motion.input) + u8::from(node.motion.charged));
        let visited = self.seen.get_mut(pose)?;
        if *visited & bit == 0 {
            if self.end - self.read == MAX_NODES {
                return None;
            }
            *visited |= bit;
            self.nodes[self.end % MAX_NODES].write(node.pack());
            self.end += 1;
        }
        Some(())
    }

    fn next(&mut self, kind: Piece, roots: &[Root]) -> Option<Node> {
        if self.read == self.end {
            return None;
        }
        // Enqueue writes the slot before advancing end and never overwrites an unread slot.
        let word = unsafe { self.nodes[self.read % MAX_NODES].assume_init() };
        self.read += 1;
        Some(Node::unpack(word, kind, roots))
    }
}

pub(super) fn search(
    origin: &Game<'_>,
    roots: &[Root],
    tucks: bool,
    moves: &mut [u64; MAX_LANDINGS],
) -> Option<usize> {
    let gravity = origin.mode.gravity(origin.level);
    let rows_per_drop = u32::from((gravity / ONE_ROW).max(1));
    let kind = roots.first()?.piece.kind;
    let mut physics = Physics::new(origin, kind);
    let mut queue = Queue {
        nodes: [MaybeUninit::uninit(); MAX_NODES],
        seen: [0; POSES],
        read: 0,
        end: 0,
    };
    let mut found = [NO_INDEX; POSES];
    let mut tried_drop = [0_u8; POSES];
    let mut count = 0;
    for (index, &motion) in roots.iter().enumerate() {
        queue.enqueue(Node {
            motion,
            buttons: 0,
            depth: 0,
            source: index as u8,
        })?;
    }
    while let Some(node) = queue.next(kind, roots) {
        let previous = node.motion.input;
        let clockwise = if previous.has(Input::A) { 3 } else { 1 };
        let position = node.motion.piece;
        let pose = movement_20g::pose_key(position.x, position.y, position.rotation);
        let tried = &mut tried_drop[pose];
        for turn in [0, clockwise, 2] {
            let code = 3 | (turn << 2);
            let input = decode(code);
            if turn != 0 && previous.has(Input(input.bits() & !Input::Down.bits())) {
                continue;
            }
            // Down moves whole rows and locks on contact. At this pose and
            // turn, later visits cannot beat the first route's frame count.
            let bit = 1 << if turn == 3 { 1 } else { turn };
            if *tried & bit != 0 {
                continue;
            }
            *tried |= bit;
            let step = physics.step(node.motion, input);
            let mut piece = step.piece;
            let extra = if step.lock == 0 {
                0
            } else {
                let distance = physics.drop_distance(piece);
                piece.y += distance;
                u32::from(distance as u8).div_ceil(rows_per_drop)
            };
            let elapsed = u32::from(node.depth) + 1 + extra;
            let soft = u32::from(step.soft) + extra;
            if elapsed >= 64 || soft >= 32 {
                return None;
            }
            let word = movement_20g::landing_word(
                piece.kind as usize,
                piece.x,
                piece.y,
                piece.rotation,
                elapsed,
            );
            let pose = word & 0xffff;
            let lookup = found.get_mut(pose as usize)?;
            // Replaying Down from the same airborne drop state cannot beat
            // its first visit in this breadth-first traversal.
            let slot = if *lookup == NO_INDEX {
                *lookup = u8::try_from(count).ok()?;
                count += 1;
                moves.get_mut(usize::from(*lookup))?
            } else {
                let slot = &mut moves[usize::from(*lookup)];
                if elapsed >= metadata(*slot).0 >> 16 {
                    continue;
                }
                slot
            };
            let buttons = node.buttons | (u32::from(code) << (node.depth * 4));
            *slot = TAG
                | u64::from(buttons)
                | (u64::from(pose) << 32)
                | (u64::from(elapsed) << 43)
                | (u64::from(soft) << 49)
                | (u64::from(node.depth) << 54)
                | (u64::from(node.source) << 57);
        }
        if node.depth == DEPTH {
            continue;
        }
        for direction in [0, 1, 2] {
            if direction != 0 && previous.has(decode(direction)) && !node.motion.charged {
                continue;
            }
            for turn in [0, clockwise, 2] {
                let rotation = decode(turn << 2);
                if turn != 0 && (previous.has(rotation) || node.motion.piece.kind == Piece::O) {
                    continue;
                }
                push_step(&mut physics, &mut queue, node, direction | (turn << 2))?;
            }
        }
        if tucks && node.depth < 4 && gravity < ONE_ROW {
            push_step(&mut physics, &mut queue, node, 3)?;
        }
    }
    Some(count)
}

fn push_step(physics: &mut Physics, queue: &mut Queue, node: Node, code: u8) -> Option<()> {
    let motion = physics.step(node.motion, decode(code));
    if motion.lock != 0 {
        queue.enqueue(Node {
            motion,
            buttons: node.buttons | (u32::from(code) << (4 * node.depth)),
            depth: node.depth + 1,
            source: node.source,
        })?;
    }
    Some(())
}

pub(super) fn is_master(record: u64) -> bool {
    record & TAG != 0
}

pub(super) fn metadata(record: u64) -> (u32, u8, usize) {
    let pose = (record >> 32) as u32 & 2047;
    let frames = (record >> 43) as u32 & 63;
    let soft = (record >> 49) as u8 & 31;
    let source = (record >> 57) as usize & 15;
    ((frames << 16) | pose, soft, source)
}

pub(super) fn inputs(record: u64) -> ([u8; 11], usize) {
    let length = ((record >> 54) & 7) as usize + 1;
    let mut buttons = [0; 11];
    for (index, input) in buttons[..length].iter_mut().enumerate() {
        *input = decode(((record >> (4 * index)) & 15) as u8).bits();
    }
    (buttons, length)
}
