//! Timings after the ranked portion of a game ends at level 999.

/// The ending presentation associated with a level-999 game.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ending {
    /// The GM staff roll. Progress goes from 0 to 1 as the credits scroll.
    Credits {
        progress: f32,
        opacity: f32,
    },
    Excellent,
}

#[derive(Clone, Copy)]
pub(crate) enum EndingClock {
    Credits(StaffRoll),
    Excellent(u16),
}

#[derive(Clone, Copy)]
pub(crate) enum StaffRoll {
    Start,
    Scroll { frame: u16, distance: u16 },
    Hold(u16),
    Fade { brightness: [u8; 2], buffer: usize },
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EndingTick {
    Play,
    Wait,
    Finish,
}

// The distance until the final title centers in the arcade roll. Includes
// the line spacing (37 × 8), gaps (461), and the final travel (100).
const SCROLL_DISTANCE: u16 = 857;

impl EndingClock {
    pub(crate) fn new(grand_master: bool) -> Self {
        if grand_master {
            Self::Credits(StaffRoll::Start)
        } else {
            Self::Excellent(0)
        }
    }

    pub(crate) fn advance(&mut self, fast: bool) -> EndingTick {
        match self {
            Self::Excellent(frame) => {
                *frame += 1;
                match *frame {
                    1..=60 => EndingTick::Play,
                    61..=661 => EndingTick::Wait,
                    _ => EndingTick::Finish,
                }
            }
            Self::Credits(roll) => {
                *roll = match *roll {
                    StaffRoll::Start => StaffRoll::Scroll {
                        frame: 0,
                        distance: 0,
                    },
                    StaffRoll::Scroll { frame, distance } => {
                        let frame = frame + 1;
                        let distance = distance + if fast { 5 } else { u16::from(frame % 3 == 0) };
                        if distance >= SCROLL_DISTANCE {
                            StaffRoll::Hold(300)
                        } else {
                            StaffRoll::Scroll { frame, distance }
                        }
                    }
                    StaffRoll::Hold(remaining) => {
                        let remaining = remaining.saturating_sub(if fast { 3 } else { 1 });
                        if remaining == 0 {
                            StaffRoll::Fade {
                                brightness: [238; 2],
                                buffer: 0,
                            }
                        } else {
                            StaffRoll::Hold(remaining)
                        }
                    }
                    StaffRoll::Fade {
                        mut brightness,
                        buffer,
                    } => {
                        // Each of the arcade's two draw buffers fades on alternating updates.
                        brightness[buffer] =
                            brightness[buffer].saturating_sub(if fast { 7 } else { 5 });
                        if brightness[buffer] == 0 {
                            StaffRoll::Done
                        } else {
                            StaffRoll::Fade {
                                brightness,
                                buffer: 1 - buffer,
                            }
                        }
                    }
                    StaffRoll::Done => return EndingTick::Finish,
                };
                EndingTick::Play
            }
        }
    }

    pub(crate) fn observe(self) -> Ending {
        match self {
            Self::Excellent(_) => Ending::Excellent,
            Self::Credits(roll) => {
                let progress = match roll {
                    StaffRoll::Start => 0.0,
                    StaffRoll::Scroll { distance, .. } => {
                        f32::from(distance) / f32::from(SCROLL_DISTANCE)
                    }
                    _ => 1.0,
                };
                let opacity = match roll {
                    StaffRoll::Fade { brightness, buffer } => {
                        f32::from(brightness[1 - buffer]) / 238.0
                    }
                    StaffRoll::Done => 0.0,
                    _ => 1.0,
                };
                Ending::Credits { progress, opacity }
            }
        }
    }
}
