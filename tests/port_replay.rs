use serde_json::{Value, json};
use twentyg_engine::{Game, Input, Mode, Observation, Phase, Piece};

const TRACE: &str = include_str!("fixtures/20g-first-placement.json");
const TWENTY_G_REPLAYS: &str = include_str!("fixtures/20g-replays.json");
const MASTER_REPLAYS: &str = include_str!("fixtures/master-replays.json");

fn piece_name(piece: Piece) -> &'static str {
    match piece {
        Piece::I => "I",
        Piece::Z => "Z",
        Piece::S => "S",
        Piece::J => "J",
        Piece::L => "L",
        Piece::O => "O",
        Piece::T => "T",
    }
}

fn observation_fields(actual: Observation) -> [(&'static str, Value); 8] {
    let phase = match actual.phase {
        Phase::Active => "active",
        Phase::Locking => "locking",
        Phase::Clear => "clear",
        Phase::Entry => "entry",
        Phase::Credits | Phase::Finished => "finished",
    };
    let active = actual.active.map(|piece| {
        json!({
            "number": piece.number,
            "kind": piece_name(piece.kind),
            "cells": piece.cells,
        })
    });
    [
        ("clock_frames", json!(actual.clock_frames)),
        ("phase", json!(phase)),
        ("board_rows", json!(actual.board_rows)),
        ("active", json!(active)),
        ("next", json!(actual.next.map(piece_name))),
        ("level", json!(actual.level)),
        ("score", json!(actual.score)),
        ("grade", json!(actual.grade.label())),
    ]
}

fn compare_frame(actual: Observation, expected: &Value, update: usize) {
    for (field, value) in observation_fields(actual) {
        assert_eq!(
            &value, &expected[field],
            "update {update}, port tick {}, field {field}",
            expected["tick"],
        );
    }
}

fn decode_input(mask: &Value) -> Input {
    let mask = mask.as_u64().expect("recorded button mask");
    let buttons = [
        Input::Down,
        Input::Left,
        Input::Right,
        Input::Up,
        Input::A,
        Input::B,
        Input::C,
    ];
    assert!(mask < 1 << buttons.len());
    let mut input = Input::Neutral;
    for (bit, button) in buttons.into_iter().enumerate() {
        if mask & (1 << bit) != 0 {
            input = input | button;
        }
    }
    input
}

fn frame_values(game: &Game<'_>) -> [Value; 8] {
    let mut fields = observation_fields(game.observe());
    if game.ending().is_some() {
        // The port protocol labels the ranked cutoff as finished even when
        // the ending will still process line clears or accept inputs.
        fields[1].1 = json!("finished");
        fields[3].1 = Value::Null;
    }
    fields.map(|(_, value)| value)
}

fn replay(mode: Mode, name: &str) {
    // The full runs use port commit 71349b1 with three arcade-layout reads
    // mapped to typed fields on the 64-bit host: Section_Crossed,
    // Field_IsEmpty, and Player_UpdateDas. Each block hashes every
    // observation since the preceding spawn.
    let recordings = match mode {
        Mode::Master => MASTER_REPLAYS,
        Mode::TwentyG => TWENTY_G_REPLAYS,
    };
    let fixtures: Value = serde_json::from_str(recordings).expect("valid port replays");
    let fixture = &fixtures[name];
    let seed = serde_json::from_value(fixture["seed"].clone()).expect("recorded seed");
    let mut game = Game::seeded_with_input(mode, seed, decode_input(&fixture["spawn_input"]));
    assert_eq!(json!(frame_values(&game)), fixture["initial"]);

    let mut update = 0;
    for block in fixture["blocks"]
        .as_array()
        .expect("recorded replay blocks")
    {
        let start = update + 1;
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for run in block[0].as_array().expect("recorded button runs") {
            let input = decode_input(&run[0]);
            let count = run[1].as_u64().expect("recorded run length");
            for _ in 0..count {
                update += 1;
                game.step(input)
                    .unwrap_or_else(|error| panic!("{name}, update {update}: {error:?}"));
                let frame = serde_json::to_vec(&frame_values(&game)).unwrap();
                for byte in frame.into_iter().chain(*b"\n") {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        assert_eq!(
            format!("{digest:016x}"),
            block[1],
            "{name}, updates {start} through {update}"
        );
    }
    assert_eq!(json!(frame_values(&game)), fixture["final"]);
}

#[test]
fn twenty_g_rotation_and_held_directions_match_the_port() {
    replay(Mode::TwentyG, "starting_controls");
}

#[test]
fn twenty_g_matches_the_port_through_top_out() {
    replay(Mode::TwentyG, "top_out");
}

#[test]
fn twenty_g_matches_the_port_through_level_999() {
    replay(Mode::TwentyG, "level_999");
}

#[test]
fn master_gravity_and_airborne_controls_match_the_port() {
    replay(Mode::Master, "starting_controls");
}

#[test]
fn master_matches_the_port_through_top_out() {
    replay(Mode::Master, "top_out");
}

#[test]
fn master_matches_the_port_through_level_999() {
    replay(Mode::Master, "level_999");
}

#[test]
fn first_20g_placement_matches_the_port() {
    let trace: Value = serde_json::from_str(TRACE).expect("valid port trace");
    let initial = &trace["initial"];
    let steps = trace["steps"].as_array().expect("recorded steps");
    assert_eq!(initial["mode"], "20g");
    assert_eq!(steps.len(), 32);

    // Supply the visible piece sequence without supplying either piece's landing.
    let upcoming = [Piece::O, Piece::J];
    let initial_clock = serde_json::from_value(initial["clock_frames"].clone()).unwrap();
    let mut game = Game::at_first_spawn(Piece::L, &upcoming, initial_clock);
    compare_frame(game.observe(), initial, 0);

    for (index, frame) in steps.iter().enumerate() {
        let update = index + 1;
        let buttons = frame["buttons"].as_array().expect("recorded buttons");
        let input = match buttons.as_slice() {
            [] => Input::Neutral,
            [button] if button == "down" => Input::Down,
            _ => panic!("update {update}: unexpected input {buttons:?}"),
        };
        game.step(input)
            .unwrap_or_else(|error| panic!("update {update}: {error:?}"));
        compare_frame(game.observe(), &frame["observation"], update);
    }
}
