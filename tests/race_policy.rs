use twentyg_engine::policy::{Bot, Evaluation, RaceTuning};
use twentyg_engine::{Game, Grade, Mode, Phase};

#[test]
fn record_runs_survive_the_staff_roll() {
    for (mode, seed, ranked, roll) in [
        (Mode::Master, 63096, 0xaf7408b081c4fc97, 0x7d3ba779a5fe1893),
        (Mode::TwentyG, 45162, 0x3f75d0763be119fd, 0x7182c377306dffc4),
    ] {
        let mut game = Game::seeded(mode, seed);
        let mut bot = Bot::new(Evaluation::Race(RaceTuning::for_mode(mode)));
        let mut digests = [0xcbf29ce484222325u64; 2];
        let mut roll_frames = 0;
        loop {
            let state = game.observe();
            if state.phase == Phase::Finished {
                assert_eq!(state.grade, Grade::GM);
                break;
            }
            assert_ne!(state.phase, Phase::Credits, "topped out in the roll");
            let ending = usize::from(game.ending().is_some());
            roll_frames += ending;
            let input = bot.input(&game);
            digests[ending] =
                (digests[ending] ^ u64::from(input.bits())).wrapping_mul(0x100000001b3);
            game.step(input).unwrap();
        }
        assert_eq!(roll_frames, 2968);
        assert_eq!(digests, [ranked, roll]);
    }
}
