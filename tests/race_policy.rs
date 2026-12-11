use twentyg_engine::policy::Bot;
use twentyg_engine::{Game, Grade, Mode, Phase};

#[test]
fn ranked_replays_survive_the_staff_roll() {
    for (mode, seed, ranked, roll) in [
        // This GM previously topped out during the roll.
        (Mode::Master, 59984, 0xf5731fbbc39a2e80, 0xe7fe8369abcd9b61),
        (Mode::Master, 63096, 0xaf7408b081c4fc97, 0xe9e50de89891b209),
        (Mode::TwentyG, 45162, 0x3f75d0763be119fd, 0x37d31bee1f300e85),
    ] {
        let mut game = Game::seeded(mode, seed);
        let mut bot = Bot::default();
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
