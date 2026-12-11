# TwentyG Engine

A Rust simulator and bot for the 1998 arcade game *Tetris: The Grand Master*. TwentyG plays Master and 20G with a single goal: earn Grand Master as fast as possible.

| Mode | TwentyG GM finishes | TwentyG best time | Human WR |
| :---: | :---: | :---: | :---: |
| Master | 37,715 / 65,536 | **8:36.53** (seed `36294`) | 8:48.60 (777) |
| 20G | 28,493 / 65,536 | **8:12.55** (seed `45162`) | 8:32.53 (switchpalacecorner) |

The simulator runs on CPU for live play and supports CUDA-accelerated GPU sweeps. On an RTX 4090, simulating all 65,536 starting seeds took **3 min 24 sec for Master** and **4 min 46 sec for 20G**.

## Watch it play

https://github.com/user-attachments/assets/47873924-7536-4db8-b1e9-f54b46371b7a

With Rust installed, replay the fastest Master run from the repo root:

```sh
cargo run --release --features gui --bin play -- --bot --seed 36294
```

For a fresh deal, replace `--seed 36294` with `--random`. To play yourself, omit `--bot`. Switch between Master and 20G in the game window.

## How it plays

1. **Find reachable placements**
   - Start from the active piece. A bounded breadth-first search tries one frame of movement or rotation, then two, and so on up to the search limit.
   - From each position, try dropping the piece and record where its four cells lock. If two input sequences reach the same landing, keep the one that locks sooner.

2. **Rank the candidates**
   - Simulate each landing and any line clears. A weighted heuristic rates the resulting board using features such as buried holes, uneven columns, and stack height.
   - Factor in elapsed frames and progress toward the next GM checkpoint.
   - In early Master, deliberately build a high stack while keeping the spawn area clear to minimise drop time. At level 240, transition to safer stacking as gravity increases. In 20G, pieces land instantly, so this strategy offers no speed advantage.
   - Keep the highest-rated placements for a closer look: up to 7 in Master and 15 in 20G.

3. **Look one piece ahead**
   - For each shortlisted placement, try playing the visible next piece on the board it would leave.
   - Try holding left or right during entry delay and rotating at spawn. At 20G, a piece that enters upright can fit into a gap it could no longer rotate into after landing flat.
   - For ordinary moves, combine the two ratings as `2 × current + 3 × best follow-up`. This lets a slightly weaker first move win if it gives the next piece a much better landing. Play the chosen inputs and repeat when the next piece appears.

During the credits, the goal switches to survival. The bot keeps the spawn area clear and lets pieces lock naturally to use up the roll timer.

## Inside the engine

- [Game rules](src/game.rs) advance the game one input frame at a time. [Arcade port replays](tests/port_replay.rs) check the simulator through level 999.
- [Bot](src/bot.rs) chooses the inputs. [Movement](src/bot/movement.rs) finds reachable placements and [evaluation](src/bot/evaluation.rs) ranks them.
- [CUDA sweep](tools/cuda-sweep) plays thousands of seeds in parallel on an NVIDIA GPU. The playable GUI runs the bot on the CPU.

## Arcade port integration

TwentyG can play the real game live by sending controller inputs to the [tgm-decomp PC port](https://github.com/retro-meister/tgm-decomp) over its TCP server.
