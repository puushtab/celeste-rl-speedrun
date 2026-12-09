# celeste-rl-speedrun

Reinforcement learning for speedrunning a Celeste-like precision platformer.

This repository contains:

* **A fast, deterministic simulator** (`celeste_rl/csrc/sim.c`, ~1.2k lines of C, batched with OpenMP)
  that re-implements the *movement mechanics* of Celeste (2018) from public documentation:
  60 fps fixed step, integer-pixel actors with sub-pixel remainders, run/jump/variable-jump,
  coyote time and input buffering, 8-way dash with freeze frames, super / hyper / wavedash / ultra,
  wall jumps, wall bounces, climbing with stamina and climb-hops, corner correction, springs,
  dash-refill orbs, crumble blocks and directional spikes. Every environment state is a 716-byte
  POD struct, so states can be saved/restored with a memcpy (Go-Explore, search, demo resets).
  The in-game timer follows the real game's rules: 0.017 s per non-frozen frame, freeze frames
  excluded, ~40 frames per room transition, ~2 s per death.
* **An original 14-room chapter** ("Lantern Ridge", `celeste_rl/levels/`), designed to mirror the
  *mechanic progression* of a first chapter (running/jumping → walls → spikes → first dash →
  refill orbs → springs → crumble blocks → climbing chimneys → finale). All layouts and art are
  original; no assets or levels of the commercial game are used or reproduced.
* **RL algorithms** (`celeste_rl/algos/`):
  * `ppo.py` – PPO (CleanRL-style) with a room curriculum, momentum-carrying arrival-state starts,
    truncation bootstrapping, optional behaviour-cloning warm start and demonstration-state resets.
  * `pqn.py` – PQN (Gallici et al. 2024): Q(λ) with LayerNorm, no replay buffer / target network.
  * `goexplore.py` – Go-Explore phase 1 adapted to speedrunning: each cell keeps the state reached in
    the fewest in-game frames, so exploring also optimises time.
  * `polish.py` – frame-level local search over a finished run (TAS-style re-timing of inputs).
  * `../search.py` – a beam-search planner used to validate rooms (non-learning reference).
* **Tools**: `tools/check_level.py` (validate/preview rooms), `tools/render_run.py` (mp4 of a run),
  `tools/splits.py` (per-room split times), `tools/export_tas.py` (CelesteTAS-format input file).
* **Gymnasium env** (`celeste_rl/gym_env.py`): `CelesteSimEnv(room=3, reward_mode="shaped")`, with the same
  conventions as the MockRoom in `notebooks/algo_bench.ipynb`: pure-time or potential-shaped reward in in-game
  frames, death respawn with the clock running, and `get_state` / `set_state` savestates. Any discrete-action
  Stable-Baselines3 learner (PPO, A2C, DQN, sb3-contrib QR-DQN, ...) runs on it unchanged. It defaults to
  frameskip 4.
* **Tutorial**: `notebooks/tutorial/` is an eleven-notebook course, from Gymnasium basics through every method in
  this repo to re-running its results, with exercises and answers (see its README). Notebook 11 explains the
  real-game chapter search behind the 55.20 s run.
* **Notebooks**: `notebooks/algo_bench.ipynb` (PPO / DQN / QR-DQN on CartPole and MockRoom) and
  `notebooks/celeste_sim_bench.ipynb` (the same learners on simulator rooms: 127 runs, including room-5 arms
  that start episodes from Go-Explore's savestates with uniform restarts or a backward curriculum). The runner is
  `scripts/sb3_bench.py`, and `scripts/sb3_route_eval.py` shows which part of a room a saved policy has learned.
  The run CSVs are in `report/sb3_bench/`. Run the `scripts/` entry points from the repo root with
  `PYTHONPATH=$PWD`.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy torch imageio imageio-ffmpeg matplotlib pillow
python -m tests.test_physics                      # mechanics sanity checks
python -m celeste_rl.tools.check_level celeste_rl/levels/rooms_b1.py --beam 800
python -m celeste_rl.algos.goexplore --run_dir runs/ge --max_seconds 3600
python -m celeste_rl.algos.ppo --run_dir runs/ppo --total_steps 50000000
python -m celeste_rl.algos.ppo --run_dir runs/ppo_demo --demo runs/ge/demo.npz --bc_steps 2000
python -m celeste_rl.algos.polish --run runs/ge/best.json --out runs/polish/best.json --seconds 900
python -m celeste_rl.tools.render_run --run runs/polish/best.json --out best.mp4
```

The C library compiles automatically on first import (gcc, `-ffp-contract=off` to keep float
semantics close to the original game's).

## Action / observation spaces

* Actions: `Discrete(72)` = horizontal {-1,0,1} × vertical {-1,0,1} × jump × dash × grab
  (held buttons; presses are detected by the simulator, as in the game). Default frameskip 2 for the
  custom algorithms (PPO, PQN, Go-Explore, beam search), 4 for the Gymnasium env and the SB3 bench.
* Observations (1070-d): 48 player scalars (position, sub-pixel, speed, dashes, stamina, state,
  all movement timers, geodesic distance-to-exit and its gradient), a room one-hot, and a 15×11
  tile window around the player (solid / spike / orb / spring / crumble / exit channels).
* Reward: geodesic progress (pixel-level Dijkstra distance field to the exit, summed over remaining
  rooms) − time penalty per frame + room bonus + finish bonus − death penalty.

See `REPORT.md` for results.
