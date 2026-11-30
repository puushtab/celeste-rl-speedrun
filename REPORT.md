# Speedrunning a Celeste-like chapter with RL — report

**Headline.** On our 14-room chapter, simulated with Celeste's movement rules, the best run is
**31.025 s in-game time (1825 frames), deathless**, well under the 60 s target. It was found by
Go-Explore (an RL exploration algorithm that exploits save-states) plus frame-level polishing.
A **neural PPO policy** trained from Go-Explore's run with behaviour-cloning regularization
completes the whole chapter by itself in **31.484 s (1852 frames), deathless**. In a final
check of 64 *sampled* (stochastic) runs, 63 finished deathless and 62 were under 60 s. Pure RL from scratch (PPO, PQN, PPO with a count-based
exploration bonus) never gets past room 5 in 20–25 M steps. In a 127-run single-room bench (section 4b),
Stable-Baselines3 DQN and QR-DQN learn rooms 1 and 4 with a shaped reward. Room 5 stays unsolved, even when
training episodes start from Go-Explore's states.

> Scope: this is **not** the commercial game. Celeste is a paid game that cannot be downloaded or
> run in this Linux container (no copy, no Windows/.NET runtime, no display/GPU). We rebuilt the
> game's *movement mechanics* from public documentation and built an **original** chapter whose
> mechanic progression mirrors a first chapter. The last section explains how to carry this to
> the real Forsaken City with your own copy (Everest + CelesteTAS).

## 1. Environment

`celeste_rl/csrc/sim.c` is a deterministic, batched C simulator. Each environment is a 716-byte
plain struct, which allows exact save and restore.

| Aspect | Implemented as in the real game |
|---|---|
| Timing | Fixed 60 fps step (dt = 0.0166667). The in-game timer adds **0.017 s per non-frozen frame**; freeze frames are excluded (so sub-60 s means ≤ 3529 frames). Room transitions cost 40 frames; deaths about 2 s. |
| Movement | Run 90 px/s (accel 1000, reduce 400, ×0.65 in the air), gravity 900 with half-gravity at the apex, fast-fall to 240, jump −105 with 0.2 s variable jump, 0.1 s coyote time, 0.08 s input buffer (only while the button is held), sub-pixel remainders with round-half-even, pixel-step collisions. |
| Dash | 8 directions at 240 px/s. Press frame, then 3 freeze frames, then the direction is read, then 10 dash frames and an end frame (160 px/s; up ×0.75). Includes horizontal speed retention, 0.2 s cooldown, refill on ground after 0.1 s, corner correction, floor snap and dash-attack window. |
| Tech | Super (260), hyper (325, −52.5), wavedash, ultra (×1.2 on landing), wall jump (130, forced move 0.16 s), wall bounce (170, −160, 5 px check), climb jump with wall-boost refund, climb hop, wall-speed retention, upward corner correction (4/5 px). |
| Climbing | 110 stamina, up 45.45/s, still 10/s, climb-jump 27.5, tired below 20, slip and hop rules. |
| Objects | Floor springs (−185, refill, X speed zeroed), dash-refill orbs (2.5 s respawn, 3 freeze frames), crumble blocks, directional spikes tested against the 8×9 hurtbox, bottomless pits. Room transitions follow the up/side rules (an up exit forces a jump). |

**Missing vs. the real 1A:** traffic-light (zip-mover) blocks, falling platforms, dash blocks,
jump-throughs, moving solids and lift boost. Transition and death durations are approximations.

**Observation** (1070 numbers): 48 player scalars (every movement timer, the geodesic
distance-to-exit and its gradient), a one-hot room id, and a 15×11 tile window.
**Actions:** Discrete(72) held-button combinations, frameskip 2.
**Reward:** geodesic progress (a pixel Dijkstra field, summed over the remaining rooms), minus
0.01 per frame, plus 1 per room, plus 5 at the finish, minus 2 per death.

## 2. The chapter ("Lantern Ridge", 14 original rooms)

Rooms progress through: run and jump → wall climb → spikes → first mandatory dash → orb chains
over spike pits → springs → orbs plus chimney → relay → crumble causeway → spiked chimney →
crumble stair → fast gauntlet → tall ascent → summit. See `report/chapter_overview.png`. Every room
was validated by the beam-search solver.

## 3. Methods compared

| Method | What it is |
|---|---|
| Beam-search planner | Non-learning reference: beam 1500 per room, from rest. |
| PPO (scratch) | CleanRL-style PPO, 256 envs × 128 steps, γ 0.995, GAE 0.95, room curriculum and momentum-carrying start states. |
| PQN (scratch) | Parallelised Q-learning (Gallici et al. 2024): LayerNorm, Q(λ = 0.65), no replay buffer or target network. |
| PPO + count bonus | PPO with a β/√N(cell) exploration bonus (#Exploration, Tang et al. 2017). |
| **Go-Explore** | Ecoffet et al. 2021, phase 1. A cell archive over (room, tile, dashes, vx bucket, climbing) that **keeps the fastest-reached state per cell**, so exploring also optimizes time. Random exploration with action holds. |
| Polish | Frame-level local search over a finished run (re-time, delete, duplicate or toggle inputs), with exact re-simulation. |
| **Go-Explore → PPO** | Phase 2: behaviour-clone the Go-Explore run, then PPO with demo-state resets and an annealed BC auxiliary loss. Output is a neural policy that plays the chapter on its own. |

## 4. Results (4 CPU cores, no GPU)

| Method | Compute | Full-chapter result | In-game time |
|---|---|---|---|
| **Go-Explore + polish** | 60 min + 25 min | finished, 0 deaths | **31.025 s** (1825 f) |
| Go-Explore (seed 1) | 60 min, 1.4 B sim steps | finished, 0 deaths | 31.484 s (1852 f) |
| Go-Explore (seed 2) | 30 min, 0.7 B sim steps | finished, 0 deaths | 32.470 s (1910 f) |
| Go-Explore, first finish | **8.6 s**, 3.4 M steps | finished | 57.63 s (3390 f) |
| **PPO from Go-Explore demo (neural policy)** | demo + 30 M PPO steps (52 min) | greedy finishes, 0 deaths; 63/64 sampled runs finish | **31.484 s** (1852 f) |
| Beam-search planner (per room, from rest) | ~2 min | finished | 50.065 s (2945 f) |
| PPO from scratch | 25 M steps, 35 min | stuck in room 5 / 14 | — |
| PPO + count bonus | 25 M steps, 60 min | stuck in room 5 / 14 | — |
| PQN from scratch | 20 M steps, 27 min | stuck in room 3 / 14 | — |

A first Go-Explore → PPO attempt without the BC auxiliary loss (lr 3e-4) drifted away from the
demonstration route within 1 M steps and stopped finishing the chapter. The BC regularizer fixed
this. Within 30 M steps PPO made the route robust but did not find a faster line than its demo.

Videos: `report/videos/best_run_goexplore_polished.mp4` and `report/videos/neural_policy_greedy.mp4`.
The best run is also exported in CelesteTAS input format: `report/best_run.tas`.
Per-room splits of the best run are in `report/splits_best.json`. The agent found speedrun
technique by itself. Hyperdashes (325 px/s) appear in almost every room. Ultras reach 380 px/s,
and the max horizontal speed tops 340 px/s in several rooms. Many rooms take about 1 s, against
about 3 s (2.3–3.4 s) for the planner.

**Why from-scratch RL fails.** Room 5 asks for a jump, a dash to an orb, another dash under spiked
stalactites, then an up-dash over a spiked pillar. A random policy almost never strings these
together, and the progress reward leads into the spikes. This is the classic hard-exploration
failure seen on Montezuma's Revenge. Go-Explore's "return then explore" with exact save-states
removes the problem. Its trajectory then lets PPO learn a robust closed-loop policy.

## 4b. Learner bench on single rooms (Stable-Baselines3)

`notebooks/celeste_sim_bench.ipynb` repeats the `algo_bench.ipynb` protocol on real rooms of the simulator. It
uses Stable-Baselines3 PPO, DQN and QR-DQN with the notebook's settings ([128, 128] networks, γ 0.995), wrapped
by `celeste_rl/gym_env.py`, frameskip 4. Every run has 20 greedy evaluations from the room's spawn. There are 5
seeds for PPO and DQN and 3 for QR-DQN, which runs at about 180 steps/s on one CPU core, against about 760 for
DQN and 1100 for PPO. The runner is `scripts/sb3_bench.py`, with 127 runs in total. The runs are deterministic: re-running 23 of them reproduced every evaluation exactly.

| Room | Reward, budget | PPO | DQN | QR-DQN | Go-Explore / beam |
|---|---|---|---|---|---|
| 1 trailhead | pure time, 60k | 0/5 | 2/5 (196 f) | 3/3 (224 f) | 68 f split / 176 f |
| 1 trailhead | shaped, 150k | 5/5 (87 f) | 5/5 (76 f) | 3/3 (75 f) | 68 f split / 176 f |
| 4 windgap | pure time, 60k | 0/5 | 3/5 (185 f) | 0/3 | 74 f / 172 f |
| 4 windgap | shaped, 150k | 0/5 | 5/5 (96 f) | 3/3 (89 f) | 74 f / 172 f |
| 5 cinder span | pure time, 60k / shaped, 150k | 0/5, 0/5 | 0/5, 0/5 | 0/3, 0/3 | 85 f / 160 f |
| 5 cinder span | + uniform restarts, 150k (both rewards) | 0/10 | 0/10 | 0/6 | |
| 5 cinder span | + backward curriculum, 150k | 0/5 | 0/5 | 0/3 | |
| 5 cinder span | + backward curriculum, 1M | 0/5 | 1/5 (480 f, once) | not run | |

Cells give the seeds that ever cleared from the spawn, and the best clear time in frames. All times exclude the
40-frame room transition. For rooms 4 and 5 the Go-Explore reference is a 150 s run on that room alone. For room 1
it is the room's split in the best chapter run (Go-Explore + polish), which also starts from rest.

* **Shaping makes rooms 1 and 4 learnable at this budget.** With the shaped reward, DQN and QR-DQN clear both
  rooms on every seed, and DQN 4/5 and QR-DQN 3/3 still clear at the last evaluation. None of the 26 pure-time
  runs on those rooms still clears at its last evaluation. Pure time had 60k steps against 150k. Compared at an
  equal 60k steps, shaped DQN and QR-DQN had cleared on 8/8 seeds in room 1 and 7/8 in room 4, against 5/8 and
  3/8 for pure time.
* **The off-policy learners beat PPO.** PPO clears room 1 later (median first clear at 67.5k steps, against 15k)
  and never clears room 4, which needs one precise jump-then-dash. The replay buffer keeps replaying the rare
  successes.
* **Learned lines are fast.** QR-DQN's best clears (75 f in room 1, 89 f in room 4) are 10-20 % slower than the
  Go-Explore references and 1.9-2.3× faster than the beam planner.
* **Room 5 is a wall for all three learners, even with Go-Explore's states.** Three arms start training episodes
  from the 53 savestates on Go-Explore's route through the room. *Uniform restarts* pick a random route state for
  half the episodes. The *backward curriculum* of Salimans & Chen (2018) starts near the exit and moves back as
  the learner succeeds. At 150k steps, none of the 39 runs clears from the spawn. Run greedily from every route
  state (`scripts/sb3_route_eval.py`), the 46 saved shaped-reward policies show what they learned: the end of
  the room. Within each learner, backward starts raise the route states cleared from 3-16 to 8-37 for DQN and
  from 2-3 to 12-25 for PPO. QR-DQN reaches 32-37 (its spawn-start policies were not saved). **None of the saved
  policies clears from any of the first 12 route states.** Those states cover a floor dash, a hyper and a
  down-right dash into a 3-tile gap between spikes. With 1M steps, the curriculum window stalls on that opening on
  7 of 10 runs (at state 6 on six, state 9 on one) and further up the route on the other three. At the end, 9 of the 10 policies clear from only 2-10
  route states, fewer than at 150k. One DQN seed clears from the spawn once, in 480 frames. Go-Explore, by
  contrast, first clears the room after 134k simulator frames, under a quarter of the 600k (150k steps) each
  150k-step shaped-reward run gets.

At these budgets, start states alone were not enough for the bench learners: they give the learner every
position on the route, but not the inputs that connect them. The full-chapter neural policy in section 4 did get
past room 5. A likely reason is that it also imitated Go-Explore's *actions*, through the BC warm start and the
BC auxiliary loss. No run isolates this, because that run also differs in learner, budget (30 M steps), frameskip
(2) and reward.

## 5. How this maps onto the real Forsaken City

Real-game reference numbers (community data, late 2026): 1A TAS **49.079 s** (2887 frames);
human IL world record **52.445 s**. Sub-1:00 is about TAS + 22 %, and roughly 120–200 runners
have done it. The route has 20 rooms and the chapter adds zip movers.

Path to the real game, using your own copy:
1. Install Everest and CelesteTAS. CelesteTAS replays `.tas` input files and exposes position,
   speed and state. Our action space is the same held-button set (L/R/U/D, J, X, G), and
   `celeste_rl/tools/export_tas.py` writes runs in that format.
2. Re-express the 1A rooms for training. Either read room tiles and entities from the game's map
   with a mod, or drive the real game through CelesteTAS's local HTTP interface (much slower).
   Add the missing entities (zip movers, falling blocks) to the simulator.
3. Run Go-Explore on simulator copies of the 1A rooms, then verify and repair the inputs in the
   real game with CelesteTAS save-states (frame-level polish against the real engine).
4. Optionally robustify with PPO (phase 2) for a closed-loop policy.

## 6. Reproduce

See `README.md`. Main commands:

```bash
python -m celeste_rl.algos.goexplore --run_dir runs/ge --max_seconds 3600
python -m celeste_rl.algos.polish --run runs/ge/best.json --out runs/polish_ge/best.json --seconds 1500
python -m celeste_rl.algos.ppo --run_dir runs/ppo_demo_bc --demo runs/ge/demo.npz --bc_steps 3000 \
    --bc_coef 1.0 --bc_min 0.05 --demo_prob 0.8 --lr 1e-4 --ent_coef 0.002 --total_steps 30000000
python -m celeste_rl.tools.render_run --run runs/polish_ge/best.json --out best.mp4
# single-room learner bench (section 4b); pip install stable-baselines3 sb3-contrib gymnasium pandas
export PYTHONPATH=$PWD   # the scripts/ entry points import celeste_rl
python -m celeste_rl.algos.goexplore --run_dir runs/ge_room3 --start_room 3 --target_room 4 --max_seconds 150 --threads 1 --log_every 1000
python -m celeste_rl.algos.goexplore --run_dir runs/ge_room4 --start_room 4 --target_room 5 --max_seconds 150 --threads 1 --log_every 1000
python scripts/sb3_bench.py --workers 4
python scripts/sb3_bench.py --rooms 4 --modes time_restart shaped_restart shaped_backward --workers 4
python scripts/sb3_bench.py --rooms 4 --modes shaped_backward_1M --algos DQN PPO --workers 4 --out runs/sb3_1M --save_models
# route evaluation of saved policies (re-running 23 room-5 runs with --save_models reproduced them exactly)
python scripts/sb3_bench.py --rooms 4 --modes shaped --algos PPO DQN --out runs/sb3_route --save_models
python scripts/sb3_bench.py --rooms 4 --modes shaped_restart shaped_backward --out runs/sb3_route --save_models
python scripts/sb3_route_eval.py --dir runs/sb3_route --room 4
python scripts/sb3_route_eval.py --dir runs/sb3_1M --room 4
```
