# Tutorial: reinforcement learning for a Celeste-like speedrun, from scratch

Eleven notebooks that take you from "what is a Gymnasium env" to re-running this repo's results yourself. Each one
explains the ideas and the maths, runs the repo's real code on a laptop CPU, and has exercises with tests and
quiz questions. Reference answers are in an **Answers** section at the end of every notebook.

| # | Notebook | What you learn | Runtime* |
|---|---|---|---|
| 01 | `01_gymnasium_fundamentals.ipynb` | the env API, `terminated` vs `truncated`, spaces, wrappers, writing and checking your own env | < 1 min |
| 02 | `02_rl_foundations.ipynb` | MDPs, returns, Bellman equations, value iteration, Q-learning, λ-returns, potential-based shaping, why exploration is hard | ~1 min |
| 03 | `03_the_simulator.ipynb` | `sim.c` / `sim.py`: ASCII rooms, held-button actions, 716-byte savestates, in-game time rules, distance field, the 1070-d observation, building a room | < 1 min |
| 04 | `04_celeste_gym_env.ipynb` | `CelesteSimEnv` rewards checked against a planner, deaths and truncation, savestates, the bench's restart wrappers, `VecEnv` and the room curriculum | < 1 min |
| 05 | `05_value_based_dqn_qrdqn_pqn.ipynb` | DQN from scratch, SB3 DQN and QR-DQN on a room, quantile regression, the repo's PQN | ~3 min |
| 06 | `06_policy_gradients_ppo.ipynb` | policy gradients, GAE, PPO from scratch, SB3 PPO on a room, the repo's PPO | ~4 min |
| 07 | `07_search_beam_goexplore.ipynb` | beam search, detachment and derailment, Go-Explore (room 5 and the whole chapter) | ~2 min |
| 08 | `08_polish_and_phase2.ipynb` | polish (local search on inputs), open-loop vs closed-loop, behaviour cloning, phase-2 PPO, the shipped 31.484 s policy | ~5 min |
| 09 | `09_reproducing_the_results.ipynb` | the CLI tools, re-checking REPORT.md's numbers, one bench job, the full reproduction plan, which method when | ~6 min |
| 10 | `10_the_real_game.ipynb` | the real-game backend: the CelesteRLBridge Everest mod's hooks, the socket protocol, button masks, the room map, savestates, driving the game by hand (live cells need the game; off by default) | < 1 min |
| 11 | `11_the_chapter_search.ipynb` | how the 55.20 s run of the real chapter was found: Go-Explore per room, polishing, chaining and the full replay, protecting the next rooms, the two-room window, several searchers and the library, timer cost and the other options, the extra buttons, the TAS-seeded search, uncertainty descents, the results. Runs on a toy game with the bridge's interface; the real game is not needed | ~1.5 min |

\* measured on a 16-thread Windows laptop CPU, no GPU. Set the environment variable `TUTORIAL_QUICK=1` before
starting Jupyter for tiny budgets (a smoke test that every cell runs; the results are then meaningless).

## Setup

From the repo root (Windows PowerShell; see the main README for Linux/macOS):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy torch imageio imageio-ffmpeg matplotlib pillow pandas gymnasium stable-baselines3 sb3-contrib jupyter
jupyter lab notebooks/tutorial
```

The simulator compiles itself with `gcc` on first import (on Windows, a MinGW-w64 gcc on `PATH`).

## How the notebooks work

* Run them **in order**: 08 reuses the Go-Explore run that 07 writes to `runs/tutorial/ge_chapter/` (and
  re-creates it if missing). Everything a notebook writes goes under `runs/tutorial/` (git-ignored).
* Each notebook finds the repo root itself and makes it the working directory, so paths such as
  `report/...` resolve exactly as they do for the scripts.
* **Exercises** are functions whose body is `raise NotImplementedError`. Write the body, then run the test cell
  under it: it prints `[PASS]`, `[FAIL]` with the reason, or `[TODO]`. Unfinished exercises never stop the notebook.
  When a later demo needs an exercise's function, it uses yours if it passes the tests, and the reference one from
  `solutions.py` otherwise (it says which).
* **Quiz** questions come at the end of each notebook, answers in collapsible blocks under **Answers**.
* `tutorial_utils.py` holds the small helpers (`setup`, `check`, `LineRunner`, `fresh_sim_env`); `solutions.py`
  holds the reference answers that later cells depend on. Try the exercises before opening it.
