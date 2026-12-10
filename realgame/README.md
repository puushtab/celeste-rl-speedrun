# Real-game backend

Trains and evaluates agents in the commercial game (your own copy), instead of the C simulator.

```
Python env (celeste_rl/realgame)  <-- TCP 127.0.0.1:32290 -->  CelesteRLBridge mod inside Celeste
```

The mod hooks the game loop. While a client is attached, the game only advances when the
client asks: the client sends the held buttons and a frame count, the mod runs exactly that
many game frames and replies with the player's state. The keyboard and the window focus are
not used, so the game can sit in the background.

## Setup (Windows)

1. Celeste with [Everest](https://everestapi.github.io/) installed.
2. Close the game, then build and install the mod. No .NET SDK is needed, the script uses the
   C# compiler that ships with Windows:
   ```powershell
   powershell -ExecutionPolicy Bypass -File realgame\mod\build.ps1
   ```
   Pass `-Game <path>` if Celeste is not in the default Steam folder.
3. Start Celeste and leave it on the title screen. `log.txt` in the game folder shows
   `[RLBridge] Listening on 127.0.0.1:32290`.
4. From the repo, with `PYTHONPATH` set to the repo root:
   ```bash
   python scripts/realgame_smoke.py          # connect, reset, determinism check, speed
   python scripts/realgame_dqn.py --room 1   # SB3 DQN on Forsaken City room "1"

   python scripts/realgame_search.py --room 1 --seconds 90 --out runs/realgame_search_room1
   python scripts/realgame_watch.py --run runs/realgame_search_room1/best.json --video best_room1.mp4
   python -m celeste_rl.realgame.export_tas --run runs/realgame_search_room1/best.json --out best_room1.tas
   ```
   `realgame_search.py` is a small Go-Explore that restores states by replaying inputs (the game
   is deterministic from a room reset). `realgame_watch.py` plays a run, a DQN policy or a random
   agent at normal speed, and can film the 320x180 gameplay buffer to an mp4. The exported
   `.tas` replays in CelesteTAS (checked for room "1").

When the client disconnects, the game goes back to normal keyboard control. Runs use the
debug save slot, not your save files.

## Setup (Linux, Slurm cluster, headless)

Tested on Rocky 8.10 compute nodes (glibc 2.28, no root, no GPU) with the Steam build of Celeste
1.4.0.0, Everest stable 1.6722.0, CelesteTAS 3.47.1 and SpeedrunTool 3.29.7. A run found on
Windows replays to the same chapter time on Linux. Everything lives in one folder, `~/celeste`
(`CELESTE_ROOT`), so it is easy to remove.

1. **Game.** SteamCMD is a 32-bit program; on nodes without 32-bit libraries run Valve's
   `steamcmd_linux.tar.gz` inside a 32-bit container
   (`apptainer pull --arch 386 debian-i386.sif docker://i386/debian:bookworm-slim`, bind the host's CA
   bundle to `/etc/ssl/certs/ca-certificates.crt`). Then, typing the Steam login yourself:
   `steamcmd +@sSteamCmdForcePlatformType linux +force_install_dir ~/celeste/game +login USER +app_update 504230 validate +quit`
2. **Everest and mods.** Unzip `main.zip` of the Everest release into `~/celeste/game`, run
   `./MiniInstaller-linux` there, and put `CelesteTAS.zip` and `SpeedrunTool.zip` in `Mods/`.
3. **Bridge mod.** With a .NET 8 SDK (`dotnet-install.sh --channel 8.0 --install-dir ~/celeste/dotnet-sdk`):
   `DOTNET=~/celeste/dotnet-sdk/dotnet realgame/mod/build.sh`
4. **Container.** The game's libraries need glibc 2.34, and the Steam build quits unless a signed-in
   Steam client runs next to it, so both run in one container with Xvfb and Mesa's software OpenGL:
   `apptainer build ~/celeste/container/celeste-steam.sif realgame/linux/celeste-steam.def`
5. **Run.** From the repo root:
   ```bash
   COOP=16,16,16 sbatch -p PARTITION -c 96 --mem=176G -t 24:00:00 \
       --export=ALL,N=48,HOURS=22,OUT_BASE=/path/on/scratch realgame/linux/search_job.sh
   ```
   The job starts Xvfb and Steam, waits for Steam to be signed in, starts N game instances (ports
   32290, 32291, ... through `CELESTE_RL_PORT`, one save folder each), then `strategy.sh` starts the
   searches. By default all instances form one cooperative group (`scripts/realgame_parallel.py`):
   they search the same room from the same entry state, share every faster exit, and move to the
   next room together. `COOP=16,16,16` makes three groups; each pass of a group starts from the best
   verified run of the whole job. Instances left over run independent `scripts/realgame_chapter.py`
   searches. A preempted job is requeued and resumes from what it saved.
   If the job's output says Steam is waiting for a login, run `realgame/linux/steam_login.sh` on the
   login node: it asks for the account name, the password (typed into the Steam window, never stored)
   and the Steam Guard code. The saved login was then reused on other nodes without asking again.
   `python scripts/realgame_collect.py <out>` prints one line per search and the best run.

   First run of this job (48 instances in three groups of 16, seeded from an 81.35 s run): the first
   pass of one group gave a verified 68.63 s run after 35 minutes, and the best verified run was
   59.52 s after 8 hours, 58.50 s after 14.5 hours, 57.58 s after 17 hours, 57.00 s after
   22.5 hours, 55.96 s after 31.5 hours and 55.20 s after 50 hours
   (`report/realgame/results/chapter1_best.json`; condensed search logs in `chapter1_cluster_log.txt`
   and `chapter1_combined_log.txt`). The job was preempted once on the way and resumed by itself.
   A second job of 64 instances, started from the 55.20 s run on 9 Dec, gave 55.08 s after
   14.5 hours (two preemptions on the way).

Files in `realgame/linux/`: `incontainer.sh` (runs a command in the container, with
`~/celeste/steamhome` as home so Steam cannot read the real one), `steam_session.sh` (Xvfb + Steam),
`game_instance.sh` (one game), `strategy.sh` (which searches run on which instances),
`screenshot.sh` (PNG of the virtual display, for debugging).

Limits: all instances of a job share one node, because a Steam account can run the game on one
machine at a time. One instance uses a little over one core and 1.5 to 1.8 GB; give it 2 Slurm CPUs
(hardware threads). Measured on a Xeon Gold 6230 node: about 1,800 game frames/s for the random agent
of `realgame_smoke.py`, 4,500 frames/s when replaying a run, 23 search iterations/s (Windows laptop: 26).

## Chapter search

`scripts/realgame_chapter.py` searches a whole chapter with one game instance (Windows or Linux);
`scripts/realgame_parallel.py` is the cooperative version for several instances (Linux only, it
forks). The method is written out in full in [SEARCH.md](SEARCH.md): cells, archive, selection
weights, input polishing, budgets, and how a run is chained and checked.

```bash
python scripts/realgame_chapter.py --area 1 --final end --hours 8 --window 2     --route 1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end     --seed_from report/realgame/results/chapter1_best.json --out realgame/runs/chapter1
```

- `--cost timer` (both scripts) minimises the frames the chapter timer counts instead of the frames
  played; `realgame_parallel.py` also has `--time_pick`, `--speed_cells` and `--macros P`
  (see [UPDATES.md](UPDATES.md)).
- `--window 2` searches the rooms two at a time (sliding window), so that the way a room is left
  is optimised for the next room, and picks cells by expected total time as well as by path
  distance. Without it the rooms are searched one by one.
- The room map knows fake walls, dash blocks, crumble platforms, falling and moving blocks
  (see "Cell kinds" below). `python scripts/realgame_test_solids.py` checks this against the
  running game: it lists the exits whose distance changes and runs a search to those that only
  the new map reaches (in 1A: three side rooms behind dash blocks, reached in 2 to 10 s).
- Best run of chapter 1 so far: **55.08 s** (3488 frames played, 0 deaths), from the cluster job,
  in `report/realgame/results/`. It needs the bridge mod 0.3 (second jump key, crouch dash). The
  world record is 52.309 s. What was changed in the search and
  what each change gave is logged in [UPDATES.md](UPDATES.md). On a laptop, four full passes of the two-room window search started
  from the 57.58 s run (about an hour each) found nothing faster; the log is
  `report/realgame/results/chapter1_laptop_log.txt`.
- `scripts/realgame_ppo.py` trains a PPO policy on the real game from a run of the search
  (cloning, then PPO from states of the run); it replays the run it is given, and has not found a
  faster chapter by itself.

## Python API

```python
from celeste_rl.realgame.gym_env import CelesteRealEnv
env = CelesteRealEnv(room="1", frameskip=2, reward_mode="shaped", draw_every=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`draw_every=0` skips rendering (fastest), `1` draws every frame so you can watch. Actions are
the simulator's `Discrete(72)` held-button set. See the module docstring for the reward and
the observation.

## Protocol

One text line per request, one JSON line per reply.

| Request | Effect |
|---|---|
| `hello` | take control; replies with the mod version and whether every button has a keyboard binding |
| `step <mask> <n>` | hold the buttons in `mask` for `n` frames (L=1 R=2 U=4 D=8 Jump=16 Dash=32 Grab=64; mod 0.3: second jump key=128, second dash key=256, crouch dash keys=512 and 1024), reply with the state |
| `reset <area> <room or -> [fast or full]` | `fast`: kill and respawn in the current room. `full`: reload the chapter at that room |
| `state` | room, timer, deaths, completed flag, player position, speed, dashes, stamina, state |
| `grid` | solid cells of the current room on the 8 px grid (`rows`), and what each cell is (`kinds`, below) |
| `entities` | type, hitbox and planner `kind` of every collidable entity in the room |
| `rooms` | name and bounds of every room of the chapter |
| `draw <n>` / `budget <ms>` | rendering rate and time slice per window update |
| `pace <0 or 1>` | 1 = one game frame per window update: normal speed, every frame drawn |
| `record <path or ->` | start or stop writing raw gameplay frames (use with `pace 1`) |
| `release` / `close` | give the inputs back to the player |

## Known limits

* No savestates yet, so every episode starts at a room's spawn point. Go-Explore and the
  polish step need them; Speedrun Tool's savestates are the planned route.
* The env reads a room's tiles and spikes once. Moving blocks are seen where they were at reset.
* One env per game instance (see the Linux setup for several instances). Measured on a laptop CPU with rendering off: about 2,500 game
  frames per second (about 45x real time). The C simulator is much faster and batched.
* A CelesteTAS playback that is still active or paused at its end freezes the game for the
  bridge too. Stop it (Right Ctrl in the game) before connecting.
* Inputs are injected as the first keyboard key bound to each action; Grab must be in Hold mode.

### Cell kinds (mod 0.2+)

`grid` also returns `kinds`, one character per cell, so a planner can tell walls it may get
through from walls it may not:

| kind | meaning | `RoomMap` distance |
|---|---|---|
| `#` | static tiles | wall |
| `E` | other entity solid (gates, barriers, non-dashable dash blocks...) | wall |
| `.` | free | 8 px per cell |
| `W` | fake wall: drawn as tiles, not solid (hidden passages) | free |
| `J` | jump-through ledge | free |
| `D` | dash block, breaks when dashed into | +8 px |
| `C` | crumble platform | +16 px |
| `F` | falling block | +16 px |
| `M` | moving block (zip, swap, move, Kevin, bounce) | +24 px |
| `R` | dream block | +4 px |

`state` carries `breakables`: dash blocks, solid crumble platforms and untriggered falling
blocks still standing. It changes exactly when one breaks or falls, and the chapter search puts it
in its cell key, so a spot reached after breaking a wall is a new cell. `RoomMap(...,
passable=False)` gives back the old behaviour where every solid is a wall.
