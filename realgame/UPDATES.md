# Chapter 1 search: updates and results

What was changed in the search, when, and what each change gave. The method itself is in
[SEARCH.md](SEARCH.md); this file is the log of what was added on top and of the runs.

## Target

Forsaken City A-side, "Clear", timed by the in-game chapter timer.

| | chapter timer |
|---|---|
| World record (human, speedrun.com) | **52.309 s** |
| Best run of this search (verified from a fresh chapter load) | see the table below |

Source of the record: <https://www.speedrun.com/celeste/runs/y61p4rqm>, read through the public
API (`https://www.speedrun.com/api/v1/leaderboards/o1y9j9v6/level/ywe5zq7w/7dgr144k?top=3`) on
2026-12-06. Second and third on that board: 52.445 s and 52.547 s.

## What a run is allowed to be

- A run is a list of button inputs, one mask per frame, played from a fresh load of the chapter.
- Its time is the chapter timer the game itself reports at the end. Nothing in the game is
  modified: no physics, timer or state edits. Savestates are used while searching (to return to a
  room's entry), never in the run that is timed.
- Every run kept as "best" was replayed from a fresh chapter load on two game instances and
  completed the chapter with the same timer and 0 deaths.
- No inputs come from an existing run or TAS. The only outside knowledge is the list of technique
  patterns in "Technique macros" below.

## What the chapter timer counts

Measured on the 57.069 s run by reading the timer at every room change:

- The timer advances 0.017 s per counted frame. A dash freezes the game for 3 frames, and the
  timer does not count them. That run plays 2853 frames inside the rooms, of which 2615 are counted.
- Each of the 19 room transitions costs 39 counted frames (741 in all), whatever the inputs.
- So the record, 52.309 s = 3077 counted frames, leaves about 2336 for the rooms: about 280 fewer
  than that run (10.7 %).
- 14 of the 19 transitions go up, and an up-transition resets the speed to (0, -105): the speed a
  room is left with matters only for the 5 sideways ones.

Until 2026-12-07 the search minimised the frames played, so it charged every dash 3 frames that a
chapter time does not contain.

## Updates

### 2026-12-07

| Update | Option | Where |
|---|---|---|
| Minimise the chapter timer, not the frames played | `--cost timer` | `realgame_parallel.py`, `realgame_chapter.py --window 2` |
| Cell choice by estimated total time of a run through the cell (the window search's rule) | `--time_pick` | `realgame_parallel.py` |
| Speed in the cell key | `--speed_cells` | `realgame_parallel.py` |
| Technique macros in the exploration | `--macros P` | `realgame_parallel.py` |
| Window search run as part of the cluster job, each pass from the job's best run | `window.sh` on the node | cluster only |
| Runs ranked by chapter timer | | `realgame_collect.py` |

**Timer objective.** The cost of a route is the number of counted frames between the room's entry
state and its exit, read from the game (`time` in the bridge's state). Runs are compared by their
chapter timer. A run that was built in the old unit is replayed once so that its rooms are
re-measured; routes of older passes in the library are converted with an estimate (3 frames less
per dash, a dash being a fresh press of the dash button at least 15 frames after the previous one,
6 at most per room) and are measured exactly when they are tried.

**Time-based cell choice.** Same rule as section 4.4 of SEARCH.md, in the cooperative room search:
half of the weight is the distance weight, the other half is `exp(-(f - f_min) / 15) / sqrt(visits + 1)`
with `f` = cost to reach the cell + estimated cost from it to the exit. On the best route the
estimate is the route's own remaining cost; elsewhere it is path length over 1.25 times the best
route's average speed.

**Speed cells.** The cell key gets the horizontal speed in 5 bands and "moving up fast", so a state
that arrives a little later but much faster is no longer thrown away.

**Technique macros.** With probability P an exploration step is the inputs of a known technique,
with random direction and timing, instead of one random input: hyper dash, super dash, wave dash,
wall bounce, up-forward dash then jump, jump then dash. This is knowledge about the game put in by
hand. The patterns are generic (which buttons, in which order); where and when they are used is
found by the search.

**Window search on the cluster.** 16 instances each run `realgame_chapter.py --window 2 --cost timer`,
one pass per start; before each pass the instance takes the best verified run of the whole job.
What a window pass gains is seen by the cooperative groups (they read every `best.json` of the job).

### 2026-12-06

| Update | Option | Where |
|---|---|---|
| Cooperative search: N instances on the same room, every improvement shared | | `realgame_parallel.py` |
| Keep an exit only if the known inputs of the next rooms still work after it | `--lookahead`, `--break_gain` | `realgame_parallel.py` |
| Combine rooms of different verified runs | `--share` | `realgame_parallel.py` |
| Library: room routes of every pass, repaired when they fail, runs of 2 to 5 rooms transplanted | `--library` | `realgame_parallel.py` |
| Budgets per room that grow with the passes | `--max_scale`, `--first_scale` | `realgame_parallel.py` |
| PPO on the real game from a run of the search | | `realgame_ppo.py` |

The PPO policy replays the run it is trained from. In about five hours on 16 instances it sampled
one room exit a frame faster than the search's, which did not fit the next room's inputs.

## Results

Best verified run of the cluster job, by time of day on the cluster (64 instances on one node:
three cooperative groups of 16, and 16 more used for tests, PPO and then the window search).
Every line is a `NEW BEST` line of `report/realgame/results/chapter1_cluster_log.txt`.

| When | Chapter timer | Frames played | What the searches ran |
|---|---|---|---|
| 12-06 13:35 | 58.990 s | 3725 | cooperative search, next rooms' inputs kept (from 13:08) |
| 12-06 18:38 | 58.310 s | 3676 | + routes of the other searches tried at the start of each room (from 18:02) |
| 12-06 19:38 | 57.579 s | 3630 | a group started from the laptop's 57.58 s window-search run |
| 12-06 19:50 | 57.545 s | 3628 | + library (from 19:49) |
| 12-06 21:18 | 57.511 s | 3623 | library |
| 12-06 22:00 | 57.426 s | 3615 | library |
| 12-06 23:01 | 57.375 s | 3612 | library |
| 12-07 00:05 | 57.256 s | 3608 | library |
| 12-07 00:18 | 57.069 s | 3594 | library |
| 12-07 01:10 | 57.001 s | 3590 | library |
| 12-07 01:35 | 56.899 s | 3584 | first pass with `--cost timer --time_pick --speed_cells --macros 0.15` (14 s per room, 6 minutes) |
| 12-07 01:59 | 56.831 s | 3580 | the three cooperative groups with these options (restarted between 01:37 and 01:39) |
| 12-07 02:17 | 56.814 s | 3579 | same |
| 12-07 04:53 | 56.423 s | 3556 | same |
| 12-07 05:48 | 56.236 s | 3551 | same |
| 12-07 06:31 | 56.083 s | 3550 | same |
| 12-07 07:24 | 56.066 s | 3549 | same |
| 12-07 07:44 | 56.049 s | 3548 | same |
| 12-07 08:15 | 55.998 s | 3545 | same |
| 12-07 08:56 | 55.981 s | 3544 | same |
| 12-07 09:54 | 55.964 s | 3543 | same |

The run and its log are in `report/realgame/results/` (`chapter1_best.json`, `chapter1_best.tas`,
`chapter1_cluster_log.txt`).

## Not done

- The room route is still fixed.
- Uncertainty-guided tree search (arXiv 2603.22273) is not implemented. The rooms are already
  solved; what is missing is time, and that method is about reaching states at all.
- The window search still keys its cells without speed and has no macros.
