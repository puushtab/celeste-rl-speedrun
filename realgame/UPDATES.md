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

### 2026-12-09

**Bridge mod 0.3 in the main game folder.** `~/celeste/game/Mods/CelesteRLBridge/CelesteRLBridge.dll`
is now the mod 0.3 (the same file as `realgame/mod/bin` and `~/celeste/game_fw`); the file of
before is kept as `~/celeste/game/Mods/CelesteRLBridge.dll.v01.bak`. Every instance started by
`search_job.sh` can now replay the 55.199 s run and use the second jump key and the crouch dash.

**Cause of the game hangs of 7-8 Dec** (read in `new_31874558/logs/game_*.txt`). A savestate of
SpeedrunTool starts failing with `OverflowException` in `FMOD.Studio.HandleBase.GetHashCode()`
(reached through `SaveLoadAction.ReleaseEventInstances`), the mod then fails to recover, and some
time later the game stops answering. In three games read, the first failure came after 64,691,
95,668 and 96,656 saves, 2.5 to 3.2 hours after the start. Nearly all of these saves are the slot
`g` of the uncertainty descents: 118,357 of the 122,405 saves of one game. A game of the main
search made 40,651 saves and 3.46 million loads in 22 hours with no failure, so it is the saves
that count, not the loads. This is read from the logs of four games; no test was run to reproduce
it. In that same game the saves other than `g` were 4,048 in five hours, fewer per hour than in the
main search, so a window search without descents should stay far below these counts.

**Search relaunched: job 32437267** (output in `runs/32437267`, plan in its `plan.env`): 64
instances, 22 hours, all starting from the 55.199 s run and sharing their runs.

| Group | Instances | Search |
|---|---|---|
| 0, 1, 2 | 16 each | room by room (`realgame_parallel.py`), the three depths per room of 6-7 Dec, new seeds |
| 3 | 16 | two-room windows with the buttons of mod 0.3 (`realgame_gowu.py --window 2 --extra --gowu 0`); also reads the runs and room library of `runs/31874558` and `runs/new_31874558/combined` |

No uncertainty descents (they kept nothing on 7-8 Dec and their saves are what made the games
hang) and no search seeded from the TAS (no gain in 17 passes). Changes for this:
`strategy.sh` takes `COOP_SCRIPT_<g>` to run another script for one group, `search_job.sh` also
counts `realgame_gowu.py` as a running search, and a window pass with no instance left is abandoned
instead of ending the search with an error.

### 2026-12-10

**Best run: 55.080 s** (3488 frames played, 0 deaths), from job 32437267, replayed from a fresh
chapter load by all five groups. It is 7 frames faster than the 55.199 s run the job started from.
Per room against that run, in timer frames: room 2 113 (was 114), 3b 92 (95), 9 96 (97), 9b 103
(104), 11 158 (159), 12a 232 (234), and room 4 one frame slower, 86 (85). It presses the buttons of
mod 0.3 on 236 frames and uses nothing from the TAS.

Which group replayed each new time first (the times are ends of passes):

| When | Chapter timer | Frames played | Group |
|---|---|---|---|
| 12-09 17:31 | 55.182 s | 3494 | 3, two-room windows |
| 12-09 19:59 | 55.165 s | 3493 | 2, room by room |
| 12-10 00:33 | 55.148 s | 3492 | 1, room by room |
| 12-10 04:59 | 55.131 s | 3491 | 3, two-room windows |
| 12-10 05:51 | 55.114 s | 3490 | 0, room by room |
| 12-10 07:39 | 55.080 s | 3488 | 0, room by room |

**What the two options of 9 Dec gave, 12 hours after the switch: nothing that can be credited to
them.** No new time was first replayed by group 2 (finer speed bands, from 22:46) or by group 4
(three-room windows, from 22:49). Group 4 searched `6 + 6a + 6b` and `6a + 6b + 6c` in every pass,
up to 20 minutes per window and about 115,000 iterations each time, and the four rooms are still
played in 142, 144, 134 and 128 timer frames (the TAS: 109, 147, 99, 102). The exit of room 6 at
the top of its right edge was not found. The gains above are single frames in rooms the search was
already polishing, and the route is the same as before. The job ran on one node from 21:11 on 9 Dec
without another preemption, no instance stopped answering, and no log has an error.

### 2026-12-09, evening

**Paths of our run and of the TAS compared** (analysis only; files in `runs/new_31874558/tas/compare`,
which no search reads). Both were replayed on one extra game and recorded frame by frame. Our run of
55.165 s is 356 counted frames behind the TAS; 206 of them are in three places where the TAS goes
another way: room 12a (98 frames: straight up the left wall by chained wall jumps, path of 331 px
against 757), rooms 6, 6a and 6b (65 frames: leaves 6 and 6a at the top of their right edge, then a
hidden passage in 6b), rooms 9 and 9b (43 frames: rides the moving block of room 9, leaves it at
692 px/s and keeps that speed into 9b). The TAS is above 330 px/s on 6.9 % of its frames, our run on
1.5 %. The path of the world record is not known to us, only its time.

| Update | Option | Where |
|---|---|---|
| Limits of the speed bands of the cells | `--speed_bands`, `--up_bands` | `realgame_parallel.py`, `realgame_gowu.py` |
| Windows of three rooms | `--window 3`, `--wide`, `--only_wide` | `realgame_gowu.py` |

**Finer speed bands.** The cell of `--speed_cells` held five bands of horizontal speed, the top one
being "above 200 px/s", so a state at 690 px/s was the same cell as one at 210 and was not kept as
new. The limits are now an option; with `60,200,280,360,480` (upward `150,260`) a boosted state is
a cell of its own. The default is the old behaviour. Outside knowledge used: that such speeds exist
in this chapter was seen in the TAS path. No input and no place comes from it.

**Windows of three rooms.** `--window 3` searches three rooms as one episode where the two
transitions inside the window are sideways (the rooms touch by a vertical edge, read from the
game's room list), and two rooms elsewhere. The reason is the game's own rule, measured on
2026-12-07: an upward transition resets the speed, a sideways one keeps height and speed, so the way
a room is left can pay two rooms later. On this route that gives two windows, `6 + 6a + 6b` and
`6a + 6b + 6c`. `--only_wide` gives the search time to those windows; the others replay the run,
and are searched only if its route no longer works there.

Test on 4 extra games (22:09 to 22:21): four passes, each replayed from a fresh load at 55.165 s, no
mismatch; nothing faster found in 90 s per window, which was not the aim of the test.

**In the running job 32437267** (each group switches at the end of its running pass; groups 0 and 1
are not touched):

| Group | Instances | Search |
|---|---|---|
| 2 | 16 | room by room, now with the finer speed bands |
| 3 | 8 | two-room windows, as before |
| 4 | 8 | three-room windows only, finer speed bands, 5 to 80 minutes per window |

### 2026-12-07, evening

| Update | Option | Where |
|---|---|---|
| Bridge mod 0.3: second jump key, second dash key, two crouch dash keys | mask bits 128, 256, 512, 1024 | `realgame/mod`, `export_tas.py` |
| A CelesteTAS file turned into a run of this repo | | `realgame_import_tas.py` |
| Cooperative search over windows of two rooms | `--window 2` | `realgame_gowu.py` |
| Go-With-Uncertainty descents in the exploration | `--gowu P`, `--particles`, `--g_bin` | `realgame_gowu.py` |
| Random inputs, input edits and macros with the new buttons | `--extra` | `realgame_gowu.py` |
| Other searches' runs and library read without writing next to them | `--read` | `realgame_gowu.py` |

**New buttons.** One jump key cannot be pressed on two frames in a row, and the crouch dash is a
button of its own. The mod now takes a second jump key (128), a second dash key (256) and two crouch
dash keys (512, 1024); masks below 128 behave as before. Only instances started from a game folder
with this mod can replay runs that use them, so searches that use `--extra` write to their own folder.

**TAS file as a run.** `realgame_import_tas.py` plays a CelesteTAS file through the bridge frame by
frame and cuts it into rooms. The chapter 1 file of the public TAS repository
(github.com/VampireFlower/CelesteTAS, `1A.tas`, commit 1e5ad56ec5) completes the chapter through the
bridge with a chapter timer of 49.113 s (2889 frames). The file states 49.079 s (2887): two frames
less, not explained. Per room, in timer frames, against the 55.658 s run of the search:

| room | 1 | 2 | 3 | 4 | 3b | 5 | 6 | 6a | 6b | 6c | 7 | 8 | 8b | 9 | 9b | 10a | 11 | 12 | 12a | end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| search | 90 | 114 | 117 | 85 | 95 | 134 | 143 | 144 | 134 | 131 | 96 | 113 | 109 | 97 | 105 | 208 | 158 | 155 | 251 | 53 |
| TAS | 82 | 110 | 99 | 83 | 90 | 128 | 109 | 147 | 99 | 102 | 95 | 99 | 88 | 92 | 65 | 187 | 147 | 136 | 136 | 53 |

In room 12a the search's run crosses the room, rides the moving block on the right and comes back
along the top; the TAS rides the moving block on the left straight up to the exit. That room alone
is 115 of the 385 frames between the two runs.

**Window search for N instances.** `realgame_gowu.py --window 2` is the cooperative search with an
episode of two rooms: from the entry state of room k to the exit of room k+1, the transition played
as the chapter plays it. Cells, time-based choice, macros, repair, the library and the check of the
next rooms' inputs all apply to the window. The window then slides by one room, as in section 4.7
of SEARCH.md.

**Go-With-Uncertainty descents** (arXiv 2603.22273). A share P of the exploration steps is a descent:
from a start state, 6 short random bursts are played from the same savestate; the winner is the
burst with the lowest estimated total time, in bins of 6 frames, ties going to the state with the
highest uncertainty; the descent goes on from the winner, and goes back one to three winners when
every burst dies. Uncertainty is a random network distillation error on the player's state, one
estimator per instance and per window. Half of the descents start from a state of the best route cut
at a random frame, not from an archive cell.

**Two searches started with these**, inside the main job, on instances restarted with the mod 0.3
(a pilot on two instances each from 20:21, full size from 20:56):

- `new_31874558/combined`, 18 instances (the 16 that ran the single-instance window searches, and two
  more): starts from the best run of the main job and reads its library. It uses nothing taken from
  the TAS: no inputs, and no technique chosen by looking at it.
- `new_31874558/tas`, 16 instances (they were cooperative group 2 of the main search, stopped at
  20:53; what it saved is still in `31874558/coop_2`): starts from the TAS run. No other search reads
  this folder, so nothing found there can enter the runs that use no TAS inputs.

The main search continues on cooperative groups 0 and 1 (32 instances). `plan.env` of the job was
changed accordingly (the plan of before is `plan.env.before_new`).

Baseline of the TAS search: 49.096 s (2888 timer frames). The import leaves one frame without input
at the start of room 1, because the bridge's chapter load hands over control one frame before the
file's first input; the first pass of the search removed it (pilot, 20:44, replayed from a fresh
load on two instances). The inputs are otherwise the TAS's, so this is not a gain over the TAS.
The file itself states 2887 frames.

State at 22:10, after two full passes of each search at full size: no gain in either.

- Combined search: 55.641 s, the main job's best. Each window finds lines one frame faster that
  break the inputs of the next rooms; none that keeps them.
- TAS search: 49.096 s. A cautious pass (a faster line is kept only if the next two rooms' inputs
  still work) found faster two-room lines in ten windows, up to 9 frames, none of which keeps the
  next rooms. A bolder pass (`--break_gain 4`) took one: 7 frames gained in rooms 3b and 5. The TAS
  inputs of the next rooms then failed, and the search played them in 145, 161, 141 and 143 timer
  frames where the TAS takes 109, 147, 99 and 102 (rooms 6, 6a, 6b, 6c): about 130 frames lost. From
  room 7 on the TAS inputs worked again. A second such line, in rooms 11 and 12, left room 12a
  without any exit in 900 s. The TAS search now runs cautious passes only.

What this shows: once the TAS inputs of a room no longer fit, the search cannot find the TAS's line
in that room again in a few minutes. Its times there are those of the main search's own run. The gap
to the TAS is in how the rooms themselves are played (6, 6b, 6c, 9b, 12a), not in the transitions.

State at 23:20:

- Main search (groups 0 and 1): 55.607 s since 23:13 (was 55.641 s).
- Combined search: 55.624 s, one frame gained in its pass 6 (22:12), nothing in pass 7. It reads the
  main search's folder, so it starts its next pass from the 55.607 s run.
- TAS search: 49.096 s, no gain in passes 7 and 8 (cautious only).
- Defect found: a savestate load refused by the game during an uncertainty descent took one instance
  out of each new search (combined 23:09, TAS 23:13; "no savestate in slot 'g'"). `GowuSearch.back`
  now retries once and otherwise ends the descent. `restart_at_pass_end.sh` restarts each search on
  the fixed code when its running pass ends, which also brings the lost instance back.

End of the job (8 Dec, 08:59; the job ended by itself when the main search's hours were over):

| Search | Best, replayed from a fresh load | Where |
|---|---|---|
| Combined search | **55.199 s** (3495 frames played, 0 deaths) | `new_31874558/combined/coop/best.json` |
| Main search | 55.318 s (3502 frames) | `31874558/coop_0/best.json` |
| TAS search | 49.096 s, the TAS itself: no gain in 17 passes | `new_31874558/tas/coop/best.json` |

- The main search found a line 17 frames faster in room 12a at 01:13 (251 to 234 timer frames; the
  TAS takes 136). The combined search took that line over (it reads the main search's folder) and
  gained 7 more timer frames around it over the night (55.318 s to 55.199 s). Per room against the
  main search's run: one frame each in rooms 3, 9b and 10a, two each in 6c and 12, one lost in 11;
  the per-room counts add up to 6, the seventh is not attributed.
- What the uncertainty descents gave, from the per-window counts in the logs: nothing that was kept.
  Combined search: 885,657 descents over 293 windows, 262,087 of them reached an exit, 21 gave a
  faster exit of a window, each time a line that breaks the inputs of the next rooms. In the nine
  windows where the kept two-room line got faster, two gains came from input polishing (3 frames)
  and seven from a room route of another saved run that fitted (9 frames; some only win back frames
  a bolder pass had lost), none from a descent. TAS search: 1,130,516 descents, 191 faster exits,
  none kept. No run without the descents was made on the same instances, so this is a count, not a
  comparison.
- The 55.199 s run presses the buttons of mod 0.3 on 218 frames, so it only replays on a game
  with the mod 0.3 (`~/celeste/game_fw`, and `~/celeste/game` since 9 Dec). It uses nothing from the TAS.
- Defect, not fixed: game instances of the two new searches stopped answering one after the other,
  each just after a savestate load (180 s without a reply, then the instance is out): 20 in the
  combined search and 21 in the TAS search over the night, none in the main search. The combined
  search went from 18 instances to 12 by 03:30 and ended at 07:26 with none left; the TAS search
  ended at 08:27 the same way. The fix of 23:20 covers the refused load, not this hang. The cause
  was read from the game logs on 9 Dec: the number of savestate saves of the uncertainty descents
  (see 2026-12-09).
- The game logs of the new searches are about 200 MB each (one line per savestate load), about 7 GB
  in `new_31874558/logs/game_*.txt`.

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
three cooperative groups of 16, and 16 more used for tests, PPO and then the window search; from
the evening of 7 Dec two groups of 16, the combined search on 18 and the TAS search on 16).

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
| 12-07 14:05 | 55.947 s | 3542 | the cooperative groups (main search) |
| 12-07 15:04 | 55.726 s | 3526 | main search |
| 12-07 15:58 | 55.709 s | 3525 | main search |
| 12-07 16:28 | 55.675 s | 3523 | main search |
| 12-07 19:35 | 55.658 s | 3522 | main search |
| 12-07 19:55 | 55.641 s | 3521 | main search |
| 12-07 22:12 | 55.624 s | 3520 | combined search (two-room windows, uncertainty descents, buttons of mod 0.3; from 20:20) |
| 12-07 22:26 | 55.607 s | 3519 | main search |
| 12-08 01:13 | 55.590 s | 3518 | combined search |
| 12-08 01:13 | 55.318 s | 3502 | main search: room 12a in 234 timer frames instead of 251 |
| 12-08 02:09 | 55.267 s | 3499 | combined search, from the main search's run |
| 12-08 03:10 | 55.216 s | 3496 | combined search |
| 12-08 04:16 | 55.199 s | 3495 | combined search |
| 12-09 17:31 | 55.182 s | 3494 | job 32437267 (from the 55.199 s run): group of two-room windows |
| 12-09 19:59 | 55.165 s | 3493 | job 32437267: a room-by-room group |
| 12-10 00:33 | 55.148 s | 3492 | job 32437267: a room-by-room group |
| 12-10 04:59 | 55.131 s | 3491 | job 32437267: group of two-room windows |
| 12-10 05:51 | 55.114 s | 3490 | job 32437267: a room-by-room group |
| 12-10 07:39 | 55.080 s | 3488 | job 32437267: a room-by-room group |

Lines up to 09:54 on 7 Dec are `NEW BEST` lines of `chapter1_cluster_log.txt`; the lines of the
combined search are in `chapter1_combined_log.txt` (its log without the progress lines); the later
lines of the main search and the lines of job 32437267 are from the logs of their groups, which
are not in the repo.

The run and its logs are in `report/realgame/results/` (`chapter1_best.json`, `chapter1_best.tas`,
`chapter1_cluster_log.txt`, `chapter1_combined_log.txt`; the two logs stop at the 55.199 s run).
The 55.080 s run presses the second jump key and the crouch dash key, so it needs the bridge mod 0.3
to replay.

## Not done

- The room route is still fixed.
- Uncertainty-guided tree search (arXiv 2603.22273) is not implemented. The rooms are already
  solved; what is missing is time, and that method is about reaching states at all.
- The window search still keys its cells without speed and has no macros.
