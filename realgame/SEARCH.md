# How the chapter search works

This describes the search in `scripts/realgame_chapter.py` exactly as it is implemented: the
Go-Explore search per room, the two-room sliding window (`--window 2`), the input polishing, and
how a chapter run is chained, checked and kept. Room geometry comes from `RoomMap` in
`celeste_rl/realgame/gym_env.py`, and the game is driven through the bridge mod
(`realgame/mod`, see `README.md`).

Everything is counted in **frames** (60 per second of game time; the chapter timer advances
0.017 s per frame).

## 1. What is being optimised

A run is a list of **segments** `[mask, n]`: hold the button set `mask` for `n` frames.

- `mask` is a bit field: left 1, right 2, up 4, down 8, jump 16, dash 32, grab 64.
- The action set used for random inputs has 72 members: horizontal {left, none, right} x
  vertical {up, none, down} x jump {0,1} x dash {0,1} x grab {0,1} (3·3·2·2·2 = 72).
- The game is deterministic under the bridge: the same segments from the same state always give
  the same result. The whole method rests on this.

The objective is the total number of frames from the chapter load to the chapter's end. The
chapter is cut into a fixed **route** of rooms (for 1A:
`1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end`), and a run is stored per room:

```
room k:  segs_k   (inputs until the game reports the next room)
         idle_k   (frames of no input while the screen transition plays out)
total frames = sum_k ( frames(segs_k) + idle_k )
```

`idle_k` is not chosen: after the room changes, the search steps the game with no input until
the game is no longer transitioning and the player has control (39 frames in 1A).

## 2. Room geometry: the map and the distance to the exit

`RoomMap` reads the current room once from the mod (`grid` command), on the 8 px tile grid.
Each cell has a **kind**:

| kind | what | cost of entering the cell |
|---|---|---|
| `.` | free | 8 |
| `W` | fake wall (drawn as tiles, not solid) | 8 |
| `J` | jump-through ledge | 8 |
| `D` | dash block (breaks on a dash) | 8 + 8 |
| `C` | crumble platform | 8 + 16 |
| `F` | falling block | 8 + 16 |
| `M` | moving block (zip mover etc.) | 8 + 24 |
| `R` | dream block | 8 + 4 |
| `E` | other entity solid, currently switched off | 8 + 16 |
| `#`, `E` (solid) | tiles, gates, barriers | infinite (wall) |

**Exit cells** are the passable border cells of the room that touch the target room (rooms may
sit up to 8 px apart). The **distance** `d(cell)` is the cheapest 4-connected path cost from the
cell to any exit cell, computed once per room by Dijkstra:

```
dist[exit cells] = 0
pop the cell u with the smallest dist; for each of its 4 neighbours v:
    dist[v] = min(dist[v], dist[u] + cost[v])
```

So `d` is a walking-path length in pixels, not a straight line. It passes through fake walls at
no extra cost and through breakable or moving solids at a small extra cost. A player position
`(x, y)` (feet) maps to cell `((x - x0) // 8, (y - 6 - y0) // 8)`; if that cell is a wall, the
nearest cell with a finite distance is used.

The mod's `state` also reports `breakables`: the number of dash blocks not yet broken, crumble
platforms currently solid, and falling blocks not yet triggered. It changes exactly when the
room's layout changes.

## 3. Go-Explore in one room (`RoomSearch`, `--window 1`)

Start: a Speedrun Tool savestate taken at the entry of the room (slot `r<k>`).

### 3.1 Cells and the archive

A game state `s` is reduced to a **cell key**

```
key(s) = ( floor(x) // 8,  floor(y) // 8,  dashes > 0,  breakables )
```

The archive maps each key to one entry: the segments that reach it from the entry state, their
frame count, the distance `d` of the cell, and a visit counter. There is one savestate per room,
not per cell: going back to a cell means loading the entry state and replaying its segments.

Update rule, applied after every exploration segment that leaves the player alive in the room:

```
if key not in archive  or  frames < archive[key].frames:
    archive[key] = (segments so far, frames, d, visits kept from the old entry)
```

### 3.2 Choosing the cell to explore from

```
w(c) = 1 / sqrt(visits(c) + 1) / (1 + d(c) / 24)^2
P(c) = w(c) / sum_c' w(c')
```

Cells close to the exit along the walking path are preferred (a cell 24 px away weighs 1/4 of
one at the exit, 240 px away 1/121), and so are cells picked less often.

### 3.3 One exploration iteration

```
c = sample cell with P;  c.visits += 1
load entry savestate;  replay c.segments
repeat 25 times (--explore):
    mask = previous mask with probability 0.5, else one of the 72 actions uniformly
    n    = one of [1, 2, 2, 3, 4, 4, 6, 8, 12] uniformly      (mean 4.7 frames)
    step the game n frames with mask;  frames += n
    if the room changed to the target:  record a clear (3.4), stop
    if the room changed to another room, or the player died:  stop (nothing is archived)
    if a clear exists and frames >= best.frames:  stop          (cannot beat it any more)
    update the archive with the new state (3.1)
```

A burst is therefore at most 25 segments, about 117 frames on average if nothing ends it.

### 3.4 Clears and polishing

The fastest clear so far is `best`. Once a clear exists, each iteration is a **polish** step with
probability 0.6 and an exploration step otherwise. A polish step mutates `best` once, replays it
from the entry state, and keeps it if it still reaches the target in **no more** frames (equal
is accepted, which lets the inputs drift along a plateau). The mutation picks a segment `i`
uniformly and one of six operations uniformly:

1. delete segment `i` (if more than one segment);
2. shorten it by 1 to 3 frames (not below 1);
3. lengthen it by 1 or 2 frames;
4. replace its mask by a random one of the 72 actions;
5. flip one random button bit of its mask;
6. move one frame from segment `i` to segment `i+1`.

Inputs after the frame that leaves the room are cut off.

### 3.5 Time budget of a room

```
no clear yet:   stop after max_noclear seconds            (--max_noclear, 600 in our runs)
after a clear:  stop when  t > t_first + min(extra_max, max(extra_min, 0.5 * t_first))
```

where `t_first` is when the first clear appeared. With a fixed route, pass `p` uses
`scale = min(4, 1 + 0.5 (p - 1))`, `extra_min = 40 * scale` s, `extra_max = 150 * scale` s. A
room seeded with a working run has `t_first ≈ 0`, so it gets `extra_min` seconds: 40 s in pass 1,
160 s from pass 7 on.

## 4. The two-room sliding window (`WindowSearch`, `--window 2`)

Searching each room alone only rewards leaving it early. It cannot trade a frame in room k for
a better position, speed or dash state at the start of room k+1. The window search plays rooms
k and k+1 as **one episode** and scores the frames to leave room k+1.

### 4.1 Candidates

A candidate is `(a, b)`: segments `a` for room k, segments `b` for room k+1. Playing it:

```
load savestate r<k>
play a until the game reports room k+1           (the rest of a is dropped)
idle with no input until not transitioning and in control  -> idle frames   (as in the chain)
play b until the game reports room k+2  -> "ok"
frames = frames(a) + idle + frames(b)
```

Any other room, or a death, ends the episode without a clear. For the last window the second
room is the chapter's last, and "ok" is the chapter being completed.

### 4.2 Cells

```
key(s, stage) = ( stage,  floor(x) // 8,  floor(y) // 8,  dashes > 0,  breakables )
```

`stage` is 0 in room k and 1 in room k+1. Each archive entry stores `(a, b)` up to that point.
The archive update is the same as in 3.1. Each room has its own `RoomMap`: room k's distances
lead to room k+1, room k+1's to room k+2. The map of room k+1 is read the first time the search
arrives there.

The remaining path length of a cell is

```
D(c) = d_k(c) + L        if c is in room k        (L = d_{k+1} at the first entry point of room k+1,
D(c) = d_{k+1}(c)        if c is in room k+1           600 px until room k+1 has been entered)
```

### 4.3 Time-to-exit learned from clears

Every candidate that clears the window leaves a trace: the cell key and the frame count after
each of its segments. For each cell on the trace:

```
T(c) = min( T(c),  total frames of the clear - frames at c )
```

`T(c)` is the fewest frames any clear has needed from that cell to the end of the window. The
assumed speed for cells no clear has crossed is

```
speed = 2.5 px/frame                                  before any clear
speed = max(1.5, 1.25 * D(start) / T(start))          after: 25 % faster than the best clear's average
```

### 4.4 Choosing the cell

```
g(c) = frames used to reach c from the window's entry state
h(c) = T(c)              if a clear has passed through c
     = D(c) / speed      otherwise
f(c) = g(c) + h(c)                       estimated total frames of a run through c

w_time(c) = exp( -(f(c) - f_min) / 15 ) / sqrt(visits(c) + 1)        f_min = min_c f(c)
w_dist(c) = 1 / sqrt(visits(c) + 1) / (1 + D(c) / 24)^2

P(c) = 0.5 * w_dist(c) / sum w_dist  +  0.5 * w_time(c) / sum w_time
```

`f` is the A*-style estimate "time already spent + time still needed". Cells on the best known
line all have `f = best`. A cell off that line gets `f < best` when it was reached early for the
path it still has to cover, whatever direction it went, and is then explored more; 15 frames of
extra `f` divide its time weight by e. The distance half is the old rule, kept so that the
search still pushes towards the exit when the time estimates are poor. The constants 24, 15,
0.5 and 1.25 were chosen by hand and are not tuned.

### 4.5 Exploration and polishing

Exploration is 3.3 with the two-room episode: bursts of 25 random segments from a sampled cell,
crossing the transition when they reach it. A burst stops when its frames reach the best clear.

Polishing mutates either `a` or `b` of the base candidate (`b` with probability
`len(b) / (len(a) + len(b))`) with the six operations of 3.4, and keeps the result only if it
clears in **strictly fewer** frames. So a mutation in room k that costs a frame there is kept
when it saves two in room k+1: this is what optimises the transition.

### 4.6 Accepting a faster line: the tail check

Leaving room k+1 one frame earlier usually changes the state in which room k+2 is entered, and
the known inputs of all later rooms may then fail. The window search therefore knows the
**tail**: the best run's inputs from room k+2 to the end of the chapter. Whenever a candidate
clears the window in fewer frames than `best`, and with the game still in that end state:

```
play the tail
if the chapter completes:   best = candidate      (a sure gain for the whole run)
else:                       alt  = candidate      (faster here, but breaks the rest), kept apart
```

Polishing takes `alt` as its base with probability 0.3 when it exists. At the end of the window:

```
pick = best
if alt exists and (best is missing or best.frames - alt.frames >= min_break):   pick = alt
```

`--min_break` is 20 frames. Taking `alt` means the next windows find the known inputs broken
and search those rooms afresh; the pass as a whole is still only kept if it beats the best run
(section 5). If the known inputs do not get through the window from the current entry state,
there is no tail to protect and every faster clear is accepted.

### 4.7 Sliding

```
for k = 0 .. n-2:
    search the window (k, k+1) from savestate r<k>, seeded with
        a = what the previous window chose for room k   (else the best run's room k)
        b = the best run's room k+1
    pick (a*, b*)
    fix room k:  play a*, idle out the transition, take savestate r<k+1>
    carry b* over as the seed for room k+1 in the next window
after the last window, room n-1 gets b* as it is
```

Each room is thus searched twice per pass: once as the second room of a window, with its entry
state still free to change, and once as the first room, with its exit optimised for the room
after it.

## 5. Passes, seeds and what is kept

```
best = <out>/best.json if it exists, else --seed_from
p = number of the pass
while time is left (--hours):
    rng = numpy default_rng(--seed + p)          a new random seed every pass
    run = one pass over the route (window or room-by-room), seeded with best
    replay run from a fresh chapter load, without savestates
    if the chapter completes and run.frames < best.frames:
        best = run  ->  best.json, best.tas, best.mp4
    p += 1
```

The replay from a fresh load is the only thing that makes a run count: it checks that the
chained savestate segments really are one continuous run. A pass that ends slower than `best`
is discarded and the next pass starts from `best` again.

In the room-by-room pass, a room whose seed inputs still work and whose search finds nothing
strictly faster keeps the seed's exact inputs, so the entry state of the next room is unchanged.

## 6. Fake walls, dash blocks and other special solids

- **Fake walls** are not solid in the game, so the player walks through them and the map treats
  them as free cells. They only differ from free cells by their label.
- **Dash blocks, crumble platforms, falling and moving blocks** are solid in the game. The map
  lets the distance pass through them at the extra costs of section 2, so an exit behind one is
  seen and pulled towards. Whether the player actually gets through is left to the search: a
  dash block needs a dash into it.
- **`breakables` in the cell key** separates "this spot with the block standing" from "this spot
  with the block gone", so the state after breaking a block is kept as its own cell.
- The map and its distances are read once per room and do not change when a block breaks.

## 7. Known limits

- The route (the list of rooms) is fixed. The search does not try other rooms.
- Time-to-exit is only measured on cells a clear has crossed. Elsewhere it is path length over an
  assumed speed, so a line that is longer in pixels but faster in frames is under-rated until
  some clear goes through it.
- The window is two rooms. A setup that pays off two rooms later is not rewarded directly.
- Cells are 8 px squares with no speed in the key: of two states in the same cell, only the one
  reached in fewer frames is kept, even if the other had more speed. (The cooperative search can
  add the speed band to the key: `--speed_cells`.)
- The time weighting exists only in the window search, not in the room-by-room one. (The
  cooperative search has it as `--time_pick`.)
- Frames played are not what the chapter timer counts: a dash freezes the game for 3 frames that
  the timer skips. `--cost timer` (window search and cooperative search) minimises the timer's frames.
- Budgets are wall-clock seconds, so results depend on the machine's speed.

What was added after this description was written, and what each change gave, is logged in
[UPDATES.md](UPDATES.md).
