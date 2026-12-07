"""Search for the fastest run of a whole chapter of the real game, room after room.

For each room, a Go-Explore search starts from the exact state in which the best run so far
entered it (a Speedrun Tool savestate), looks for the quickest way into the next room, then
polishes that route by mutating its inputs.  The rooms' runs chain into one input file for the
chapter.  After the first full run, further passes redo the search with other seeds and more
time per room, and the best full run is kept.

    python scripts/realgame_chapter.py --area 1 --final end --hours 3 --out realgame/runs/chapter1

With --window 2 the rooms are searched two at a time (rooms k and k+1 as one episode, then room k
is fixed and the window slides on), so the way a room is left -- position, speed, dash -- is chosen
for what it buys in the next room and not only for leaving early.  A faster line is taken when the
rest of the known run still finishes after it, or when it gains at least --min_break frames.

Everything is saved under --out as it goes: log.txt, pass<N>/rooms/*.json (best inputs per room
and search statistics), pass<N>/run.json (chained run), best.json and best.tas (best full run).
"""
import argparse
import json
import os
import time
from collections import deque

import numpy as np

from celeste_rl.realgame.bridge import Bridge, BridgeError, action_to_mask
from celeste_rl.realgame.export_tas import build as build_tas
from celeste_rl.realgame.gym_env import RoomMap

GAP = 8
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


def touching(a, b):
    ax, ay, aw, ah = a["bounds"]
    bx, by, bw, bh = b["bounds"]
    ox = min(ax + aw, bx + bw) - max(ax, bx)
    oy = min(ay + ah, by + bh) - max(ay, by)
    side = (0 <= bx - (ax + aw) <= GAP or 0 <= ax - (bx + bw) <= GAP) and oy >= 8
    vert = (0 <= by - (ay + ah) <= GAP or 0 <= ay - (by + bh) <= GAP) and ox >= 8
    return side or vert


def graph_dist(rooms, final):
    """Number of rooms between each room and the final one, by geometry only."""
    by = {r["name"]: r for r in rooms}
    d = {final: 0}
    q = deque([final])
    while q:
        n = q.popleft()
        for r in rooms:
            if r["name"] not in d and touching(by[n], r):
                d[r["name"]] = d[n] + 1
                q.append(r["name"])
    return d


def mutate(rng, segs):
    segs = [list(s) for s in segs]
    i = int(rng.integers(len(segs)))
    op = rng.integers(6)
    if op == 0 and len(segs) > 1:
        del segs[i]
    elif op == 1:
        segs[i][1] = max(1, segs[i][1] - int(rng.integers(1, 4)))
    elif op == 2:
        segs[i][1] += int(rng.integers(1, 3))
    elif op == 3:
        segs[i][0] = action_to_mask(int(rng.integers(72)))
    elif op == 4:
        segs[i][0] ^= int(rng.choice([1, 2, 4, 8, 16, 32, 64]))
    else:   # move one frame between neighbours
        j = min(i + 1, len(segs) - 1)
        if j != i and segs[i][1] > 1:
            segs[i][1] -= 1
            segs[j][1] += 1
    return segs


class RoomSearch:
    def __init__(self, b, slot, room, target, final, rng, passable=True):
        self.b, self.slot, self.room, self.target, self.final, self.rng = b, slot, room, target, final, rng
        s = b.load_state(slot)
        self.rmap = RoomMap(b, [target] if target else [], exclude=set(), passable=passable)
        p = s["player"]
        self.archive = {self.key(s): dict(frames=0, segs=[], dist=self.rmap.distance(p["x"], p["y"]), visits=0)}
        self.best = None
        self.iters = self.clears = self.polish_ok = 0
        self.outcomes = {}

    @staticmethod
    def key(s):
        # breakables: dash / crumble / falling blocks still standing (mod 0.2+). Breaking one
        # opens the room, so the same spot before and after is a different cell.
        p = s["player"]
        return (int(p["x"]) // 8, int(p["y"]) // 8, int(p["dashes"] > 0), int(s.get("breakables", 0)))

    def outcome(self, s):
        """None while the room is still being played, else 'ok' or the reason it ended."""
        if self.target is None:
            if s.get("completed") or (s.get("cutscene") and s.get("room") == self.room):
                return "ok"
        if s.get("room") != self.room:
            return "ok" if self.target and s.get("room") == self.target["name"] else "room:" + str(s.get("room"))
        if s.get("died") or "player" not in s:
            return "died"
        return None

    def play(self, segs):
        """Replay from the entry state. Returns (outcome, frames used, last state)."""
        self.b.load_state(self.slot)
        frames, s = 0, None
        for m, n in segs:
            s = self.b.step(m, n)
            frames += n
            o = self.outcome(s)
            if o:
                return o, frames, s
        return None, frames, s

    def offer(self, segs, frames):
        if self.best is None or frames < self.best["frames"]:
            self.best = dict(frames=frames, segs=[list(x) for x in segs])
            return True
        return False

    def explore(self, n_explore):
        rng, b = self.rng, self.b
        cells = list(self.archive.values())
        w = np.array([1.0 / np.sqrt(c["visits"] + 1) / (1.0 + c["dist"] / 24.0) ** 2 for c in cells])
        c = cells[rng.choice(len(cells), p=w / w.sum())]
        c["visits"] += 1
        o, frames, s = self.play(c["segs"])
        if o:   # should not happen: archived prefixes are alive
            return
        segs, prev = [list(x) for x in c["segs"]], None
        for _ in range(n_explore):
            m = prev if (prev is not None and rng.random() < 0.5) else action_to_mask(int(rng.integers(72)))
            n = int(rng.choice([1, 2, 2, 3, 4, 4, 6, 8, 12]))
            prev = m
            s = b.step(m, n)
            segs.append([m, n])
            frames += n
            o = self.outcome(s)
            if o:
                self.outcomes[o] = self.outcomes.get(o, 0) + 1
                if o == "ok":
                    self.clears += 1
                    if self.offer(segs, frames):
                        log(f"    cleared in {frames} frames (iteration {self.iters})")
                return
            if self.best is not None and frames >= self.best["frames"]:
                return
            k = self.key(s)
            old = self.archive.get(k)
            if old is None or frames < old["frames"]:
                p = s["player"]
                self.archive[k] = dict(frames=frames, segs=[list(x) for x in segs], dist=self.rmap.distance(p["x"], p["y"]),
                                       visits=0 if old is None else old["visits"])

    def polish(self):
        segs = mutate(self.rng, self.best["segs"])
        o, frames, s = self.play(segs)
        if o == "ok":
            # drop inputs after the exit, then trim the last segment to the frame that exits
            used, out = 0, []
            for m, n in segs:
                out.append([m, n])
                used += n
                if used >= frames:
                    break
            if frames <= self.best["frames"]:
                better = frames < self.best["frames"]
                self.best = dict(frames=frames, segs=out)
                if better:
                    self.polish_ok += 1

    def run(self, max_noclear, extra_min, extra_max, n_explore):
        t0, t_first, last = time.time(), None, time.time()
        while True:
            now = time.time()
            if self.best is None:
                if now - t0 > max_noclear:
                    break
            else:
                if t_first is None:
                    t_first = now - t0
                if now - t0 > t_first + min(extra_max, max(extra_min, 0.5 * t_first)):
                    break
            self.iters += 1
            if self.best is not None and self.rng.random() < 0.6:
                self.polish()
            else:
                self.explore(n_explore)
            if now - last > 30:
                last = now
                log(f"    ... {now - t0:4.0f} s, {self.iters} iterations, {len(self.archive)} cells, closest "
                    f"{min(c['dist'] for c in self.archive.values()):.0f} px, best "
                    f"{self.best['frames'] if self.best else None}, ends {self.outcomes}")
        return dict(room=self.room, target=self.target["name"] if self.target else None,
                    seconds=round(time.time() - t0, 1), first_clear_s=None if t_first is None else round(t_first, 1),
                    iterations=self.iters, cells=len(self.archive), clears=self.clears, polish_gains=self.polish_ok,
                    outcomes=self.outcomes, best=self.best)


def settle(b, final_room):
    """After entering a room: idle until the transition is over and a savestate can be taken."""
    idle = 0
    s = b.state()
    while idle < 600:
        p = s.get("player") or {}
        if not s.get("transitioning") and p.get("in_control") and not s.get("died"):
            break
        s = b.step(0, 1)
        idle += 1
    return idle, s


STAGE_GAP = 600.0   # px added to the distance while still in the first room of a window
TICK = 0.017        # seconds the chapter timer advances per counted frame
COST_TIMER = False  # --cost timer: the window search counts the chapter timer's frames (a dash's 3 freeze frames are free)


class WindowSearch:
    """Search two consecutive rooms as one episode: from the entry state of `room`, through
    `mid`, into `target` (or to the chapter end when `mid` is the last room).

    A candidate is two input lists: `a` played in the first room until the room changes, then the
    transition is idled out exactly as the chain does, then `b` in the second room.  The score is
    the frames to leave the second room, so how the first room is left (position, speed, dash)
    is optimised for what it buys in the second one, not only for leaving early.

    `tail`: the inputs of the best known run after the window.  A faster candidate after which
    the tail still finishes the chapter is a sure gain for the whole run (`best`).  A faster one
    that breaks the tail is kept apart (`alt`): taking it means searching the next rooms again.
    """

    def __init__(self, b, slot, room, mid, target, final, rng, tail=None):
        self.b, self.slot, self.room, self.mid, self.target, self.final, self.rng = b, slot, room, mid, target, final, rng
        self.tail = tail
        s = b.load_state(slot)
        self.t0 = s.get("time", 0.0)      # chapter timer at the window's entry state
        self.maps = [RoomMap(b, [mid], exclude=set()), None]
        self.archive = {self.key(s, 0): dict(frames=0, a=[], b=None, idle=0, dist=self.dist(s, 0), visits=0)}
        self.best = self.alt = None
        self.iters = self.clears = self.polish_ok = self.tail_checks = 0
        self.outcomes = {}
        # time weighting: frames it took to finish the window from a cell, in the clears seen so far
        self.tte = {}
        self.mid_dist = None          # path length of the second room, known once it is entered
        self.speed = 2.5              # px per frame assumed where no clear has passed yet
        self.start_key = self.key(s, 0)

    @staticmethod
    def key(s, stage):
        p = s["player"]
        return (stage, int(p["x"]) // 8, int(p["y"]) // 8, int(p["dashes"] > 0), int(s.get("breakables", 0)))

    def dist(self, s, stage):
        """Path distance (through fake walls and breakable blocks) to the exit of the room of that stage."""
        p = s["player"]
        return self.maps[stage].distance(p["x"], p["y"])

    def learn(self, st):
        """A candidate cleared the window: remember, for every cell it went through, how long the rest took."""
        total = st["frames"]
        for k, f in st["trace"]:
            if total - f < self.tte.get(k, 1e9):
                self.tte[k] = total - f
        if self.start_key in self.tte and self.mid_dist is not None:
            # average speed of the fastest clear, a bit optimistic so that untried lines get their chance
            d0 = self.archive[self.start_key]["dist"] + self.mid_dist
            self.speed = max(1.5, 1.25 * d0 / self.tte[self.start_key])

    def weights(self):
        """Probability of exploring from each cell. Half by path distance to the exit (closer is better),
        half by time: frames spent to reach the cell plus the frames expected from there to the exit
        (measured if a clear went through the cell, else path distance / speed). A cell on a line
        that turns away from the exit but is early for its remaining path is favoured by the second half."""
        keys = list(self.archive.keys())
        cells = [self.archive[k] for k in keys]
        gap = self.mid_dist if self.mid_dist is not None else STAGE_GAP
        d = np.array([c["dist"] + (gap if k[0] == 0 else 0.0) for k, c in zip(keys, cells)])
        v = np.array([c["visits"] for c in cells], dtype=float)
        g = np.array([c["frames"] for c in cells], dtype=float)
        h = np.array([self.tte[k] if k in self.tte else dk / self.speed for k, dk in zip(keys, d)])
        w_dist = 1.0 / np.sqrt(v + 1) / (1.0 + d / 24.0) ** 2
        f = g + h
        w_time = np.exp(-(f - f.min()) / 15.0) / np.sqrt(v + 1)
        return cells, 0.5 * w_dist / w_dist.sum() + 0.5 * w_time / w_time.sum()

    def start(self):
        self.b.load_state(self.slot)
        return dict(stage=0, frames=0, idle=0, a=[], b=None, s=None, trace=[])

    def advance(self, st, m, n):
        """Hold mask m for n frames. Returns None while the window is being played, else how it ended."""
        o = self._advance(st, m, n)
        if o is None:
            st["trace"].append((self.key(st["s"], st["stage"]), st["frames"]))
        elif o == "ok":
            self.learn(st)
        return o

    def _advance(self, st, m, n):
        b = self.b
        s = b.step(m, n)
        st["frames"] += n
        if COST_TIMER and "time" in s:
            st["frames"] = int(round((s["time"] - self.t0) / TICK))
        (st["a"] if st["stage"] == 0 else st["b"]).append([m, n])
        st["s"] = s
        room = s.get("room")
        if st["stage"] == 0:
            if room == self.mid["name"]:
                # same wait as between rooms of the chain: no input until the player has control
                idle = 0
                while idle < 600:
                    p = s.get("player") or {}
                    if s.get("died") or "player" not in s or s.get("room") != room:
                        return "died"
                    if not s.get("transitioning") and p.get("in_control"):
                        break
                    s = b.step(0, 1)
                    idle += 1
                st.update(stage=1, idle=idle, b=[], s=s)
                st["frames"] += idle
                if COST_TIMER and "time" in s:
                    st["frames"] = int(round((s["time"] - self.t0) / TICK))
                if self.maps[1] is None:
                    self.maps[1] = RoomMap(b, [self.target] if self.target else [], exclude=set())
                    self.mid_dist = self.dist(s, 1)
                return None
            if room != self.room:
                return "room:" + str(room)
            return "died" if (s.get("died") or "player" not in s) else None
        if self.target is None and (s.get("completed") or (s.get("cutscene") and room == self.mid["name"])):
            return "ok"
        if room != self.mid["name"]:
            return "ok" if self.target and room == self.target["name"] else "room:" + str(room)
        return "died" if (s.get("died") or "player" not in s) else None

    def play(self, a, bsegs):
        """Replay a candidate from the entry state. Returns (outcome, state dict)."""
        st = self.start()
        for m, n in a:
            o = self.advance(st, m, n)
            if o:
                return o, st
            if st["stage"] == 1:
                break
        if st["stage"] == 1:
            for m, n in bsegs or []:
                o = self.advance(st, m, n)
                if o:
                    return o, st
        return None, st

    def tail_ok(self):
        """Right after a candidate reached the target room: does the rest of the known run still finish?"""
        self.tail_checks += 1
        s = None
        for m, n in self.tail:
            s = self.b.step(m, n)
        return bool(s and (s.get("completed") or (s.get("cutscene") and s.get("room") == self.final)))

    def offer(self, st, checked=None):
        """Called right after `st` cleared the window (the game is still in that state)."""
        cand = dict(frames=st["frames"], a=[list(x) for x in st["a"]], b=[list(x) for x in st["b"]], idle=st["idle"])
        if self.best is not None and cand["frames"] >= self.best["frames"]:
            return False
        ok = checked if checked is not None else (self.tail is None or self.tail_ok())
        if ok:
            self.best = cand
            if self.alt is not None and self.alt["frames"] >= cand["frames"]:
                self.alt = None
            return True
        if self.alt is None or cand["frames"] < self.alt["frames"]:
            self.alt = cand
        return False

    def seed(self, a, bsegs):
        """Start from known inputs. Returns what they give: 'ok', 'mid' (only the first room) or None."""
        if not a:
            return None
        o, st = self.play(a, bsegs)
        if o == "ok":
            self.offer(st, checked=True)
            return "ok"
        if st["stage"] == 1:
            # the first room still works: keep its end as a cell, so the second room is explored from there
            o1, st1 = self.play(a, None)
            if o1 is None and st1["stage"] == 1:
                self.archive[self.key(st1["s"], 1)] = dict(frames=st1["frames"], a=st1["a"], b=[], idle=st1["idle"],
                                                           dist=self.dist(st1["s"], 1), visits=0)
                return "mid"
        return None

    def limit(self):
        f = [c["frames"] for c in (self.best, self.alt) if c]
        return min(f) if f else None

    def explore(self, n_explore):
        rng = self.rng
        cells, w = self.weights()
        c = cells[rng.choice(len(cells), p=w)]
        c["visits"] += 1
        o, st = self.play(c["a"], c["b"])
        if o:   # should not happen: archived prefixes are alive
            return
        prev = None
        for _ in range(n_explore):
            m = prev if (prev is not None and rng.random() < 0.5) else action_to_mask(int(rng.integers(72)))
            n = int(rng.choice([1, 2, 2, 3, 4, 4, 6, 8, 12]))
            prev = m
            o = self.advance(st, m, n)
            if o:
                self.outcomes[o] = self.outcomes.get(o, 0) + 1
                if o == "ok":
                    self.clears += 1
                    if self.offer(st):
                        log(f"    cleared both rooms in {st['frames']} frames (iteration {self.iters})")
                return
            lim = self.limit()
            if lim is not None and st["frames"] >= lim:
                return
            k = self.key(st["s"], st["stage"])
            old = self.archive.get(k)
            if old is None or st["frames"] < old["frames"]:
                self.archive[k] = dict(frames=st["frames"], a=[list(x) for x in st["a"]],
                                       b=None if st["b"] is None else [list(x) for x in st["b"]], idle=st["idle"],
                                       dist=self.dist(st["s"], st["stage"]), visits=0 if old is None else old["visits"])

    def polish(self):
        base = self.alt if (self.alt is not None and (self.best is None or self.rng.random() < 0.3)) else self.best
        a, bsegs = base["a"], base["b"]
        # mutate one of the two rooms, in proportion to their number of segments
        if bsegs and self.rng.random() < len(bsegs) / (len(a) + len(bsegs)):
            bsegs = mutate(self.rng, bsegs)
        else:
            a = mutate(self.rng, a)
        o, st = self.play(a, bsegs)
        if o == "ok" and st["frames"] < base["frames"]:
            was = self.best
            self.offer(st)
            if self.best is not was:
                self.polish_ok += 1

    def run(self, max_noclear, extra_min, extra_max, n_explore):
        t0, t_first, last = time.time(), None, time.time()
        while True:
            now = time.time()
            have = self.best or self.alt
            if have is None:
                if now - t0 > max_noclear:
                    break
            else:
                if t_first is None:
                    t_first = now - t0
                if now - t0 > t_first + min(extra_max, max(extra_min, 0.5 * t_first)):
                    break
            self.iters += 1
            if have is not None and self.rng.random() < 0.6:
                self.polish()
            else:
                self.explore(n_explore)
            if now - last > 30:
                last = now
                log(f"    ... {now - t0:4.0f} s, {self.iters} iterations, {len(self.archive)} cells, best "
                    f"{self.best['frames'] if self.best else None}, breaking the rest "
                    f"{self.alt['frames'] if self.alt else None}, ends {self.outcomes}")
        return dict(room=self.room, mid=self.mid["name"], target=self.target["name"] if self.target else None,
                    seconds=round(time.time() - t0, 1), first_clear_s=None if t_first is None else round(t_first, 1),
                    iterations=self.iters, cells=len(self.archive), clears=self.clears, polish_gains=self.polish_ok,
                    tail_checks=self.tail_checks, outcomes=self.outcomes, best=self.best, alt=self.alt)


def window_pass(b, a, rng, rooms, fixed_route, out_dir, budget, seed_run=None):
    """One pass over the chapter with a two-room sliding window (rooms k and k+1 searched together,
    then room k is fixed and the window moves on)."""
    os.makedirs(os.path.join(out_dir, "rooms"), exist_ok=True)
    by = {r["name"]: r for r in rooms}
    n = len(fixed_route)
    seeds = {}
    if seed_run and [r["room"] for r in seed_run["rooms"]] == fixed_route:
        seeds = {i: r for i, r in enumerate(seed_run["rooms"])}
    s = b.reset(a.area, a.start, full=True)
    assert s["room"] == fixed_route[0], s["room"]
    b.save_state("r0")
    route, carry = [], None
    for k in range(n - 1):
        room, mid = fixed_route[k], by[fixed_route[k + 1]]
        target = by[fixed_route[k + 2]] if k + 2 < n else None
        tail = None
        if target is not None and all(j in seeds for j in range(k + 1, n)):
            tail = [[0, seeds[k + 1]["idle"]]] if seeds[k + 1]["idle"] else []
            for j in range(k + 2, n):
                tail += seeds[j]["segs"]
                if seeds[j]["idle"]:
                    tail.append([0, seeds[j]["idle"]])
        ws = WindowSearch(b, f"r{k}", room, mid, target, a.final, rng, tail=tail)
        log(f"  rooms {k + 1}-{k + 2} '{room}' + '{mid['name']}' -> {target['name'] if target else 'chapter end'}"
            + (f"  (special solids: {ws.maps[0].summary()})" if ws.maps[0].summary() else ""))
        a_seed = carry if carry is not None else (seeds[k]["segs"] if k in seeds else None)
        b_seed = seeds[k + 1]["segs"] if k + 1 in seeds else None
        got = ws.seed(a_seed, b_seed)
        seeded = ws.best
        if got == "ok":
            if tail is not None:
                # is the rest of the known run still reachable from here? if not, nothing to protect
                ws.play(seeded["a"], seeded["b"])
                if not ws.tail_ok():
                    ws.tail = None
            log(f"    known inputs work here: {seeded['frames']} frames for the two rooms"
                + ("" if ws.tail is not None or target is None else ", but the rooms after need a new search"))
        else:
            ws.tail = None
            log("    known inputs do not get through both rooms from here" + (", the first room is kept" if got == "mid" else ""))
        res = ws.run(budget["max_noclear"], budget["extra_min"], budget["extra_max"], a.explore)
        json.dump(res, open(os.path.join(out_dir, "rooms", f"{k:02d}_{room}_{mid['name']}.json"), "w"))
        pick = ws.best
        if ws.alt is not None and (pick is None or pick["frames"] - ws.alt["frames"] >= a.min_break):
            log(f"    taking a line {('%d frames faster' % (pick['frames'] - ws.alt['frames'])) if pick else 'found'}"
                " that breaks the known inputs of the rooms after: they will be searched again")
            pick = ws.alt
        if pick is None:
            raise SystemExit(f"no way found through '{room}' and '{mid['name']}'")
        gain = (seeded["frames"] - pick["frames"]) if seeded else None
        log(f"    best: {pick['frames']} frames for the two rooms" + (f" ({gain} gained)" if gain else "")
            + f", {res['iterations']} iterations, {res['seconds']:.0f} s of search"
            + (f"; a line of {ws.alt['frames']} frames was left out (it breaks the rooms after)" if ws.alt and pick is not ws.alt else ""))
        # fix room k: play it, wait out the transition, take the entry savestate of room k+1
        o, st = ws.play(pick["a"], None)
        assert o is None and st["stage"] == 1, (o, st["stage"])
        entry = dict(room=room, target=mid["name"], frames=sum(x[1] for x in st["a"]), segs=st["a"], idle=st["idle"])
        for _ in range(30):
            try:
                b.save_state(f"r{k + 1}")
                break
            except BridgeError:
                b.step(0, 1)
                entry["idle"] += 1
        else:
            raise SystemExit("could not take a savestate in room " + mid["name"])
        route.append(entry)
        carry = pick["b"]
        if target is None:   # last window: the second room is the last of the chapter
            b.load_state(f"r{k + 1}")
            frames = 0
            for m, nf in carry:
                s = b.step(m, nf)
                frames += nf
            route.append(dict(room=mid["name"], target=None, frames=frames, segs=carry, idle=0))
        dump_run(a, route, os.path.join(out_dir, "partial.json"))
    return dump_run(a, route, os.path.join(out_dir, "run.json"))


def chapter_pass(b, a, rng, rooms, gdist, fixed_route, out_dir, budget, seed_run=None):
    os.makedirs(os.path.join(out_dir, "rooms"), exist_ok=True)
    by = {r["name"]: r for r in rooms}
    s = b.reset(a.area, a.start, full=True)
    b.save_state("r0")
    route, banned, visited = [], set(), [s["room"]]
    while True:
        k, room = len(route), visited[-1]
        if room == a.final:
            cands = [None]
        elif fixed_route:
            cands = [by[fixed_route[k + 1]]]
        else:
            cands = [r for r in rooms if r["name"] not in visited and (room, r["name"]) not in banned
                     and touching(by[room], r) and r["name"] in gdist]
            cands.sort(key=lambda r: gdist[r["name"]])
        res = None
        for target in cands:
            rs = RoomSearch(b, f"r{k}", room, target, a.final, rng)
            tname = target["name"] if target else "chapter end"
            if target is not None and not np.isfinite(rs.rmap.dist).any():
                log(f"  room {room} -> {tname}: no opening on that side, skipped")
                continue
            extra = rs.rmap.summary()
            seeded = None
            log(f"  room {k + 1} '{room}' -> {tname}" + (f"  (special solids: {extra})" if extra else ""))
            if seed_run and k < len(seed_run["rooms"]) and seed_run["rooms"][k]["room"] == room:
                # start from the best known inputs for this room, if they still work from this entry state
                o, frames, _ = rs.play(seed_run["rooms"][k]["segs"])
                if o == "ok":
                    rs.offer(seed_run["rooms"][k]["segs"], frames)
                    seeded = dict(frames=frames, segs=[list(x) for x in seed_run["rooms"][k]["segs"]])
                    log(f"    previous best still works here: {frames} frames")
            res = rs.run(budget["max_noclear"], budget["extra_min"], budget["extra_max"], a.explore)
            if seeded and res["best"] and res["best"]["frames"] >= seeded["frames"]:
                # no gain: keep the seed's exact inputs, so the next room is entered in the same
                # state and its own seed inputs still work (an equal-time variant would break them)
                res["best"] = seeded
            json.dump(res, open(os.path.join(out_dir, "rooms", f"{k:02d}_{room}_to_{tname.replace(' ', '_')}.json"), "w"))
            if res["best"]:
                break
            log(f"    no way found to {tname} in {res['seconds']:.0f} s")
            res = None
        if res is None:
            if not route:
                raise SystemExit("could not leave the first room")
            prev = route.pop()
            visited.pop()
            banned.add((prev["room"], room))
            log(f"  dead end in '{room}': going back to '{prev['room']}' and avoiding it")
            continue
        # play the best route to the next room and take the entry savestate there
        o, frames, s = rs.play(res["best"]["segs"])
        assert o == "ok", o
        entry = dict(room=room, target=res["target"], frames=frames, segs=res["best"]["segs"], idle=0)
        route.append(entry)
        log(f"    best: {frames} frames ({frames / 60:.2f} s), {res['iterations']} iterations, "
            f"{res['seconds']:.0f} s of search")
        if room == a.final:
            break
        entry["idle"], s = settle(b, a.final)
        for _ in range(30):
            try:
                b.save_state(f"r{k + 1}")
                break
            except BridgeError:
                s = b.step(0, 1)
                entry["idle"] += 1
        else:
            raise SystemExit("could not take a savestate in room " + s["room"])
        visited.append(s["room"])
        dump_run(a, route, os.path.join(out_dir, "partial.json"))
    return dump_run(a, route, os.path.join(out_dir, "run.json"))


def dump_run(a, route, path):
    segs = []
    for r in route:
        segs += r["segs"]
        if r["idle"]:
            segs.append([0, r["idle"]])
    run = dict(area=a.area, room=a.start, frames=sum(n for _, n in segs), segments=segs,
               rooms=[dict(room=r["room"], target=r["target"], frames=r["frames"], idle=r["idle"], segs=r["segs"])
                      for r in route])
    json.dump(run, open(path, "w"))
    return run


def verify(b, a, run):
    """Replay the whole run from a fresh chapter load, without savestates."""
    s = b.reset(a.area, a.start, full=True)
    for m, n in run["segments"]:
        s = b.step(m, n)
    done = bool(s.get("completed") or (s.get("cutscene") and s.get("room") == a.final))
    return done, s.get("time"), s.get("deaths"), s.get("room")


def film(b, a, run, path):
    """Replay the run at normal speed and save the gameplay as an mp4."""
    import tempfile

    from realgame_watch import raw_to_mp4
    raw = os.path.join(tempfile.gettempdir(), "celeste_rl_chapter.raw")
    b.set_draw_every(1)
    b.reset(a.area, a.start, full=True)
    b.set_paced(True)
    b.record(raw)
    for m, n in run["segments"]:
        b.step(m, n)
    b.step(0, 120)
    b.record(None)
    b.set_paced(False)
    raw_to_mp4(raw, path, scale=3)
    os.remove(raw)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--start", default="1")
    ap.add_argument("--final", default="end")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--explore", type=int, default=25)
    ap.add_argument("--max_noclear", type=float, default=900, help="seconds to try one exit before giving up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--route", default=None, help="comma-separated room names to follow, e.g. 1,2,3,4,3b,...,end")
    ap.add_argument("--seed_from", default=None, help="run.json or partial.json whose per-room inputs seed the search")
    ap.add_argument("--window", type=int, default=1, choices=[1, 2],
                    help="2 = search rooms two at a time (sliding window), so that the way a room is left "
                         "is optimised for the next room too")
    ap.add_argument("--min_break", type=int, default=20,
                    help="with --window 2: frames a line must gain to be taken although it breaks the known "
                         "inputs of the rooms after it")
    ap.add_argument("--cost", default="frames", choices=("frames", "timer"),
                    help="with --window 2, what is minimised: every frame played, or the frames of the chapter timer "
                         "(a dash freezes the game for 3 frames the timer does not count); runs are then compared by chapter timer")
    ap.add_argument("--out", default="realgame/runs/chapter1")
    a = ap.parse_args()
    global COST_TIMER
    COST_TIMER = a.cost == "timer"
    os.makedirs(a.out, exist_ok=True)
    LOG = open(os.path.join(a.out, "log.txt"), "a")
    t_end = time.time() + a.hours * 3600

    b = Bridge(timeout=300)
    b.sock.settimeout(None)   # a sleeping PC must pause the search, not kill it
    b.set_draw_every(0)
    b.set_paced(False)
    b.reset(a.area, a.start, full=True)
    rooms = b.rooms()
    gdist = graph_dist(rooms, a.final)
    log(f"chapter {a.area}: {len(rooms)} rooms, start '{a.start}' is {gdist.get(a.start)} rooms from '{a.final}'")

    best_path = os.path.join(a.out, "best.json")
    best = json.load(open(best_path)) if os.path.exists(best_path) else None
    fixed_route = [r["room"] for r in best["rooms"]] if best else None
    if a.route:
        fixed_route = a.route.split(",")
    seed = best or (json.load(open(a.seed_from)) if a.seed_from else None)
    p = 1
    while os.path.exists(os.path.join(a.out, f"pass{p}")):
        p += 1
    while time.time() < t_end:
        rng = np.random.default_rng(a.seed + p)
        scale = min(4.0, 1.0 + 0.5 * (p - 1)) if fixed_route else 1.0
        budget = dict(max_noclear=a.max_noclear, extra_min=40 * scale, extra_max=150 * scale)
        log(f"=== pass {p} (seed {a.seed + p}, {'fixed route' if fixed_route else 'finding the route'}"
            f"{', two-room window' if a.window == 2 else ''}) ===")
        if a.window == 2:
            if not fixed_route:
                raise SystemExit("--window 2 needs a room route: pass --route or start from a best.json")
            run = window_pass(b, a, rng, rooms, fixed_route, os.path.join(a.out, f"pass{p}"), budget, best or seed)
        else:
            run = chapter_pass(b, a, rng, rooms, gdist, fixed_route, os.path.join(a.out, f"pass{p}"), budget, best or seed)
        ok, igt, deaths, room = verify(b, a, run)
        run.update(verified=ok, chapter_time=igt, deaths=deaths)
        json.dump(run, open(os.path.join(a.out, f"pass{p}", "run.json"), "w"))
        log(f"pass {p}: {run['frames']} frames, replay from a fresh load: "
            f"{'chapter completed' if ok else 'FAILED in room ' + str(room)}, chapter timer {igt} s, deaths {deaths}")
        if COST_TIMER and best is not None and igt is not None and best.get("chapter_time") is not None:
            faster = igt < best["chapter_time"] - 1e-6
        else:
            faster = best is None or run["frames"] < best["frames"]
        if ok and faster:
            best = run
            json.dump(best, open(best_path, "w"))
            open(os.path.join(a.out, "best.tas"), "w").write("\n".join(build_tas(best)) + "\n")
            log(f"NEW BEST: {best['frames']} frames, chapter timer {igt} s -> best.json, best.tas")
            if not a.no_video:
                try:
                    film(b, a, best, os.path.join(a.out, "best.mp4"))
                    log("filmed best.mp4")
                except Exception as e:   # never let the camera stop the search
                    log(f"video failed: {e!r}")
                b.set_paced(False)
                b.set_draw_every(0)
        if ok and fixed_route is None:
            fixed_route = [r["room"] for r in run["rooms"]]
        p += 1
    b.set_draw_every(1)
    b.close()
    log("time budget used up" + (f"; best {best['frames']} frames, chapter timer {best['chapter_time']} s" if best else ""))


if __name__ == "__main__":
    main()
