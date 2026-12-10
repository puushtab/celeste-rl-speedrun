"""Cooperative window search with Go-With-Uncertainty exploration.

Built on realgame_parallel.py (same instances, same sharing of every faster exit, same library,
same replay of the finished run from a fresh chapter load) with four additions:

* --window 2: the instances search two consecutive rooms as ONE episode, from the entry state of
  the first to the exit of the second, and the window slides one room at a time (as WindowSearch
  of realgame_chapter.py, here for N instances and with everything the cooperative search has:
  speed cells, time-based cell choice, technique macros, repair of routes that fail, exits that
  keep the next rooms' inputs working). An input that costs a frame in the first room is kept when
  it saves two in the second: this is what optimises the way a room is left.
  --window 3 searches three rooms as one episode where the two transitions inside the window are
  sideways (the rooms touch by a vertical edge: the game keeps the player's height and speed through
  such a transition, and resets the speed on an upward one), and two rooms elsewhere; --wide all
  uses three rooms everywhere. --only_wide gives the search time to the three-room windows only: the
  other windows just replay what the run has.

* --gowu P: a share P of the exploration steps is a Go-With-Uncertainty descent (Mhammedi and Cohan,
  arXiv 2603.22273) instead of a burst of random inputs from an archive cell. From a start state,
  --particles short random bursts are played, each from the same savestate; the winner is the
  burst that ends with the lowest estimated total time (time used + time still needed, in bins of
  --g_bin frames), ties broken by the highest uncertainty of the state it reached; the descent
  continues from the winner. If every burst dies, it goes back one to three winners. Uncertainty
  is a random network distillation error: a fixed random function of the player's state (position,
  speed, dashes, stamina, ...) and a predictor of it trained on every state visited, so it is high
  where the search has not been. One estimator per instance and per window.
  Start states do not come from the cell archive only: half of the descents start from a state of
  the best route, cut at a random frame, with exactly the speed and timers the route has there.

* --extra: the buttons a TAS file has and the 7-button set lacks (bridge mod 0.3): a second jump
  key, so that jump can be pressed again on the very next frame, and the crouch dash. Random
  inputs, input edits and three more technique macros use them.

* --read: folders of other searches that are only read (their best runs and library), never written.

    python scripts/realgame_gowu.py --ports 32338,...,32353 --out runs/new/combined/coop --share runs/new/combined \
        --read runs/31874558 --seed_from report/realgame/results/chapter1_best.json \
        --window 2 --gowu 0.4 --extra --cost timer --time_pick --speed_cells --macros 0.2 --library

Output as realgame_parallel.py: log.txt, pass<N>/rooms/*.json (one per room), pass<N>/run.json, best.json, best.tas.
"""
import argparse
import copy
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realgame_chapter as rc  # noqa: E402
import realgame_parallel as rp  # noqa: E402
from celeste_rl.realgame.bridge import Bridge, BridgeError, action_to_mask  # noqa: E402
from celeste_rl.realgame.export_tas import build as build_tas  # noqa: E402

OPT = rp.OPT
OPT.update(gowu=0.0, particles=6, g_bin=6, extra=False)
B_L, B_R, B_U, B_D, B_J, B_X, B_G = 1, 2, 4, 8, 16, 32, 64
B_K, B_Z = 128, 512         # second jump key, crouch dash (256 and 1024 are the second dash and crouch dash keys)
IDLE = 39                   # frames of the chapter timer a room transition takes
TICK = rp.TICK
tf = rp.tf


def rand_mask(rng, prev):
    """One random button set; with --extra, a jump right after a jump is sometimes a new press
    (second key) and a dash is sometimes a crouch dash."""
    m = action_to_mask(int(rng.integers(72)))
    if OPT["extra"]:
        if (m & B_J) and prev is not None and (prev & (B_J | B_K)) and rng.random() < 0.5:
            m = (m ^ B_J) | (B_J if (prev & B_K) else B_K)
        if (m & B_X) and rng.random() < 0.15:
            m = (m ^ B_X) | B_Z
    return m


def macro(rng, s):
    """rp.macro, plus three techniques that need the extra buttons."""
    if not OPT["extra"] or rng.random() < 0.6:
        return rp.macro(rng, s)
    vx = s["player"]["vx"] if s and "player" in s else 0.0
    d = B_R if (vx > 30 or (abs(vx) <= 30 and rng.random() < 0.5)) else B_L
    if rng.random() < 0.2:
        d = B_L + B_R - d
    w = int(rng.integers(3, 13))
    j = int(rng.choice([1, 2, 4, 8, 12, 16]))
    kind = int(rng.integers(4))
    if kind == 0:      # crouch dash forward on the ground, jump out of it
        return [[d | B_Z, 1], [d, w], [d | B_J, j]]
    if kind == 1:      # short hop, crouch dash forward, jump out of it
        return [[d | B_J, int(rng.integers(1, 6))], [d | B_Z, 1], [d, w], [d | B_J, j]]
    if kind == 2:      # two presses of jump on consecutive frames (the second with or without grab)
        g = B_G if rng.random() < 0.5 else 0
        return [[d | B_J | g, int(rng.integers(1, 3))], [d | B_K, j]]
    return [[B_D | B_X, 1], [B_D, int(rng.integers(2, 8))], [d | B_J, j]]      # dash down, jump as it ends


def mutate(rng, segs, pick=None):
    """rp.mutate, then sometimes an edit with the extra buttons: jump <-> second jump key, dash <->
    crouch dash, or a jump pressed again in the middle of a segment that holds it."""
    segs = MUTATE0(rng, segs, pick)
    if OPT["extra"] and segs and rng.random() < 0.25:
        i = int(rng.integers(len(segs)))
        m, n = segs[i]
        r = rng.random()
        if r < 0.4 and (m & (B_J | B_K)):
            if n >= 2:
                c = int(rng.integers(1, n))
                other = (m & ~(B_J | B_K)) | (B_K if (m & B_J) else B_J)
                segs[i:i + 1] = [[m, c], [other, n - c]]
        elif r < 0.7 and bool(m & B_J) != bool(m & B_K):
            segs[i][0] = m ^ (B_J | B_K)
        elif bool(m & B_X) != bool(m & B_Z):
            segs[i][0] = m ^ (B_X | B_Z)
    return segs


MUTATE0 = rp.mutate


def prefix(segs, frames):
    """The first `frames` frames of an input list."""
    out = []
    for m, n in segs:
        if frames <= 0:
            break
        out.append([m, min(n, frames)])
        frames -= n
    return out


class RND:
    """Random network distillation on a state vector. The target is a fixed random function; the
    predictor has a fixed random first layer and an output layer trained online (normalised LMS).
    The error is high for states unlike those seen and falls as a region is visited."""

    def __init__(self, dim, rng, width=256, out=12):
        self.wt = rng.normal(0, 0.6, (dim, out))
        self.bt = rng.uniform(0, 2 * np.pi, out)
        self.wp = rng.normal(0, 0.6, (dim, width))
        self.bp = rng.uniform(0, 2 * np.pi, width)
        self.a = np.zeros((width, out))

    def err(self, x):
        phi = np.cos(x @ self.wp + self.bp)
        return phi, np.cos(x @ self.wt + self.bt) - phi @ self.a

    def novelty(self, x):
        return float(np.mean(self.err(x)[1] ** 2))

    def learn(self, xs):
        for x in xs:
            phi, e = self.err(x)
            self.a += 0.5 * np.outer(phi, e) / (phi @ phi + 1e-6)


class GowuSearch(rp.CoopSearch):
    """A cooperative room search whose episode is a window of consecutive rooms (`stages`), with
    Go-With-Uncertainty descents next to the bursts from archive cells."""

    def __init__(self, b, slot, stages, final, rng, p_polish, nxt=()):
        self.stages = stages                # [(room name, target room or None), ...]
        self.stage, self.real, self.marks = 0, 0, []
        self.rmaps, self.L = {}, {}         # per stage: the room's map, and the path length from its first entry point
        self.n_gowu = self.gowu_exits = self.gowu_gains = self.rollbacks = self.bursts = 0
        self.in_gowu = False
        super().__init__(b, slot, stages[0][0], stages[0][1], final, rng, p_polish, nxt)
        self.rmaps[0] = self.rmap
        for c in self.archive.values():
            c["stage"] = 0
        self.rnd = RND(len(self.feat(b.state())), rng)

    # ---- the episode: several rooms, the transitions played as the chapter plays them

    def at(self, j):
        self.stage = j
        self.room, self.target = self.stages[j]
        self.rmap = self.rmaps.get(j)

    def begin(self):
        s = self.b.load_state(self.slot)
        self.at(0)
        self.real, self.marks, self.used = 0, [], 0
        return s

    def step(self, m, n):
        """One input of an episode. Returns (state, outcome); leaving a room of the window for the
        next one is not an outcome: the transition is waited out and the episode goes on."""
        s = self.b.step(m, n)
        self.real += n
        self.used += 1
        o = self.outcome(s)
        if o == "ok" and self.stage + 1 < len(self.stages):
            cost = self.cost(s, self.real)
            idle, s = rc.settle(self.b, self.final)
            self.real += idle
            j = self.stage + 1
            if s.get("room") != self.stages[j][0] or s.get("died") or "player" not in s:
                return s, "died"
            self.marks.append((self.used, cost, idle, self.cost(s, self.real)))     # segments, cost at the exit, idle frames, cost at the entry
            if j not in self.rmaps:
                t = self.stages[j][1]
                self.rmaps[j] = rc.RoomMap(self.b, [t] if t else [], exclude=set())
                p = s["player"]
                self.L[j] = self.rmaps[j].distance(p["x"], p["y"])
            self.at(j)
            return s, None
        return s, o

    def restore(self, snap):
        self.at(snap[0])
        self.real, self.marks, self.used = snap[1], list(snap[2]), snap[3]

    def D(self, stage, d):
        """Path length to the end of the window from a point at path distance d of its room's exit."""
        return d + sum(self.L.get(j, rc.STAGE_GAP) for j in range(stage + 1, len(self.stages)))

    def key(self, s):
        return (self.stage,) + super().key(s)

    def feat(self, s):
        p = s["player"]
        bx, by = (s.get("bounds") or [0, 0])[:2]
        return np.array([4.0 * self.stage, (p["x"] - bx) / 8.0, (p["y"] - by) / 8.0, p["vx"] / 60.0, p["vy"] / 60.0,
                         float(p["dashes"]), p["stamina"] / 27.5, 2.0 * bool(p.get("on_ground")), 2.0 * bool(p.get("ducking")),
                         float(p.get("state", 0)), float(s.get("breakables", 0))])

    def play(self, segs):
        self.begin()
        s = None
        for m, n in segs:
            s, o = self.step(m, n)
            if o:
                return o, self.cost(s, self.real), s
        return None, self.cost(s, self.real), s

    def note(self, s, frames, segs):
        """Archive the state reached by `segs` if its cell is new or was reached later. Returns the cell key."""
        k = self.key(s)
        old = self.archive.get(k)
        if old is None or frames < old["frames"]:
            p = s["player"]
            self.archive[k] = dict(frames=frames, segs=[list(x) for x in segs], dist=self.rmap.distance(p["x"], p["y"]),
                                   stage=self.stage, visits=0 if old is None else old["visits"])
        return k

    def walk(self, segs, record_path=False):
        self.begin()
        frames, done, path = 0, [], {}
        self.walk_dist = np.inf
        for m, n in segs:
            s, o = self.step(m, n)
            frames = self.cost(s, self.real)
            done.append([m, n])
            if o:
                if record_path and o == "ok":
                    self.path, self.path_of, self.path_segs = path, frames, done
                return o, frames, done
            k = self.note(s, frames, done)
            path.setdefault(k, (len(done), frames))
            p = s["player"]
            self.walk_dist = min(self.walk_dist, self.D(self.stage, self.rmap.distance(p["x"], p["y"])))
        return None, frames, done

    # ---- choosing where to explore from

    def speed(self):
        if self.best is None:
            return 2.5
        return max(1.5, 1.25 * self.D(0, self.d0) / max(self.best["frames"] - IDLE * (len(self.stages) - 1), 1))

    def h1(self, s):
        """Estimated frames still needed from state `s` to the end of the window."""
        if self.best is not None and self.path_of == self.best["frames"]:
            on = self.path.get(self.key(s))
            if on:
                return self.path_of - on[1]
        p = s["player"]
        return (self.D(self.stage, self.rmap.distance(p["x"], p["y"])) / self.speed()
                + IDLE * (len(self.stages) - 1 - self.stage))

    def pick(self):
        """CoopSearch.pick with the window's path lengths."""
        if self.sel is None or self.n_pick % 8 == 0:
            keys = list(self.archive)
            cells = [self.archive[k] for k in keys]
            vis = np.sqrt(np.array([c["visits"] for c in cells], dtype=float) + 1.0)
            st = np.array([c.get("stage", 0) for c in cells])
            d = np.array([self.D(c.get("stage", 0), c["dist"]) for c in cells], dtype=float)
            p = 1.0 / vis / (1.0 + d / 24.0) ** 2
            p /= p.sum()
            if OPT["time_pick"]:
                g = np.array([c["frames"] for c in cells], dtype=float)
                h = d / self.speed() + IDLE * (len(self.stages) - 1 - st)
                if self.best is not None and self.path_of == self.best["frames"]:
                    for i, k in enumerate(keys):
                        on = self.path.get(k)
                        if on:
                            h[i] = self.path_of - on[1]
                f = g + h
                wt = np.exp(-(f - f.min()) / 15.0) / vis
                p = 0.5 * p + 0.5 * wt / wt.sum()
            self.sel = (cells, p)
        self.n_pick += 1
        cells, p = self.sel
        return cells[self.rng.choice(len(cells), p=p)]

    # ---- exploration

    def burst(self, segs, s, steps, feats=None):
        """`steps` random inputs (button sets or technique macros) from the current game state, which
        `segs` reached. Returns (inputs from the entry state, last state, outcome or None, cost,
        best splice seen)."""
        rng = self.rng
        prev, todo, n_seg, splice, o = None, [], 0, None, None
        frames = self.cost(s, self.real)
        self.bursts += 1
        while n_seg < steps or todo:
            if not todo:
                if OPT["macros"] and rng.random() < OPT["macros"]:
                    todo, prev = macro(rng, s), None
                    self.macros += 1
                else:
                    m = prev if (prev is not None and rng.random() < 0.5) else rand_mask(rng, prev)
                    todo, prev = [[m, int(rng.choice([1, 2, 2, 3, 4, 4, 6, 8, 12]))]], m
            m, n = todo.pop(0)
            n_seg += 1
            s, o = self.step(m, n)
            segs.append([m, n])
            frames = self.cost(s, self.real)
            if o:
                self.outcomes[o] = self.outcomes.get(o, 0) + 1
                if o == "ok":
                    self.clears += 1
                    if self.exited(segs, frames):
                        self.improved = True
                        self.gowu_gains += self.in_gowu
                break
            if self.best is not None and frames >= self.best["frames"]:
                o = "late"
                break
            k = self.note(s, frames, segs)
            if feats is not None:
                feats.append(self.feat(s))
            on_path = self.path.get(k) if self.best is not None else None
            if on_path and on_path[1] - frames >= 2 and (splice is None or on_path[1] - frames > splice[0]):
                splice = (on_path[1] - frames, [list(x) for x in segs], on_path[0])
        return segs, s, o, frames, splice

    def try_splice(self, splice):
        """A cell of the best route was reached sooner: try the rest of the best route from it."""
        if splice is not None and self.best is not None and self.path_of is not None:
            self.splices += 1
            cand = splice[1] + [list(x) for x in self.path_segs[splice[2]:]]
            o, f, done = self.walk(cand)
            if o == "ok" and self.exited(done, f):
                self.splice_ok += 1
                self.improved = True

    def explore(self, n_explore):
        if self.best is not None and (self.path_of is None or self.best["frames"] < self.path_of):
            self.walk(self.best["segs"], record_path=True)     # refresh the cells of the best route
        if OPT["gowu"] and self.rng.random() < OPT["gowu"]:
            self.in_gowu = True
            try:
                self.gowu()
            finally:
                self.in_gowu = False
            return
        c = self.pick()
        c["visits"] += 1
        o, frames, s = self.play(c["segs"])
        if o:
            return
        if s is None:
            s = self.b.state()
        _, _, _, _, splice = self.burst([list(x) for x in c["segs"]], s, n_explore)
        self.try_splice(splice)

    def back(self, snap):
        """Back to the savestate of this descent. False when the game refuses to load it, which ends
        the descent (seen once in about three hours on 16 instances; it used to take the instance out)."""
        try:
            self.b.load_state("g")
        except BridgeError:
            try:
                self.b.step(0, 1)
                self.b.load_state("g")
            except BridgeError:
                return False
        self.restore(snap)
        return True

    def gowu(self):
        """One Go-With-Uncertainty descent (see the module docstring)."""
        rng, b = self.rng, self.b
        self.n_gowu += 1
        if self.best is not None and rng.random() < 0.5:
            base = self.safe if (self.safe is not None and rng.random() < 0.3) else self.best
            segs = prefix(base["segs"], int(rng.integers(0, max(1, sum(n for _, n in base["segs"])))))
        else:
            c = self.pick()
            c["visits"] += 1
            segs = [list(x) for x in c["segs"]]
        o, g, s = self.play(segs)
        if o:
            return
        if s is None:
            s = b.state()
        stack, top = [], None
        for _ in range(int(rng.integers(2, 7))):
            if self.best is not None and g >= self.best["frames"]:
                break
            try:
                b.save_state("g")
            except BridgeError:
                break
            snap = (self.stage, self.real, list(self.marks), self.used)
            cands, feats, lost = [], [], False
            for p in range(OPT["particles"]):
                if p and not self.back(snap):
                    lost = True
                    break
                full, s2, o, g2, splice = self.burst([list(x) for x in segs], s, int(rng.integers(2, 7)), feats)
                if splice is not None and (top is None or splice[0] > top[0]):
                    top = splice
                if o == "ok":
                    self.gowu_exits += 1
                elif o is None:
                    cands.append((g2 + self.h1(s2), self.rnd.novelty(self.feat(s2)), full[len(segs):], g2))
            self.rnd.learn(feats)
            if lost:
                break
            if not cands:            # every burst died, left the room or is too late: go back one to three winners
                self.rollbacks += 1
                if not stack:
                    break
                i = max(0, len(stack) - int(rng.integers(1, 4)))
                segs, stack = segs[:stack[i]], stack[:i]
                o, g, s = self.play(segs)
                if o:
                    break
                if s is None:
                    s = b.state()
                continue
            if rng.random() < 0.2:
                w = max(cands, key=lambda c: c[1])                                       # by uncertainty alone
            else:
                w = max(cands, key=lambda c: (-int(c[0] // OPT["g_bin"]), c[1]))          # by time, then uncertainty
            stack.append(len(segs))
            if not self.back(snap):
                break
            for m, n in w[2]:
                s, o = self.step(m, n)
            segs, g = segs + w[2], w[3]
        self.try_splice(top)


def stages_of(room, tname, by):
    """`room` is "A" or "A>B" (a window); the last room of it leads to `tname` (None: the chapter end)."""
    names = room.split(">")
    out = []
    for j, name in enumerate(names):
        t = names[j + 1] if j + 1 < len(names) else tname
        out.append((name, by[t] if t else None))
    return out


def worker(idx, port, conn, a):
    """rp.worker with the window search: `room` may be "A>B", `advance` plays the first room of the
    window only, `split` tells where a window's inputs change room."""
    rc.log = lambda msg: None
    try:
        b = Bridge(port=port, timeout=180)
        if OPT["extra"] and not b.call("hello").get("extra_keys_ok"):
            raise BridgeError("this game instance runs a bridge mod older than 0.3 (no second jump key, no crouch dash)")
        b.set_draw_every(0)
        b.set_paced(False)
        by, rs = None, None
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "quit":
                break
            if cmd == "begin":
                s = b.reset(a.area, a.start, full=True)
                if by is None:
                    by = {r["name"]: r for r in b.rooms()}
                b.save_state("r0")
                conn.send(("entered", idx, 0, rp.sig(s)))
            elif cmd == "room":
                _, k, room, tname, seed_segs, seed, p_polish, n_explore, nxt, others = msg
                rng = np.random.default_rng(seed)
                rs = GowuSearch(b, f"r{k}", stages_of(room, tname, by), a.final, rng, p_polish, nxt)
                if seed_segs:
                    rs.seed(seed_segs)
                info = dict(seed_ok=rs.best is not None, seed_safe=rs.safe is not None,
                            seed_frames=rs.best["frames"] if rs.best else None)
                info["others"] = [rs.try_route(frames, segs) for frames, segs in others
                                  if rs.best is None or frames < rs.best["frames"]]
                rs.safe_new = False
                conn.send(("ready", idx, rs.best["frames"] if rs.best else None, rs.best["segs"] if rs.best else None,
                           rs.safe["frames"] if rs.safe else None, rs.safe["segs"] if rs.safe else None, info))
                stop = False
                while not stop:
                    while conn.poll():
                        m = conn.recv()
                        if m[0] == "stop":
                            stop = True
                        elif m[0] == "best":
                            bad = rs.adopt(m[1], m[2])
                            if bad:
                                conn.send(("mismatch", idx, bad))
                        elif m[0] == "safe":
                            bad = rs.adopt_safe(m[1], m[2])
                            if bad:
                                conn.send(("mismatch", idx, bad))
                    if stop:
                        break
                    rs.iters += 1
                    rs.improved = False
                    if rs.best is None and rs.rep is not None and rng.random() < 0.7:
                        rs.repair()
                    elif rs.alts and rng.random() < 0.25 and rs.live_alts():
                        rs.repair_alt()
                    elif rs.best is not None and rng.random() < rs.p_polish:
                        rs.polish()
                    else:
                        rs.explore(n_explore)
                    if rs.improved:
                        conn.send(("best", idx, rs.best["frames"], rs.best["segs"]))
                    if rs.safe_new:
                        rs.safe_new = False
                        conn.send(("safe", idx, rs.safe["frames"], rs.safe["segs"]))
                conn.send(("done", idx, dict(iterations=rs.iters, cells=len(rs.archive), clears=rs.clears,
                                             polish_gains=rs.polish_ok, splices=rs.splices, splice_gains=rs.splice_ok,
                                             repairs=rs.repairs, tests=rs.tests, safe_gains=rs.safe_gains,
                                             alt_tries=rs.alt_tries, alt_gains=rs.alt_ok, macros=rs.macros,
                                             outcomes=rs.outcomes)))
            elif cmd == "bounds":         # where every room of the chapter is (needs a "begin" before)
                conn.send(("bounds", idx, {name: r.get("bounds") for name, r in by.items()}))
            elif cmd == "extra":          # counters of the last room search that rp.search_room does not collect
                conn.send(("extras", idx, dict(gowu=rs.n_gowu, gowu_exits=rs.gowu_exits, gowu_gains=rs.gowu_gains,
                                               rollbacks=rs.rollbacks, bursts=rs.bursts, macros=rs.macros)))
            elif cmd == "split":          # where the inputs of a window change room
                o, f, s = rs.play(msg[1])
                conn.send(("splitted", idx, o, f, list(rs.marks)))
            elif cmd == "probe":
                _, k, jobs = msg
                out = []
                for n, rooms, tail in jobs:
                    s = b.load_state(f"r{k}")
                    total, frames, ok = 0, [], True
                    seq = [tuple(r) + (None,) for r in rooms] + [tuple(r) for r in tail]
                    for j, (room, tname, segs, want) in enumerate(seq):
                        if j > 0:
                            idle, s = rp.enter(b, a.final, "t")
                            if idle is None or s.get("room") != room:
                                ok = False
                                break
                            if j <= len(rooms):
                                total += idle
                        t_in = tf(s) if OPT["timer"] else 0
                        f, o, used = 0, None, 0
                        for m, d in segs:
                            s = b.step(m, d)
                            f += d
                            used += 1
                            o = rp.room_outcome(s, room, tname)
                            if o:
                                break
                        if OPT["timer"] and "time" in s:
                            f = tf(s) - t_in
                        if o != "ok" or (want is not None and used != len(segs)):
                            ok = False
                            break
                        if j < len(rooms):
                            total += f
                            frames.append(f)
                    out.append((n, total if ok else None, frames))
                conn.send(("probed", idx, out))
            elif cmd == "advance":        # play the first room of the window into the next room, savestate there
                _, k, segs = msg
                room, t = rs.stages[0]
                s, o = b.load_state(f"r{k}"), None
                for m, n in segs:
                    s = b.step(m, n)
                    o = rp.room_outcome(s, room, t["name"] if t else None)
                    if o:
                        break
                if o != "ok":
                    conn.send(("entered", idx, None, f"the best route gives '{o}' on this instance"))
                    continue
                idle, s = rp.enter(b, a.final, f"r{k + 1}")
                if idle is None:
                    conn.send(("entered", idx, None, s))
                    continue
                conn.send(("entered", idx, idle, rp.sig(s)))
            elif cmd == "measure":
                s = b.reset(a.area, a.start, full=True)
                out = []
                for r in msg[1]:
                    t_in, o = tf(s), None
                    for m, n in r["segs"]:
                        s = b.step(m, n)
                        o = rp.room_outcome(s, r["room"], r["target"])
                        if o:
                            break
                    if o != "ok":
                        out = None
                        break
                    out.append(tf(s) - t_in)
                    if r["target"]:
                        idle, s = rp.enter(b, a.final, "t")
                        if idle is None:
                            out = None
                            break
                conn.send(("measured", idx, out))
            elif cmd == "verify":
                s = b.reset(a.area, a.start, full=True)
                for m, n in msg[1]:
                    s = b.step(m, n)
                done = bool(s.get("completed") or (s.get("cutscene") and s.get("room") == a.final))
                conn.send(("verified", idx, done, s.get("time"), s.get("deaths"), s.get("room")))
    except Exception as e:
        try:
            conn.send(("dead", idx, repr(e)))
        except Exception:
            pass


def sideways(bounds, x, y):
    """Is the transition from room x to room y sideways? True when the two rooms touch by a vertical
    edge. `bounds` gives [x, y, width, height] per room name."""
    p, q = bounds.get(x), bounds.get(y)
    if not p or not q:
        return False
    touch = p[0] + p[2] == q[0] or q[0] + q[2] == p[0]
    return touch and min(p[1] + p[3], q[1] + q[3]) > max(p[1], q[1])


def extras(pool, active):
    """Sum of the instances' Go-With-Uncertainty counters for the room search that just ended."""
    pool.send(active, ("extra",))
    tot = Counter()
    for m in pool.gather("extras", active, 60).values():
        tot.update(m[2])
    return dict(tot)


def window_pass(pool, a, route_names, out_dir, seed_run, seed, budget, t_hard, others=None, passes=None):
    """One pass over the chapter with a sliding window of two or three rooms: the window starting at
    room k is searched from the entry state of room k, then room k is fixed to what the window chose
    and the window moves on, taking its choice for the other rooms as their seed."""
    os.makedirs(os.path.join(out_dir, "rooms"), exist_ok=True)
    n_rooms = len(route_names)
    plan = []
    for j, r in enumerate(seed_run["rooms"] if seed_run else []):
        if j >= n_rooms or r["room"] != route_names[j]:
            break
        plan.append(copy.deepcopy(r))
    active = pool.alive()
    pool.send(active, ("begin",))
    got = pool.gather("entered", active, 300)
    active = rp.agree(pool, got, "after the chapter load")
    route = []
    unit = "timer" if OPT["timer"] else "frames"

    def name(j):
        return route_names[j] if j < n_rooms else None

    def save(k, entry, stats):
        st = dict(stats, room=entry["room"], target=entry["target"], best=dict(frames=entry["frames"], segs=entry["segs"]), unit=unit)
        json.dump(st, open(os.path.join(out_dir, "rooms", f"{k:02d}_{entry['room']}_to_{(entry['target'] or 'chapter_end')}.json"), "w"))

    side = []                           # is the transition from room j to room j + 1 sideways?
    if a.window == 3 and a.wide == "sideways" and active:
        i = min(active)
        pool.send([i], ("bounds",))
        got = pool.gather("bounds", [i], 60).get(i)
        bounds = got[2] if got else {}
        side = [sideways(bounds, route_names[j], route_names[j + 1]) for j in range(n_rooms - 1)]
        rc.log("  sideways transitions: " + (", ".join(f"'{route_names[j]}' -> '{route_names[j + 1]}'"
                                                       for j in range(n_rooms - 1) if side[j]) or "none"))

    def width(k):
        w = min(a.window, n_rooms - k)
        if w == 3 and a.wide == "sideways" and not (side and side[k] and side[k + 1]):
            w = 2
        return w

    for k in range(n_rooms - 1):
        if not active:
            rc.log("  no instance left in this pass")
            return None
        w = width(k)
        names, tname = [name(k + j) for j in range(w)], name(k + w)
        rc.log(f"  window {k + 1} " + " + ".join(f"'{x}'" for x in names) + f" -> {tname or 'chapter end'}  ({len(active)} instances)")
        b = dict(budget)
        if time.time() > t_hard:
            b = dict(min=0, patience=0, max=0)
        elif a.only_wide and w < a.window:      # no search here, unless the run's route no longer works from this entry state
            b = dict(min=0, patience=0, max=0, repair=dict(min=30, patience=30, max=240))
        if time.time() <= t_hard and passes and k < len(plan):
            blocks = rp.block_candidates(passes, plan, k)[:rp.BLOCKS_EACH * len(active)]
            fit = rp.probe_blocks(pool, active, k, route_names, plan, blocks) if blocks else None
            active &= pool.alive()
            if fit:
                gain, routes, frames = fit
                was = [plan[k + j]["frames"] for j in range(len(routes))]
                for j, (_, segs) in enumerate(routes):
                    plan[k + j] = dict(plan[k + j], frames=frames[j], segs=segs)
                rc.log(f"    {len(routes)} rooms of another pass fit here and save {gain} frames: "
                       f"{'+'.join(map(str, frames))} instead of {'+'.join(map(str, was))} ({len(blocks)} such runs of rooms tried)")
        have = k + w - 1 < len(plan)
        seed_segs = sum((plan[j]["segs"] for j in range(k, min(k + w, len(plan)))), []) if k < len(plan) else None
        nxt = [(name(j), name(j + 1), plan[j]["segs"], plan[j]["frames"])
               for j in range(k + w, min(k + w + a.lookahead, len(plan)))]
        combos = []                      # the other runs' routes for one room of the window, with the plan's routes for the others
        if have and others:
            for j in range(w):
                for f, segs in others.get(k + j, []):
                    total = f + IDLE * (w - 1) + sum(plan[k + i]["frames"] for i in range(w) if i != j)
                    combos.append((total, sum((segs if i == j else plan[k + i]["segs"] for i in range(w)), [])))
            combos = sorted(combos, key=lambda x: x[0])[:rp.OTHER_ROUTES]
        fastest, safe, stats = rp.search_room(pool, active, a, k, ">".join(names), tname, seed_segs, nxt, combos,
                                              seed + 100003 * k, b, t_hard + 600)
        active &= pool.alive()
        stats.update(extras(pool, active))
        best, note = fastest, ""
        if fastest and nxt:
            if safe and safe[0] - fastest[0] <= a.break_gain:
                best = safe
                if safe[0] > fastest[0]:
                    note = f"; kept this one, after which the next rooms' inputs still work (fastest found: {fastest[0]} frames)"
            elif safe:
                note = f"; taken although it breaks the next rooms' inputs ({safe[0] - fastest[0]} frames faster than the one that keeps them)"
            else:
                note = "; none found that keeps the next rooms' inputs working"
        stats["fastest"] = fastest[0] if fastest else None
        stats["safe"] = safe[0] if safe else None
        if best is None:
            rc.log(f"    no way found through the window in {stats['seconds']:.0f} s: pass abandoned")
            return None
        if not active:
            rc.log("    no instance left: pass abandoned")
            return None
        i = min(active)
        pool.send([i], ("split", best[1]))
        got = pool.gather("splitted", [i], 300).get(i)
        if not got or got[2] != "ok" or got[3] != best[0] or len(got[4]) != w - 1:
            rc.log(f"    the window's best inputs do not replay on instance {i} ({got[2:] if got else 'no answer'}): pass abandoned")
            return None
        marks = got[4]                   # per room change: (inputs played, cost at the exit, idle frames, cost at the entry)
        cuts = [0] + [m[0] for m in marks] + [len(best[1])]
        parts = [best[1][cuts[j]:cuts[j + 1]] for j in range(w)]
        costs = [(marks[j][1] if j < w - 1 else best[0]) - (marks[j - 1][3] if j else 0) for j in range(w)]
        idle_w = marks[0][2]
        was = [plan[k + j]["frames"] for j in range(w)] if have else None
        rc.log(f"    best: {best[0]} frames = " + " + transition + ".join(f"{costs[j]} in '{names[j]}'" for j in range(w))
               + (f" (were {' + '.join(map(str, was))})" if was else "")
               + f"; {stats['iterations']} iterations by {stats['instances']} instances in {stats['seconds']:.0f} s, "
               f"{stats['improvements']} shared improvements ({stats['polish_gains']} polish, {stats['splice_gains']} splice, "
               f"{stats.get('gowu_gains', 0)} from {stats.get('gowu', 0)} uncertainty descents with {stats.get('gowu_exits', 0)} exits)"
               + (f", {stats['mismatches']} MISMATCHES" if stats["mismatches"] else "") + note)
        entry = dict(room=names[0], target=names[1], frames=costs[0], segs=parts[0], idle=0)
        route.append(entry)
        save(k, entry, stats)
        pool.send(active, ("advance", k, parts[0]))
        got = pool.gather("entered", active, 300)
        active = rp.agree(pool, got, f"entering '{names[1]}'")
        if not active:
            rc.log("  no instance could enter the next room")
            return None
        entry["idle"] = next(m[2] for i, m in got.items() if i in active)
        if entry["idle"] != idle_w:
            rc.log(f"    note: the transition took {entry['idle']} frames here and {idle_w} inside the window search")
        for j in range(1, w):            # the window's choice for its other rooms seeds the next windows
            e = dict(room=names[j], target=name(k + j + 1), frames=costs[j], segs=parts[j], idle=0)
            if k + j < len(plan):
                plan[k + j] = dict(plan[k + j], frames=costs[j], segs=parts[j])
            else:
                plan.append(copy.deepcopy(e))
        rc.dump_run(a, route, os.path.join(out_dir, "partial.json"))
        if k == n_rooms - 2:             # the last window has two rooms: its second room ends the chapter
            last = dict(room=names[1], target=None, frames=costs[1], segs=parts[1], idle=0)
            route.append(last)
            save(k + 1, last, dict(seconds=0))
    run = rc.dump_run(a, route, os.path.join(out_dir, "run.json"))
    run["unit"] = unit
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", required=True, help="comma-separated bridge ports, one per game instance")
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--route", default=rp.CH1_ROUTE)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--explore", type=int, default=25)
    ap.add_argument("--max_noclear", type=float, default=900)
    ap.add_argument("--min_time", type=float, default=60, help="least search time per window, in seconds, in the first pass")
    ap.add_argument("--patience", type=float, default=60, help="leave a window after this long without improvement (first pass)")
    ap.add_argument("--max_time", type=float, default=480, help="most search time per window (first pass)")
    ap.add_argument("--max_scale", type=float, default=3.0)
    ap.add_argument("--first_scale", type=float, default=1.0)
    ap.add_argument("--lookahead", type=int, default=2)
    ap.add_argument("--break_gain", default="24",
                    help="take the fastest exit over the one that keeps the next rooms' inputs only if it is this many frames "
                         "faster; several values, comma-separated, are used in turn, one per pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_from", default=None)
    ap.add_argument("--share", default=None, help="folder of this family of searches (their best runs and library are read)")
    ap.add_argument("--read", default=None, help="comma-separated folders of other searches, read only")
    ap.add_argument("--library", action="store_true")
    ap.add_argument("--cost", default="timer", choices=("frames", "timer"))
    ap.add_argument("--time_pick", action="store_true")
    ap.add_argument("--speed_cells", action="store_true")
    ap.add_argument("--macros", type=float, default=0.0)
    ap.add_argument("--window", type=int, default=2, choices=(1, 2, 3), help="rooms searched as one episode")
    ap.add_argument("--wide", default="sideways", choices=("sideways", "all"),
                    help="with --window 3: three rooms only where both transitions inside are sideways, or everywhere")
    ap.add_argument("--only_wide", action="store_true", help="with --window 3: search time for the three-room windows only")
    ap.add_argument("--speed_bands", default="60,200", help="limits of the horizontal speed bands of --speed_cells, px/s")
    ap.add_argument("--up_bands", default="150", help="limits of the upward speed bands of --speed_cells, px/s")
    ap.add_argument("--gowu", type=float, default=0.0, help="share of the exploration steps that are Go-With-Uncertainty descents")
    ap.add_argument("--particles", type=int, default=6, help="bursts per step of a descent")
    ap.add_argument("--g_bin", type=int, default=6, help="frames of estimated total time within which bursts tie and uncertainty decides")
    ap.add_argument("--extra", action="store_true", help="use the second jump key and the crouch dash (bridge mod 0.3)")
    ap.add_argument("--out", default="realgame/runs/gowu")
    a = ap.parse_args()
    OPT.update(timer=a.cost == "timer", speed_cells=a.speed_cells, time_pick=a.time_pick, macros=a.macros,
               gowu=a.gowu, particles=a.particles, g_bin=a.g_bin, extra=a.extra,
               speed_bands=rp.bands(a.speed_bands), up_bands=rp.bands(a.up_bands))
    rp.worker = worker
    rp.mutate = mutate
    if a.extra:
        rp.BITS = rp.BITS + [B_K, B_Z]
    route_names = a.route.split(",")
    a.start, a.final = route_names[0], route_names[-1]
    gains = [int(x) for x in str(a.break_gain).split(",")]
    a.break_gain = gains[0]
    os.makedirs(a.out, exist_ok=True)
    rc.LOG = open(os.path.join(a.out, "log.txt"), "a")
    t_end = time.time() + a.hours * 3600
    folders = [f for f in [a.share] + (a.read.split(",") if a.read else []) if f]

    ports = [int(p) for p in a.ports.split(",")]
    pool = rp.Pool(ports, a)
    rc.log(f"cooperative search on {len(ports)} instances (ports {ports[0]}..{ports[-1]}), route of {len(route_names)} rooms, "
           + ("room by room" if a.window == 1 else "windows of two rooms" if a.window == 2 else
              f"windows of three rooms ({'everywhere' if a.wide == 'all' else 'where both transitions are sideways, two elsewhere'}"
              + ("; search time for the three-room windows only)" if a.only_wide else ")")))
    rc.log(f"counting {'the frames of the chapter timer' if OPT['timer'] else 'every frame played'}"
           + ("; cells chosen by estimated total time and by distance" if a.time_pick else "")
           + (f"; cells hold the speed band (limits {a.speed_bands} px/s, upward {a.up_bands})" if a.speed_cells else "")
           + (f"; {100 * a.macros:.0f}% of the exploration inputs are technique macros" if a.macros else "")
           + (f"; {100 * a.gowu:.0f}% of the exploration steps are uncertainty descents ({a.particles} bursts per step)" if a.gowu else "")
           + ("; second jump key and crouch dash in use" if a.extra else ""))

    best_path = os.path.join(a.out, "best.json")
    best = json.load(open(best_path)) if os.path.exists(best_path) else None
    seed_run = best or (json.load(open(a.seed_from)) if a.seed_from else None)
    if seed_run:
        rc.log(f"starting from a run of {seed_run['frames']} frames, chapter timer {seed_run.get('chapter_time')} s"
               + ("" if best else f" ({a.seed_from})"))
    p = 1
    while os.path.exists(os.path.join(a.out, f"pass{p}")):
        p += 1
    first = p
    share0 = a.share
    while time.time() < t_end and pool.alive():
        scale = min(a.max_scale, a.first_scale + 0.5 * (p - first))
        budget = dict(min=a.min_time * scale, patience=a.patience * scale, max=a.max_time * scale)
        a.break_gain = gains[(p - first) % len(gains)]
        rc.log(f"=== pass {p} (seed {a.seed + p}, per {'window' if a.window >= 2 else 'room'}: at least {budget['min']:.0f} s, "
               f"stop after {budget['patience']:.0f} s without improvement, at most {budget['max']:.0f} s; a faster exit that breaks "
               f"the next rooms' inputs is taken from {a.break_gain + 1} frames of gain) ===")
        start = best or seed_run
        lib_routes, lib_passes, others = {}, [], {}
        for f in folders:                       # rp's readers take one folder: go through ours one by one
            a.share = f
            other = rp.best_elsewhere(a, route_names)
            if other and (start is None or rp.better(other[0], start)):
                start = other[0]
                rc.log(f"  starting this pass from {other[1]} ({start['frames']} frames, chapter timer {start.get('chapter_time')} s)")
        if OPT["timer"] and start and start.get("unit") != "timer":
            start = rp.to_timer(pool, start)
        for f in folders:
            a.share = f
            if a.library:
                r, ps = rp.read_library(f, route_names)
                lib_passes += ps
                for k, v in r.items():
                    lib_routes.setdefault(k, []).extend(v)
            for k, v in rp.other_routes(a, route_names, start, lib_routes).items():
                for fr, segs in v:
                    if all(segs != x for _, x in others.get(k, [])):
                        others.setdefault(k, []).append((fr, segs))
        a.share = share0
        others = {k: sorted(v, key=lambda x: x[0])[:rp.OTHER_ROUTES] for k, v in others.items()}
        if lib_passes:
            rc.log(f"  library: {len(lib_passes)} passes, {sum(len(v) for v in lib_routes.values())} room routes")
        do = window_pass if (a.window >= 2 and len(route_names) > 1) else rp.chapter_pass
        run = do(pool, a, route_names, os.path.join(a.out, f"pass{p}"), start,
                 (a.seed + p) * 1000003, budget, t_end, others, lib_passes)
        p += 1
        if run is None:
            continue
        checkers = sorted(pool.alive())[:2]
        pool.send(checkers, ("verify", run["segments"]))
        got = pool.gather("verified", checkers, 600)
        ok = bool(got) and all(m[2] for m in got.values()) and len(set(m[3] for m in got.values())) == 1
        igt, deaths, room = next(((m[3], m[4], m[5]) for m in got.values()), (None, None, None))
        run.update(verified=ok, chapter_time=igt, deaths=deaths)
        json.dump(run, open(os.path.join(a.out, f"pass{p - 1}", "run.json"), "w"))
        rc.log(f"pass {p - 1}: {run['frames']} frames, replay from a fresh load on {len(got)} instances: "
               f"{'chapter completed' if ok else 'FAILED in room ' + str(room)}, chapter timer {igt} s, deaths {deaths}")
        if ok and (best is None or rp.better(run, best)):
            best = run
            json.dump(best, open(best_path + ".tmp", "w"))
            os.replace(best_path + ".tmp", best_path)
            open(os.path.join(a.out, "best.tas"), "w").write("\n".join(build_tas(best)) + "\n")
            rc.log(f"NEW BEST: {best['frames']} frames, chapter timer {igt} s -> best.json, best.tas")
    pool.send(pool.alive(), ("quit",))
    rc.log("time budget used up" + (f"; best {best['frames']} frames, chapter timer {best['chapter_time']} s" if best else ""))


if __name__ == "__main__":
    main()
