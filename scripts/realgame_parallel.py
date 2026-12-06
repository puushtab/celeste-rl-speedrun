"""Cooperative parallel chapter search: N game instances work on the same room at the same time.

Same method as realgame_chapter.py (Go-Explore per room from an exact entry savestate, input
polishing, chaining room after room, replay of the full run from a fresh load), with N instances:

* every instance searches the SAME room from the SAME entry state with its own random seed;
* a faster exit found by one instance is sent to all the others, which replay it (a free
  cross-instance determinism check) and continue from it, so polishing tries N mutations of the
  current best in the time one instance tries one;
* a room is left when no instance has improved it for a while, not after a fixed time;
* all instances then play the best route into the next room and take the entry savestate there.
  Their states must be identical; an instance that disagrees sits out until the next pass.

Two additions to the single-instance search, both in the room search:
* splice: when exploration reaches a cell of the best route in fewer frames than the best route
  does, the rest of the best route is appended and tried;
* polishing can also split a segment and change a few frames in its middle, and move a frame
  between neighbours in both directions.

Keeping the chain (--lookahead, default 2 rooms): a faster exit usually leaves the room in a slightly
different state, the polished inputs of the next room then fail, and re-searching it costs more than
was gained. So every exit that could matter is also tried against the inputs the next rooms already
have; the room keeps both its fastest exit and its fastest exit after which those inputs still
work, and the chapter continues from the second one unless the first is faster by more than
--break_gain frames. A pass then keeps what it gains room by room instead of losing it further on.

Combining searches (--share): a pass starts from the best run of all the searches, and in every room
it also tries the routes that the other searches' best runs (and its own) have for that room when
they are faster. One that exits from this entry state is taken like any other exit, so gains found
by different searches in different rooms add up instead of only the best run surviving.

    python scripts/realgame_parallel.py --ports 32290,32291,32292,32293 --out runs/coop --hours 10 \
        --seed_from report/realgame/results/chapter1_best.json

Output, as in realgame_chapter.py: log.txt, pass<N>/rooms/*.json, pass<N>/run.json, best.json, best.tas.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from multiprocessing.connection import wait as mp_wait

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realgame_chapter as rc  # noqa: E402
from celeste_rl.realgame.bridge import Bridge, BridgeError, action_to_mask  # noqa: E402
from celeste_rl.realgame.export_tas import build as build_tas  # noqa: E402

CH1_ROUTE = "1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end"
BITS = [1, 2, 4, 8, 16, 32, 64]


def mutate(rng, segs, pick=None):
    """One to three random edits of an input list [[mask, frames], ...].
    `pick(n)` chooses the segment to edit (default: any)."""
    segs = [list(s) for s in segs]
    for _ in range(1 + int(rng.random() < 0.3) + int(rng.random() < 0.1)):
        i = pick(len(segs)) if pick else int(rng.integers(len(segs)))
        op = int(rng.integers(9))
        if op == 0 and len(segs) > 1:
            del segs[i]
        elif op == 1:
            segs[i][1] = max(1, segs[i][1] - int(rng.integers(1, 4)))
        elif op == 2:
            segs[i][1] += int(rng.integers(1, 3))
        elif op == 3:
            segs[i][0] = action_to_mask(int(rng.integers(72)))
        elif op == 4:
            segs[i][0] ^= int(rng.choice(BITS))
        elif op in (5, 6):   # move one frame between neighbours, either way
            j = min(i + 1, len(segs) - 1)
            if j != i:
                a, b = (i, j) if op == 5 else (j, i)
                if segs[a][1] > 1:
                    segs[a][1] -= 1
                    segs[b][1] += 1
        elif op == 7:        # change 1 to 4 frames in the middle of a segment
            m, n = segs[i]
            if n >= 2:
                d = int(min(n - 1, rng.integers(1, 5)))
                c = int(rng.integers(0, n - d + 1))
                m2 = m ^ int(rng.choice(BITS)) if rng.random() < 0.7 else action_to_mask(int(rng.integers(72)))
                segs[i:i + 1] = [x for x in ([m, c], [m2, d], [m, n - c - d]) if x[1] > 0]
        else:                # swap two neighbours
            j = min(i + 1, len(segs) - 1)
            segs[i], segs[j] = segs[j], segs[i]
    return segs


def sig(s):
    p = s.get("player") or {}
    return (s.get("room"), p.get("x"), p.get("y"), p.get("vx"), p.get("vy"), p.get("dashes"), p.get("stamina"))


def room_outcome(s, room, tname):
    """Same as RoomSearch.outcome, for a room given by name: None while it is being played."""
    if tname is None and (s.get("completed") or (s.get("cutscene") and s.get("room") == room)):
        return "ok"
    if s.get("room") != room:
        return "ok" if tname and s.get("room") == tname else "room:" + str(s.get("room"))
    if s.get("died") or "player" not in s:
        return "died"
    return None


def enter(b, final, slot):
    """Right after a room exit: wait for control in the next room and take a savestate there.
    Returns (idle frames, state), or (None, reason)."""
    idle, s = rc.settle(b, final)
    for _ in range(30):
        try:
            b.save_state(slot)
            return idle, s
        except BridgeError:
            s = b.step(0, 1)
            idle += 1
    return None, "no savestate could be taken"


class CoopSearch(rc.RoomSearch):
    def __init__(self, b, slot, room, target, final, rng, p_polish, nxt=()):
        self.nxt = list(nxt)        # (room, target name, inputs, frames) of the next rooms' known routes
        self.safe = None            # fastest exit after which those inputs still work
        self.safe_new = False
        self.tests = self.safe_gains = 0
        super().__init__(b, slot, room, target, final, rng)
        self.p_polish = p_polish
        self.improved = False       # the best got strictly faster through this instance's own work
        self.path = {}              # cell -> (segments played, frames) along a best route
        self.path_of = None         # frames of the route `path` was built from
        self.path_segs = []         # that route
        self.splices = self.splice_ok = 0
        self.rep = None             # a seed route that no longer exits, being repaired
        self.walk_dist = np.inf     # closest the last walk came to the exit
        self.repairs = 0

    def chain_ok(self):
        """Right after an exit of this room: do the next rooms' inputs still work from here?
        Plays them exactly as the chapter would (wait for control, savestate, inputs)."""
        b = self.b
        for room, tname, segs, frames in self.nxt:
            idle, s = enter(b, self.final, "t")
            if idle is None or s.get("room") != room:
                return False
            f, o = 0, None
            for m, n in segs:
                s = b.step(m, n)
                f += n
                o = room_outcome(s, room, tname)
                if o:
                    break
            if o != "ok" or f != frames:
                return False
        return True

    def exited(self, segs, frames):
        """A route has just left the room and the game is still in that state. Keeps it if it is
        the fastest, and (after trying the next rooms' inputs) if it is the fastest that keeps them
        working. Returns True if it is a new fastest route."""
        if self.nxt and (self.safe is None or frames < self.safe["frames"]):
            self.tests += 1
            if self.chain_ok():
                if self.safe is not None:
                    self.safe_gains += 1
                self.safe = dict(frames=frames, segs=[list(x) for x in segs])
                self.safe_new = True
        if self.best is None or frames < self.best["frames"]:
            self.best = dict(frames=frames, segs=[list(x) for x in segs])
            return True
        return False

    def walk(self, segs, record_path=False):
        """Replay from the entry state, archiving every state on the way.
        Returns (outcome, frames, segments used)."""
        self.b.load_state(self.slot)
        frames, done, path = 0, [], {}
        self.walk_dist = np.inf
        for m, n in segs:
            s = self.b.step(m, n)
            frames += n
            done.append([m, n])
            o = self.outcome(s)
            if o:
                if record_path and o == "ok":
                    self.path, self.path_of, self.path_segs = path, frames, done
                return o, frames, done
            k = self.key(s)
            path.setdefault(k, (len(done), frames))
            p = s["player"]
            d = self.rmap.distance(p["x"], p["y"])
            self.walk_dist = min(self.walk_dist, d)
            old = self.archive.get(k)
            if old is None or frames < old["frames"]:
                self.archive[k] = dict(frames=frames, segs=[list(x) for x in done], dist=d,
                                       visits=0 if old is None else old["visits"])
        return None, frames, done

    def seed(self, segs):
        o, frames, done = self.walk(segs, record_path=True)
        if o == "ok":
            self.exited(done, frames)
        else:
            self.rep = dict(segs=[list(x) for x in segs], score=self.walk_dist, at=len(done))
        return o

    def repair(self):
        """The seed route fails from this entry state (the room before changed). Hill-climb on it:
        edit it near the point of failure or right at the entry, keep edits that get at least as
        close to the exit, until one exits."""
        r, rng = self.rep, self.rng
        self.repairs += 1

        def pick(n):
            if rng.random() < 0.35:
                return int(min(n - 1, rng.integers(0, 3)))
            return int(np.clip(r["at"] - int(rng.geometric(0.35)), 0, n - 1))

        cand = mutate(rng, r["segs"], pick)
        o, frames, done = self.walk(cand, record_path=True)
        if o == "ok":
            if self.exited(done, frames):
                self.improved = True
            self.rep = None
        elif self.walk_dist <= r["score"]:
            if o is None:      # still alive when the inputs ran out: hold the last buttons a bit longer
                cand = cand + [[cand[-1][0], 4]]
            self.rep = dict(segs=cand, score=self.walk_dist, at=len(done))

    def try_route(self, segs):
        """A route another saved run has for this room: keep it if it exits from this entry state."""
        o, f, done = self.walk(segs)
        if o == "ok":
            self.exited(done, f)
            self.rep = None

    def adopt(self, frames, segs):
        """A faster exit found by another instance: check it here, then continue from it."""
        if self.best is not None and frames >= self.best["frames"]:
            return None
        o, f, done = self.walk(segs, record_path=True)
        if o == "ok" and f == frames:
            self.best = dict(frames=f, segs=done)
            self.rep = None
            return None
        return f"{o} after {f} frames here, ok after {frames} where it was found"

    def adopt_safe(self, frames, segs):
        """A faster exit that keeps the next rooms' inputs working, found by another instance."""
        if self.safe is not None and frames >= self.safe["frames"]:
            return None
        o, f, done = self.walk(segs)
        if o != "ok" or f != frames:
            return f"{o} after {f} frames here, ok after {frames} where it was found"
        if not self.chain_ok():
            return "the next rooms' inputs work after it where it was found, not here"
        self.safe = dict(frames=f, segs=done)
        if self.best is None or f < self.best["frames"]:
            self.best = dict(frames=f, segs=done)
            self.rep = None
        return None

    def polish(self):
        base = self.best
        if self.safe is not None and self.safe["frames"] > self.best["frames"] and self.rng.random() < 0.6:
            base = self.safe            # work on the route that keeps the next rooms' inputs
        segs = mutate(self.rng, base["segs"])
        o, frames, s = self.play(segs)
        if o != "ok":
            return
        used, out = 0, []
        for m, n in segs:
            out.append([m, n])
            used += n
            if used >= frames:
                break
        was = self.best["frames"]
        if self.exited(out, frames):
            self.polish_ok += 1
            self.improved = True
        elif frames == was and base is self.best:
            self.best = dict(frames=frames, segs=out)       # an equal-time variant to mutate from

    def explore(self, n_explore):
        rng, b = self.rng, self.b
        if self.best is not None and (self.path_of is None or self.best["frames"] < self.path_of):
            self.walk(self.best["segs"], record_path=True)     # refresh the cells of the best route
        cells = list(self.archive.values())
        w = np.array([1.0 / np.sqrt(c["visits"] + 1) / (1.0 + c["dist"] / 24.0) ** 2 for c in cells])
        c = cells[rng.choice(len(cells), p=w / w.sum())]
        c["visits"] += 1
        o, frames, s = self.play(c["segs"])
        if o:
            return
        segs, prev, splice = [list(x) for x in c["segs"]], None, None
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
                    if self.exited(segs, frames):
                        self.improved = True
                break
            if self.best is not None and frames >= self.best["frames"]:
                break
            k = self.key(s)
            old = self.archive.get(k)
            if old is None or frames < old["frames"]:
                p = s["player"]
                self.archive[k] = dict(frames=frames, segs=[list(x) for x in segs], dist=self.rmap.distance(p["x"], p["y"]),
                                       visits=0 if old is None else old["visits"])
            on_path = self.path.get(k) if self.best is not None else None
            if on_path and on_path[1] - frames >= 2 and (splice is None or on_path[1] - frames > splice[0]):
                splice = (on_path[1] - frames, [list(x) for x in segs], on_path[0])
        if splice is not None and self.best is not None and self.path_of is not None:
            # this cell of the best route was reached sooner: try the rest of the best route from it
            self.splices += 1
            cand = splice[1] + [list(x) for x in self.path_segs[splice[2]:]]
            o, f, done = self.walk(cand)
            if o == "ok" and self.exited(done, f):
                self.splice_ok += 1
                self.improved = True


def worker(idx, port, conn, a):
    """One process per game instance. Commands come from the coordinator through `conn`."""
    rc.log = lambda msg: None
    try:
        b = Bridge(port=port, timeout=180)
        b.set_draw_every(0)
        b.set_paced(False)
        by, rs = None, None
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "quit":
                break
            if cmd == "begin":            # fresh chapter load and the entry savestate of the first room
                s = b.reset(a.area, a.start, full=True)
                if by is None:
                    by = {r["name"]: r for r in b.rooms()}
                b.save_state("r0")
                conn.send(("entered", idx, 0, sig(s)))
            elif cmd == "room":
                _, k, room, tname, seed_segs, seed, p_polish, n_explore, nxt, others = msg
                rng = np.random.default_rng(seed)
                rs = CoopSearch(b, f"r{k}", room, by[tname] if tname else None, a.final, rng, p_polish, nxt)
                if seed_segs:
                    rs.seed(seed_segs)
                info = dict(seed_ok=rs.best is not None, seed_safe=rs.safe is not None,
                            seed_frames=rs.best["frames"] if rs.best else None)
                for segs in others:        # faster routes for this room in other saved runs
                    rs.try_route(segs)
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
                                             outcomes=rs.outcomes)))
            elif cmd == "advance":        # play the best route into the next room, savestate there
                _, k, segs = msg
                o, frames, s = rs.play(segs)
                if o != "ok":
                    conn.send(("entered", idx, None, f"the best route gives '{o}' on this instance"))
                    continue
                idle, s = enter(b, a.final, f"r{k + 1}")
                if idle is None:
                    conn.send(("entered", idx, None, s))
                    continue
                conn.send(("entered", idx, idle, sig(s)))
            elif cmd == "verify":         # the whole run from a fresh chapter load, no savestates
                s = b.reset(a.area, a.start, full=True)
                for m, n in msg[1]:
                    s = b.step(m, n)
                done = bool(s.get("completed") or (s.get("cutscene") and s.get("room") == a.final))
                conn.send(("verified", idx, done, s.get("time"), s.get("deaths"), s.get("room")))
    except Exception as e:   # the coordinator carries on without this instance
        try:
            conn.send(("dead", idx, repr(e)))
        except Exception:
            pass


class Pool:
    def __init__(self, ports, a):
        ctx = mp.get_context("fork")
        self.conns, self.procs, self.ports = {}, {}, {}
        for i, port in enumerate(ports):
            pc, cc = ctx.Pipe()
            pr = ctx.Process(target=worker, args=(i, port, cc, a), daemon=True)
            pr.start()
            cc.close()
            self.conns[i], self.procs[i], self.ports[i] = pc, pr, port

    def alive(self):
        return set(self.conns)

    def drop(self, i, why):
        if i in self.conns:
            rc.log(f"    instance {i} (port {self.ports[i]}) is out: {why}")
            try:
                self.conns[i].close()
            except Exception:
                pass
            del self.conns[i]

    def send(self, ids, msg):
        for i in list(ids):
            if i in self.conns:
                try:
                    self.conns[i].send(msg)
                except Exception as e:
                    self.drop(i, f"send failed ({e!r})")

    def recv(self, timeout):
        """Messages that arrived within `timeout` seconds (possibly none)."""
        out = []
        if not self.conns:
            time.sleep(timeout)
            return out
        back = {c: i for i, c in self.conns.items()}
        for c in mp_wait(list(back), timeout):
            i = back[c]
            try:
                while i in self.conns and c.poll():
                    m = c.recv()
                    if m[0] == "dead":
                        self.drop(i, m[2])
                    else:
                        out.append(m)
            except (EOFError, OSError):
                self.drop(i, "process ended")
        return out

    def gather(self, kind, ids, timeout, other=None):
        """One `kind` message from each of `ids` (those still alive). Other messages go to `other`."""
        got, t_end = {}, time.time() + timeout
        while (set(ids) & self.alive()) - set(got) and time.time() < t_end:
            for m in self.recv(1.0):
                if m[0] == kind:
                    got[m[1]] = m
                elif other is not None:
                    other(m)
        for i in (set(ids) & self.alive()) - set(got):
            self.drop(i, f"no '{kind}' answer in {timeout} s")
        return got


def search_room(pool, active, a, k, room, tname, seed_segs, nxt, others, seed, budget, t_hard):
    """All active instances search room k. Returns (best, safe, stats): the fastest exit and the
    fastest exit that keeps the inputs of the next rooms (`nxt`) working, each (frames, segs) or None."""
    polish_mix = [0.4, 0.6, 0.8]
    for i in sorted(active):
        pool.send([i], ("room", k, room, tname, seed_segs, seed + 7919 * i, polish_mix[i % 3], a.explore, nxt, others))
    best, safe = [None], [None]
    stat = dict(improvements=0, safe_improvements=0, mismatches=0, last=time.time(), first=None)
    t0 = time.time()

    def offer_safe(frames, segs, who, tell):
        if safe[0] is None or frames < safe[0][0]:
            safe[0] = (frames, segs)
            if tell:
                stat["last"] = time.time()
                stat["safe_improvements"] += 1
                pool.send(active - {who}, ("safe", frames, segs))

    def offer(frames, segs, who, tell):
        if best[0] is None or frames < best[0][0]:
            if best[0] is None:
                stat["first"] = time.time() - t0
            best[0] = (frames, segs)
            stat["last"] = time.time()
            if tell:
                stat["improvements"] += 1
                pool.send(active - {who}, ("best", frames, segs))
            return True
        return False

    def handle(m):
        if m[0] == "best":
            offer(m[2], m[3], m[1], True)
        elif m[0] == "safe":
            offer_safe(m[2], m[3], m[1], True)
        elif m[0] == "mismatch":
            stat["mismatches"] += 1
            if stat["mismatches"] <= 3:
                rc.log(f"    instance {m[1]} does not reproduce a shared route: {m[2]}")

    ready = pool.gather("ready", active, 600, handle)
    seeded = [m for m in ready.values() if m[2] is not None]
    for m in seeded:
        offer(m[2], m[3], m[1], False)
    for m in ready.values():
        if m[4] is not None:
            offer_safe(m[4], m[5], m[1], False)
    stat["combined"] = None
    if seed_segs:
        works = [m for m in ready.values() if m[6]["seed_ok"]]
        if works:
            chain = ""
            if nxt:
                n_safe = sum(m[6]["seed_safe"] for m in ready.values())
                chain = (f"; the next {len(nxt)} rooms' inputs work after it" if n_safe == len(ready) else
                         f"; the next rooms' inputs FAIL after it: looking for an exit that keeps them" if n_safe == 0 else
                         f"; next rooms' inputs work after it on {n_safe} of {len(ready)} instances only")
            seed_frames = works[0][6]["seed_frames"]
            rc.log(f"    previous best still works here: {seed_frames} frames ({len(works)} of {len(ready)} instances agree){chain}")
        else:
            seed_frames = None
            rc.log("    previous best does not work from this entry state: repairing it and exploring from its last good point")
        if others and best[0] is not None and (seed_frames is None or best[0][0] < seed_frames):
            keeps = safe[0] is not None and safe[0][0] == best[0][0]
            stat["combined"] = best[0][0]
            rc.log(f"    a route from another saved run works here too: {best[0][0]} frames"
                   + ("" if not nxt else ", and the next rooms' inputs work after it" if keeps else
                      f", but the next rooms' inputs fail after it (fastest exit that keeps them: {safe[0][0] if safe[0] else None})"))
        if best[0] is not None:
            behind = {i for i, m in ready.items() if m[2] is None or m[2] > best[0][0]}
            pool.send(behind, ("best", best[0][0], best[0][1]))
    stat["last"] = t0 = time.time()
    if best[0] is not None:
        stat["first"] = 0.0
    last_log = time.time()
    while True:
        for m in pool.recv(1.0):
            handle(m)
        now = time.time()
        if not (active & pool.alive()):
            break
        if best[0] is None:
            if now - t0 > a.max_noclear:
                break
        else:
            since = now - t0 - stat["first"]
            if since >= budget["max"] or (since >= budget["min"] and now - stat["last"] >= budget["patience"]):
                break
        if now > t_hard:
            break
        if now - last_log > 30:
            last_log = now
            rc.log(f"    ... {now - t0:4.0f} s, best {best[0][0] if best[0] else None}"
                   + (f" (keeping the next rooms: {safe[0][0] if safe[0] else None})" if nxt else "")
                   + f", {stat['improvements']} shared improvements, {now - stat['last']:.0f} s since the last one")
    seconds = time.time() - t0
    pool.send(active, ("stop",))
    done = pool.gather("done", active, 180, handle)
    keys = ("iterations", "clears", "polish_gains", "splices", "splice_gains", "repairs", "tests", "safe_gains")
    tot = {key: 0 for key in keys}
    outcomes = Counter()
    for m in done.values():
        for key in keys:
            tot[key] += m[2][key]
        outcomes.update(m[2]["outcomes"])
    stats = dict(room=room, target=tname, seconds=round(seconds, 1), first_clear_s=stat["first"], instances=len(done),
                 improvements=stat["improvements"], safe_improvements=stat["safe_improvements"], combined=stat["combined"],
                 mismatches=stat["mismatches"], outcomes=dict(outcomes),
                 cells=max([m[2]["cells"] for m in done.values()] or [0]), **tot)
    return best[0], safe[0], stats


def chapter_pass(pool, a, route_names, out_dir, seed_run, seed, budget, t_hard, others=None):
    os.makedirs(os.path.join(out_dir, "rooms"), exist_ok=True)
    active = pool.alive()
    pool.send(active, ("begin",))
    got = pool.gather("entered", active, 300)
    active = agree(pool, got, "after the chapter load")
    route = []
    for k, room in enumerate(route_names):
        if not active:
            rc.log("  no instance left in this pass")
            return None
        tname = route_names[k + 1] if k + 1 < len(route_names) else None
        seed_segs = None
        if seed_run and k < len(seed_run["rooms"]) and seed_run["rooms"][k]["room"] == room:
            seed_segs = seed_run["rooms"][k]["segs"]
        rc.log(f"  room {k + 1} '{room}' -> {tname or 'chapter end'}  ({len(active)} instances)")
        b = dict(budget)
        if time.time() > t_hard:       # out of time: keep what works, do not search
            b = dict(min=0, patience=0, max=0)
        nxt = []                         # the routes the next rooms already have, to keep them working
        for j in range(k + 1, min(k + 1 + a.lookahead, len(route_names))):
            if not (seed_run and j < len(seed_run["rooms"]) and seed_run["rooms"][j]["room"] == route_names[j]):
                break
            nxt.append((route_names[j], route_names[j + 1] if j + 1 < len(route_names) else None,
                        seed_run["rooms"][j]["segs"], seed_run["rooms"][j]["frames"]))
        fastest, safe, stats = search_room(pool, active, a, k, room, tname, seed_segs, nxt, (others or {}).get(k, []),
                                           seed + 100003 * k, b, t_hard + 600)
        active &= pool.alive()
        best, note = fastest, ""
        if fastest and nxt:
            if safe and safe[0] - fastest[0] <= a.break_gain:
                best = safe
                if safe[0] > fastest[0]:
                    note = f"; kept this one, after which the next rooms' inputs still work (fastest exit found: {fastest[0]} frames)"
            elif safe:
                note = f"; taken although it breaks the next rooms' inputs ({safe[0] - fastest[0]} frames faster than the exit that keeps them)"
            else:
                note = "; no exit found that keeps the next rooms' inputs working"
        stats["fastest"] = fastest[0] if fastest else None
        stats["safe"] = safe[0] if safe else None
        stats["best"] = dict(frames=best[0], segs=best[1]) if best else None
        json.dump(stats, open(os.path.join(out_dir, "rooms", f"{k:02d}_{room}_to_{(tname or 'chapter_end')}.json"), "w"))
        if best is None:
            rc.log(f"    no way found to {tname or 'the chapter end'} in {stats['seconds']:.0f} s: pass abandoned")
            return None
        rc.log(f"    best: {best[0]} frames ({best[0] / 60:.2f} s), {stats['iterations']} iterations by {stats['instances']} "
               f"instances, {stats['seconds']:.0f} s of search, {stats['improvements']} shared improvements "
               f"({stats['polish_gains']} polish, {stats['splice_gains']} splice gains)"
               + (f", {stats['mismatches']} MISMATCHES" if stats["mismatches"] else "") + note)
        entry = dict(room=room, target=tname, frames=best[0], segs=best[1], idle=0)
        route.append(entry)
        if tname is None:
            break
        pool.send(active, ("advance", k, best[1]))
        got = pool.gather("entered", active, 300)
        active = agree(pool, got, f"entering '{tname}'")
        if not active:
            rc.log("  no instance could enter the next room")
            return None
        entry["idle"] = next(m[2] for i, m in got.items() if i in active)
        rc.dump_run(a, route, os.path.join(out_dir, "partial.json"))
    return rc.dump_run(a, route, os.path.join(out_dir, "run.json"))


def agree(pool, got, where):
    """Instances whose state is the most common one; the others sit out for the rest of the pass."""
    ok = {i: m for i, m in got.items() if m[2] is not None}
    for i, m in got.items():
        if m[2] is None:
            rc.log(f"    instance {i} sits out {where}: {m[3]}")
    if not ok:
        return set()
    common, n = Counter((m[2], m[3]) for m in ok.values()).most_common(1)[0]
    out = {i for i, m in ok.items() if (m[2], m[3]) == common}
    if len(out) < len(ok):
        rc.log(f"    {len(ok) - len(out)} of {len(ok)} instances are in a different state {where} and sit out this pass: "
               f"{sorted(set(ok) - out)}")
    return out


def best_elsewhere(a, route_names):
    """The fastest verified run saved by another search under --share, as (run, path), or None."""
    found = None
    if a.share:
        for path in glob.glob(os.path.join(a.share, "*", "best.json")):
            if os.path.abspath(os.path.dirname(path)) == os.path.abspath(a.out):
                continue
            try:
                run = json.load(open(path))
            except (OSError, ValueError):
                continue        # being written
            if run.get("verified") and [r["room"] for r in run["rooms"]] == route_names:
                if found is None or run["frames"] < found[0]["frames"]:
                    found = (run, path)
    return found


def other_routes(a, route_names, start):
    """Per room index, the routes that other saved runs (this search's best and the best runs of the
    other searches under --share) have for that room, when faster than the starting run's: at most 4."""
    paths = set(glob.glob(os.path.join(a.share, "*", "best.json"))) if a.share else set()
    paths.add(os.path.join(a.out, "best.json"))
    found = {}
    for path in sorted(paths):
        try:
            run = json.load(open(path))
        except (OSError, ValueError):
            continue
        if not run.get("verified") or [r["room"] for r in run["rooms"]] != route_names:
            continue
        for k, r in enumerate(run["rooms"]):
            if start and k < len(start["rooms"]) and r["frames"] < start["rooms"][k]["frames"]:
                if all(r["segs"] != segs for _, segs in found.get(k, [])):
                    found.setdefault(k, []).append((r["frames"], r["segs"]))
    return {k: [segs for _, segs in sorted(v, key=lambda x: x[0])[:4]] for k, v in found.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", required=True, help="comma-separated bridge ports, one per game instance")
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--route", default=CH1_ROUTE, help="comma-separated room names to follow")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--explore", type=int, default=25)
    ap.add_argument("--max_noclear", type=float, default=900, help="seconds to look for a first exit before giving up")
    ap.add_argument("--min_time", type=float, default=30, help="least search time per room, in seconds, in the first pass")
    ap.add_argument("--patience", type=float, default=30, help="leave a room after this long without improvement (first pass)")
    ap.add_argument("--max_time", type=float, default=240, help="most search time per room after the first exit (first pass)")
    ap.add_argument("--max_scale", type=float, default=4.0,
                    help="the per-room times grow by half their first-pass value at every pass, up to this many times")
    ap.add_argument("--first_scale", type=float, default=1.0,
                    help="scale of the per-room times in the first pass of this start (to restart a search at the depth it had reached)")
    ap.add_argument("--lookahead", type=int, default=2,
                    help="prefer exits after which the known inputs of this many next rooms still work (0 = off)")
    ap.add_argument("--break_gain", type=int, default=24,
                    help="take the fastest exit over the one that keeps the next rooms' inputs only if it is this many frames faster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_from", default=None, help="run.json or best.json whose per-room inputs seed the search")
    ap.add_argument("--share", default=None, help="folder whose */best.json (other searches of the same job) may seed a pass")
    ap.add_argument("--out", default="realgame/runs/coop")
    a = ap.parse_args()
    route_names = a.route.split(",")
    a.start, a.final = route_names[0], route_names[-1]
    os.makedirs(a.out, exist_ok=True)
    rc.LOG = open(os.path.join(a.out, "log.txt"), "a")
    t_end = time.time() + a.hours * 3600

    ports = [int(p) for p in a.ports.split(",")]
    pool = Pool(ports, a)
    rc.log(f"cooperative search on {len(ports)} instances (ports {ports[0]}..{ports[-1]}), route of {len(route_names)} rooms")

    best_path = os.path.join(a.out, "best.json")
    best = json.load(open(best_path)) if os.path.exists(best_path) else None
    seed_run = best or (json.load(open(a.seed_from)) if a.seed_from else None)
    if seed_run:
        rc.log(f"starting from a run of {seed_run['frames']} frames" + ("" if best else f" ({a.seed_from})"))
    p = 1
    while os.path.exists(os.path.join(a.out, f"pass{p}")):
        p += 1
    first = p
    while time.time() < t_end and pool.alive():
        scale = min(a.max_scale, a.first_scale + 0.5 * (p - first))
        budget = dict(min=a.min_time * scale, patience=a.patience * scale, max=a.max_time * scale)
        rc.log(f"=== pass {p} (seed {a.seed + p}, per room: at least {budget['min']:.0f} s, stop after "
               f"{budget['patience']:.0f} s without improvement, at most {budget['max']:.0f} s) ===")
        start = best or seed_run
        other = best_elsewhere(a, route_names)
        if other and (start is None or other[0]["frames"] < start["frames"]):
            start = other[0]
            rc.log(f"  starting this pass from {other[1]} ({start['frames']} frames)")
        others = other_routes(a, route_names, start)
        if others:
            rc.log(f"  routes of other saved runs to try: {sum(len(v) for v in others.values())} in rooms "
                   + ", ".join(route_names[k] for k in sorted(others)))
        run = chapter_pass(pool, a, route_names, os.path.join(a.out, f"pass{p}"), start,
                           (a.seed + p) * 1000003, budget, t_end, others)
        p += 1
        if run is None:
            continue
        checkers = sorted(pool.alive())[:2]
        pool.send(checkers, ("verify", run["segments"]))
        got = pool.gather("verified", checkers, 600)
        ok = bool(got) and all(m[2] for m in got.values())
        igt, deaths, room = next(((m[3], m[4], m[5]) for m in got.values()), (None, None, None))
        run.update(verified=ok, chapter_time=igt, deaths=deaths)
        json.dump(run, open(os.path.join(a.out, f"pass{p - 1}", "run.json"), "w"))
        rc.log(f"pass {p - 1}: {run['frames']} frames, replay from a fresh load on {len(got)} instances: "
               f"{'chapter completed' if ok else 'FAILED in room ' + str(room)}, chapter timer {igt} s, deaths {deaths}")
        if ok and (best is None or run["frames"] < best["frames"]):
            best = run
            json.dump(best, open(best_path + ".tmp", "w"))
            os.replace(best_path + ".tmp", best_path)
            open(os.path.join(a.out, "best.tas"), "w").write("\n".join(build_tas(best)) + "\n")
            rc.log(f"NEW BEST: {best['frames']} frames, chapter timer {igt} s -> best.json, best.tas")
    pool.send(pool.alive(), ("quit",))
    rc.log("time budget used up" + (f"; best {best['frames']} frames, chapter timer {best['chapter_time']} s" if best else ""))


if __name__ == "__main__":
    main()
