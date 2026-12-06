"""Search for the fastest run of a whole chapter of the real game, room after room.

For each room, a Go-Explore search starts from the exact state in which the best run so far
entered it (a Speedrun Tool savestate), looks for the quickest way into the next room, then
polishes that route by mutating its inputs.  The rooms' runs chain into one input file for the
chapter.  After the first full run, further passes redo the search with other seeds and more
time per room, and the best full run is kept.

    python scripts/realgame_chapter.py --area 1 --final end --hours 3 --out realgame/runs/chapter1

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
    ap.add_argument("--out", default="realgame/runs/chapter1")
    a = ap.parse_args()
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
        log(f"=== pass {p} (seed {a.seed + p}, {'fixed route' if fixed_route else 'finding the route'}) ===")
        run = chapter_pass(b, a, rng, rooms, gdist, fixed_route, os.path.join(a.out, f"pass{p}"), budget, best or seed)
        ok, igt, deaths, room = verify(b, a, run)
        run.update(verified=ok, chapter_time=igt, deaths=deaths)
        json.dump(run, open(os.path.join(a.out, f"pass{p}", "run.json"), "w"))
        log(f"pass {p}: {run['frames']} frames, replay from a fresh load: "
            f"{'chapter completed' if ok else 'FAILED in room ' + str(room)}, chapter timer {igt} s, deaths {deaths}")
        if ok and (best is None or run["frames"] < best["frames"]):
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
