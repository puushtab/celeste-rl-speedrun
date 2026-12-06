"""Find a run that clears one room of the real game, by a small Go-Explore without savestates.

The game is deterministic from a room reset, so a "state" is stored as the input sequence that
reaches it and restored by replaying that sequence (about 2,500 frames per second).

    python scripts/realgame_search.py --room 1 --seconds 300 --out runs/realgame_search_room1
"""
import argparse
import json
import os
import time

import numpy as np

from celeste_rl.realgame.bridge import Bridge, action_to_mask
from celeste_rl.realgame.gym_env import RoomMap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="1")
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--explore", type=int, default=25, help="random segments per iteration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/realgame_search")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    b = Bridge()
    b.set_draw_every(0)
    b.set_paced(False)
    s = b.reset(a.area, a.room, full=True)
    room = s["room"]
    rmap = RoomMap(b, b.rooms(), exclude=set())

    def key(s):
        p = s["player"]
        return (int(p["x"]) // 8, int(p["y"]) // 8, int(p["dashes"] > 0))

    # cell -> dict(frames, segs, dist, visits)
    archive = {key(s): dict(frames=0, segs=[], dist=rmap.distance(s["player"]["x"], s["player"]["y"]), visits=0)}
    best = None
    t0, it, last_print = time.time(), 0, 0.0
    while time.time() - t0 < a.seconds:
        it += 1
        cells = list(archive.values())
        w = np.array([1.0 / np.sqrt(c["visits"] + 1) / (1.0 + c["dist"] / 24.0) ** 2 for c in cells])
        c = cells[rng.choice(len(cells), p=w / w.sum())]
        c["visits"] += 1
        b.reset(a.area, room)
        for m, n in c["segs"]:
            s = b.step(m, n)
        segs, frames = list(c["segs"]), c["frames"]
        prev = None
        for _ in range(a.explore):
            if prev is not None and rng.random() < 0.5:
                m = prev                                   # keep the buttons a while longer
            else:
                m = action_to_mask(int(rng.integers(72)))
            n = int(rng.choice([2, 2, 4, 4, 6, 8, 12]))
            prev = m
            s = b.step(m, n)
            segs.append([m, n])
            frames += n
            if s.get("room") != room or s.get("completed"):
                if best is None or frames < best["frames"]:
                    best = dict(frames=frames, segs=list(segs))
                    json.dump(dict(area=a.area, room=room, frames=frames, segments=segs),
                              open(os.path.join(a.out, "best.json"), "w"))
                    print(f"[{time.time() - t0:5.0f} s] it {it}: cleared in {frames} frames "
                          f"({frames / 60:.2f} s)", flush=True)
                break
            if s.get("died") or "player" not in s:
                break
            if best is not None and frames >= best["frames"]:
                break
            k = key(s)
            old = archive.get(k)
            if old is None or frames < old["frames"]:
                archive[k] = dict(frames=frames, segs=list(segs), visits=0 if old is None else old["visits"],
                                  dist=rmap.distance(s["player"]["x"], s["player"]["y"]))
        if time.time() - last_print > 20:
            last_print = time.time()
            print(f"[{time.time() - t0:5.0f} s] it {it}: {len(archive)} cells, closest "
                  f"{min(c['dist'] for c in archive.values()):.0f} px, best "
                  f"{best['frames'] if best else None}", flush=True)
    b.close()
    print("best:", best["frames"] if best else None)


if __name__ == "__main__":
    main()
