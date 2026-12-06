"""Checks of the entity-solid support (mod 0.2+) against the running game.

1. Map: for every room and every neighbouring room, the distance from the spawn to that exit
   with every solid as a wall (old) and with fake walls / breakable / moving solids passable (new).
2. Search: for the exits that only the new map connects to the spawn, a Go-Explore search to the
   first clear with each map, to see that the new distance leads through the blocks in practice.

    python scripts/realgame_test_solids.py --seconds 150
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realgame_chapter as rc  # noqa: E402
from celeste_rl.realgame.bridge import Bridge  # noqa: E402
from celeste_rl.realgame.gym_env import RoomMap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=150, help="search time per exit and per map")
    ap.add_argument("--pairs", default=None, help="room>target,room>target (default: every exit the update changes)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    b = Bridge(timeout=300)
    b.set_draw_every(0)
    b.set_paced(False)
    b.reset(a.area, None, full=True)
    rooms = b.rooms()
    by = {r["name"]: r for r in rooms}
    pairs = []
    for r in rooms:
        s = b.reset(a.area, r["name"], full=True)
        if s.get("room") != r["name"] or "player" not in s:
            continue
        p = s["player"]
        for t in rooms:
            if t["name"] == r["name"] or not rc.touching(r, t):
                continue
            new, old = RoomMap(b, [t], set()), RoomMap(b, [t], set(), passable=False)
            cx, cy = new.cell(p["x"], p["y"])
            c_new, c_old = bool(np.isfinite(new.dist[cy, cx])), bool(np.isfinite(old.dist[cy, cx]))
            if c_new != c_old or (c_new and new.dist[cy, cx] != old.dist[cy, cx]):
                print(f"map  {r['name']:4s} -> {t['name']:4s}  old: {'%.0f px' % old.dist[cy, cx] if c_old else 'not connected'}"
                      f"   new: {'%.0f px' % new.dist[cy, cx] if c_new else 'not connected'}   {new.summary()}", flush=True)
                if c_new and not c_old:
                    pairs.append((r["name"], t["name"]))
    if a.pairs:
        pairs = [tuple(x.split(">")) for x in a.pairs.split(",")]
    for room, tname in pairs:
        for passable in (True, False):
            b.reset(a.area, room, full=True)
            b.save_state("t")
            rs = rc.RoomSearch(b, "t", room, by[tname], None, np.random.default_rng(a.seed), passable=passable)
            label = "new map" if passable else "old map"
            if not np.isfinite(rs.rmap.dist).any():
                print(f"search {room} -> {tname} [{label}]: no opening seen on that side, the search would skip it", flush=True)
                continue
            res = rs.run(a.seconds, 0, 0, 25)
            states = sorted({k[3] for k in rs.archive})
            print(f"search {room} -> {tname} [{label}]: "
                  + (f"cleared in {res['best']['frames']} frames after {res['first_clear_s']} s" if res["best"]
                     else f"not cleared in {a.seconds:.0f} s (closest {min(c['dist'] for c in rs.archive.values()):.0f} px)")
                  + f", {res['iterations']} iterations, {res['cells']} cells, block counts seen {states}, ends {res['outcomes']}",
                  flush=True)
    b.set_draw_every(1)
    b.close()


if __name__ == "__main__":
    main()
