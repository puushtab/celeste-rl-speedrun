"""Per-room split times and movement statistics of a recorded run.

usage: python -m celeste_rl.tools.splits --run runs/x/best.json [--chapter chapter1]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..chapter import IGT_PER_FRAME, load_world
from ..sim import IF, ST_DASH, decode_action, make_cfg, reset_raw, step_raw, info_raw


def splits(world, actions, frameskip):
    s = reset_raw(1, 0)
    cfg = make_cfg(respawn_on_death=1)
    acts = np.repeat(np.asarray(actions, np.int32), frameskip)
    nr = world.n_rooms
    enter = [0] * nr
    out = []
    prev = info_raw(s)[0]
    dashes = jumps = 0
    maxspeed = 0.0
    hyper_like = 0
    prev_room = 0
    room_stats = dict(dashes=0, jumps=0, maxvx=0.0, fast=0)
    prevj = 0
    for a in acts:
        mx, my, j, d, g = decode_action(int(a))
        step_raw(s, np.array([a], np.int32), 1, cfg)
        inf = info_raw(s)[0]
        if int(inf[IF["state"]]) == ST_DASH and int(prev[IF["state"]]) != ST_DASH:
            room_stats["dashes"] += 1
        if j and not prevj:
            room_stats["jumps"] += 1
        prevj = j
        room_stats["maxvx"] = max(room_stats["maxvx"], abs(float(inf[IF["vx"]])))
        if abs(float(inf[IF["vx"]])) > 250:
            room_stats["fast"] += 1
        r = int(inf[IF["room"]])
        fl = int(inf[IF["flags"]])
        if r != prev_room or fl & 1:
            end = int(inf[IF["chapter_frames"]]) - (world.transition_frames if (r != prev_room) else 0)
            out.append(dict(room=prev_room, name=world.rooms[prev_room].name, start=enter[prev_room], end=end,
                            frames=end - enter[prev_room], **room_stats))
            if r != prev_room:
                enter[r] = int(inf[IF["chapter_frames"]])
            room_stats = dict(dashes=0, jumps=0, maxvx=0.0, fast=0)
            prev_room = r
        prev = inf
        if fl & 1:
            break
    total = int(info_raw(s)[0, IF["chapter_frames"]])
    return out, total, int(info_raw(s)[0, IF["deaths"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", default="chapter1")
    ap.add_argument("--run", required=True)
    ap.add_argument("--json_out", default="")
    a = ap.parse_args()
    w = load_world(a.chapter)
    d = json.load(open(a.run))
    rows, total, deaths = splits(w, d["actions"], d["frameskip"])
    for r in rows:
        print(f"{r['room'] + 1:2d} {r['name']:26s} {r['frames']:4d} f  {r['frames'] * IGT_PER_FRAME:6.3f}s  "
              f"dashes {r['dashes']}  jumps {r['jumps']}  max|vx| {r['maxvx']:.0f}")
    print(f"total {total} frames = {total * IGT_PER_FRAME:.3f}s IGT (incl. {w.transition_frames} f/transition), deaths {deaths}")
    if a.json_out:
        json.dump(dict(rows=rows, total=total, deaths=deaths), open(a.json_out, "w"))


if __name__ == "__main__":
    main()
