"""Turn a CelesteTAS input file of a chapter into a run of this repo (the format of best.json).

    CELESTE_RL_PORT=32352 python scripts/realgame_import_tas.py --tas 1A.tas --out runs/tas_1A.json

The file is played through the bridge from a fresh chapter load, one frame at a time, and cut into
rooms where the game changes room, exactly as the searches store a run: per room the inputs up to
the frame that leaves it, then the frames without input until the player has control again.
The result is replayed from a fresh load as the searches do, and must complete the chapter.

Needs the bridge mod 0.3 or later: TAS files press a second jump key (K), a second dash key (C) and
the crouch dash keys (Z, V), which are the mask bits 128, 256, 512 and 1024.
A frame of a TAS file starts later than a frame of the bridge after its chapter load; --skip is the
number of leading frames of the file the load already covers (found by trying when not given).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realgame_chapter as rc  # noqa: E402
from celeste_rl.realgame.bridge import Bridge  # noqa: E402

KEYS = dict(L=1, R=2, U=4, D=8, J=16, X=32, G=64, K=128, C=256, Z=512, V=1024)
TICK = 0.017


def read_tas(path):
    """(masks per frame after the `console load` line, frames with a key the bridge does not have,
    the file's own ChapterTime line or None)."""
    frames, unknown, stated, started = [], [], None, False
    for line in open(path):
        s = line.strip()
        if s.lower().startswith("console load"):
            started = True
            continue
        if s.startswith("ChapterTime"):
            stated = s
            continue
        m = re.match(r"^(\d+)((?:,[A-Za-z]+)*)$", s)
        if not m or not started:
            continue
        mask = 0
        for key in m.group(2).split(",")[1:]:
            if key.upper() in KEYS:
                mask |= KEYS[key.upper()]
            else:
                unknown.append((len(frames), key))
        frames += [mask] * int(m.group(1))
    return frames, unknown, stated


def rle(masks):
    out = []
    for m in masks:
        if out and out[-1][0] == m:
            out[-1][1] += 1
        else:
            out.append([m, 1])
    return out


def cut(b, a, masks, route):
    """Play `masks` from a fresh chapter load and cut them into the rooms of `route`.
    Returns (rooms, None) or (None, why it failed)."""
    s = b.reset(a.area, route[0], full=True)
    rooms, t, k = [], 0, 0
    while k < len(route):
        room, tname = route[k], route[k + 1] if k + 1 < len(route) else None
        if s.get("room") != room:
            return None, f"in room '{s.get('room')}' where '{room}' was expected"
        t_in, mine, o = round(s["time"] / TICK), [], None
        while t < len(masks):
            s = b.step(masks[t], 1)
            mine.append(masks[t])
            t += 1
            if tname is None and (s.get("completed") or (s.get("cutscene") and s.get("room") == room)):
                o = "ok"
            elif s.get("room") != room:
                o = "ok" if s.get("room") == tname else "room:" + str(s.get("room"))
            elif s.get("died") or "player" not in s:
                o = "died"
            if o:
                break
        if o != "ok":
            return None, f"room '{room}': {o or 'the inputs ran out'} at frame {t}"
        entry = dict(room=room, target=tname, frames=round(s["time"] / TICK) - t_in, segs=rle(mine), idle=0)
        rooms.append(entry)
        if tname is None:
            break
        while True:      # the frames without control, as rc.settle counts them
            p = s.get("player") or {}
            if not s.get("transitioning") and p.get("in_control") and not s.get("died"):
                break
            if t >= len(masks):
                return None, f"the inputs ran out in the transition after '{room}'"
            if masks[t] != 0:
                return None, f"buttons are held at frame {t}, during the transition after '{room}' (not representable)"
            s = b.step(0, 1)
            t += 1
            entry["idle"] += 1
        k += 1
    return rooms, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--route", default="1,2,3,4,3b,5,6,6a,6b,6c,7,8,8b,9,9b,10a,11,12,12a,end")
    ap.add_argument("--skip", type=int, default=None, help="leading frames of the file covered by the chapter load")
    ap.add_argument("--source", default=None, help="where the file comes from, stored in the run")
    a = ap.parse_args()
    route = a.route.split(",")
    a.start, a.final = route[0], route[-1]
    masks, unknown, stated = read_tas(a.tas)
    print(f"{a.tas}: {len(masks)} frames after the load, stated {stated}")
    b = Bridge(timeout=180)
    hello = b.call("hello")
    print("bridge:", hello)
    if not hello.get("extra_keys_ok"):
        raise SystemExit("this game instance runs a bridge mod older than 0.3: no second jump or crouch dash key")
    b.set_draw_every(0)
    b.set_paced(False)
    rooms = None
    for skip in ([a.skip] if a.skip is not None else [88, 89, 87, 90, 86, 91, 85]):
        rooms, why = cut(b, a, masks[skip:], route)
        print(f"  skip {skip}: " + ("the chapter completes" if rooms else why))
        if rooms:
            break
    if not rooms:
        raise SystemExit("the file does not complete the chapter through the bridge")
    end = sum(sum(n for _, n in r["segs"]) + r["idle"] for r in rooms) + skip
    bad = [(t, k) for t, k in unknown if t < end]
    if bad:
        print(f"  WARNING: keys the bridge does not have, before the chapter ends: {bad[:10]}")
    run = rc.dump_run(a, rooms, a.out)
    done, igt, deaths, room = rc.verify(b, a, run)
    run.update(verified=bool(done), chapter_time=igt, deaths=deaths, unit="timer", skip=skip,
               source=a.source or os.path.basename(a.tas), stated=stated)
    json.dump(run, open(a.out, "w"))
    print(f"replay from a fresh load: {'chapter completed' if done else 'FAILED in room ' + str(room)}, "
          f"chapter timer {igt} s ({round(igt / TICK)} frames), deaths {deaths}, {run['frames']} frames played")
    print("rooms (timer frames):", " ".join(f"{r['room']}:{r['frames']}" for r in rooms),
          "| idle:", sorted(set(r["idle"] for r in rooms[:-1])))
    b.close()


if __name__ == "__main__":
    main()
