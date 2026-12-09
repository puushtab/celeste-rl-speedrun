"""Export a real-game run (best.json from scripts/realgame_search.py) to a CelesteTAS file.

    python -m celeste_rl.realgame.export_tas --run runs/realgame_search_room1/best.json --out best_room1.tas

Unlike celeste_rl/tools/export_tas.py (simulator runs, original levels), these inputs were
found in the real game, so the file replays there. It starts with `console load`, waits for
the chapter's intro to hand over control, then plays the inputs.
"""
from __future__ import annotations

import argparse
import json

KEYS = [(1, "L"), (2, "R"), (4, "U"), (8, "D"), (16, "J"), (32, "X"), (64, "G"),
        (128, "K"), (256, "C"), (512, "Z"), (1024, "V")]      # second jump, second dash, crouch dash keys (bridge mod 0.3)
# frames after `console load <area>` during which the player has no control, per start room
INTRO_WAIT = {(1, "1"): 88}


def to_tas_lines(segments):
    merged = []
    for m, n in segments:
        if merged and merged[-1][0] == m:
            merged[-1][1] += n
        else:
            merged.append([m, n])
    lines = []
    for m, n in merged:
        keys = [k for bit, k in KEYS if m & bit]
        while n > 0:
            c = min(n, 9999)
            lines.append(f"{c:4d}" + ("," + ",".join(keys) if keys else ""))
            n -= c
    return lines


def build(run, wait=None, tail=60):
    area, room = run.get("area", 1), run["room"]
    if wait is None:
        wait = INTRO_WAIT.get((area, room))
        if wait is None:
            raise SystemExit(f"no known intro wait for area {area} room {room}; pass --wait")
    first = room == "1"
    out = [f"# Real-game run found by celeste-rl-speedrun: area {area}, room {room}, "
           f"{run['frames']} frames ({run['frames'] / 60:.2f} s) from control to the room exit.",
           "#Start",
           f"console load {area}" + ("" if first else f" {room}"),
           "   1",
           f"{wait - 1:4d}"]
    out += to_tas_lines(run["segments"])
    out.append(f"{tail:4d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=int, default=None, help="frames without control after the load")
    a = ap.parse_args()
    lines = build(json.load(open(a.run)), a.wait)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
