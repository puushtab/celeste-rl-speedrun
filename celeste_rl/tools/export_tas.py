"""Export a run (held-button action list) to a CelesteTAS-style input file.

Our action semantics already match the .tas convention: each frame lists the
buttons HELD; presses happen when the held set changes (so a re-press needs a
released frame in between, exactly as in our simulator).  Lines are
run-length encoded `<frames>,<keys>`.  Keys: L/R/U/D directions, J jump,
X dash, G grab.

NOTE: this is a format bridge only. The simulator's levels are original and its
physics are a re-implementation, so the file will not reproduce the run in the
commercial game; it shows how a sim-trained policy's output maps onto the tool
the community uses to replay inputs in the real game (see REPORT.md).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..sim import decode_action


def to_tas_lines(actions, frameskip=1):
    acts = np.repeat(np.asarray(actions, np.int32), frameskip)
    lines = []
    prev, n = None, 0
    for a in acts:
        mx, my, j, d, g = decode_action(int(a))
        keys = []
        if mx < 0:
            keys.append("L")
        elif mx > 0:
            keys.append("R")
        if my < 0:
            keys.append("U")
        elif my > 0:
            keys.append("D")
        if j:
            keys.append("J")
        if d:
            keys.append("X")
        if g:
            keys.append("G")
        k = tuple(keys)
        if k == prev and n < 9999:
            n += 1
        else:
            if prev is not None:
                lines.append(f"{n:4d}" + ("," + ",".join(prev) if prev else ""))
            prev, n = k, 1
    if prev is not None:
        lines.append(f"{n:4d}" + ("," + ",".join(prev) if prev else ""))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.run))
    lines = to_tas_lines(d["actions"], d.get("frameskip", 1))
    hdr = ["# Exported from celeste-rl-speedrun (simulator run; original levels).",
           f"# frames: {sum(int(l.split(',')[0]) for l in lines)}",
           f"# in-game time in the simulator: {d.get('best_seconds_igt', '')}", ""]
    open(a.out, "w").write("\n".join(hdr + lines) + "\n")
    print(f"wrote {a.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
