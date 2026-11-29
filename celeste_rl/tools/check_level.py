"""Validate rooms: parse, distance field, beam-search solvability + time, PNG preview.

usage: python -m celeste_rl.tools.check_level celeste_rl/levels/rooms_x.py [--rooms name1,name2] [--beam 800]
The file must define ROOMS = [(name, ascii_string), ...].
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from celeste_rl.render import Renderer
from celeste_rl.search import beam_search
from celeste_rl.sim import Batch, IF, Room, World, reset_raw


def load_rooms(path):
    spec = importlib.util.spec_from_file_location("rooms_mod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = []
    for name, txt in m.ROOMS:
        rows = [r for r in txt.strip("\n").split("\n")]
        out.append(Room(name, rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--rooms", default="")
    ap.add_argument("--beam", type=int, default=800)
    ap.add_argument("--frameskip", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--video", action="store_true", help="write an mp4 of the beam-search solution per room")
    a = ap.parse_args()
    rooms = load_rooms(a.path)
    if a.rooms:
        keep = set(a.rooms.split(","))
        rooms = [r for r in rooms if r.name in keep]
    out_dir = a.out or os.path.join(os.path.dirname(a.path), "_preview")
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for r in rooms:
        r.parse()
        print(f"== room {r.name}: {r.w}x{r.h} tiles, spawn {r.spawn}, ents {len(r.ents)}, crumble groups {r.n_groups}")
        try:
            w = World([r])
        except ValueError as ex:
            print("   INVALID:", ex)
            continue
        print(f"   distance-field length spawn->exit: {w.lengths[0]:.0f} px")
        s = reset_raw(1)[0]
        t0 = time.time()
        res = beam_search(s, beam=a.beam, frameskip=a.frameskip, max_depth=900)
        dt = time.time() - t0
        R = Renderer(w, scale=2)
        b = Batch(1); b.reset()
        img = Image.fromarray(R.frame(b, 0))
        if res["success"]:
            total += res["frames"]
            print(f"   SOLVED in {res['frames']} frames ({res['frames']/60:.2f}s) search {dt:.1f}s")
            # draw path
            from celeste_rl.search import replay
            sts = replay(s, res["actions"], a.frameskip)
            from celeste_rl.sim import info_raw
            inf = info_raw(np.array(sts))
            d = ImageDraw.Draw(img)
            pts = [(int(p[IF["x"]]) * 2, (int(p[IF["y"]]) - 5) * 2) for p in inf if int(p[IF["room"]]) == 0]
            if len(pts) > 1:
                d.line(pts, fill=(255, 60, 60), width=2)
            if a.video:
                from celeste_rl.render import write_mp4
                b2 = Batch(1); b2.reset()
                R2 = Renderer(w, scale=3)
                frames = []
                from celeste_rl.sim import make_cfg, decode_action
                for act in res["actions"]:
                    mx, my, j, dd, g = decode_action(act)
                    for _ in range(a.frameskip):
                        b2.frame(0, mx, my, j, dd, g)
                        frames.append(R2.frame(b2, 0))
                write_mp4(frames, os.path.join(out_dir, f"{r.name}.mp4"))
        else:
            print(f"   NOT SOLVED by beam search (beam={a.beam}) after {dt:.1f}s -- room may be impossible or need a wider beam")
        img.save(os.path.join(out_dir, f"{r.name}.png"))
    print(f"TOTAL solved frames {total} ({total/60:.2f}s)")


if __name__ == "__main__":
    main()
