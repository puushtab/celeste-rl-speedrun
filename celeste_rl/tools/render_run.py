"""Render a recorded run (action list at some frameskip) to mp4 with a HUD.

usage: python -m celeste_rl.tools.render_run --chapter chapter1 --run runs/x/best.json --out video.mp4
The json must contain "actions" and "frameskip". Deaths respawn (with the death time charged).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..chapter import IGT_PER_FRAME, load_world
from ..render import Renderer, write_mp4
from ..sim import IF, Batch, make_cfg


def render_actions(world, actions, frameskip, scale=3, title="", max_frames=60 * 400, every=1):
    b = Batch(1)
    b.reset(rooms=np.zeros(1, np.int32))
    R = Renderer(world, scale=scale)
    cfg = make_cfg(respawn_on_death=1, max_ep_frames=0)
    frames = []
    k = 0
    for a in actions:
        for _ in range(frameskip):
            b.step(np.array([a], np.int32), 1, cfg)
            inf = b.info()[0]
            k += 1
            if k % every == 0:
                hud = {"": title, "time": f"{inf[IF['chapter_frames']] * IGT_PER_FRAME:6.3f}s",
                       "room": f"{int(inf[IF['room']]) + 1}/{world.n_rooms}", "deaths": int(inf[IF['deaths']])}
                frames.append(R.frame(b, 0, hud=hud))
            if int(inf[IF["flags"]]) & 1 or k > max_frames:
                # hold the last frame for 1 s
                frames.extend([frames[-1]] * 60)
                return frames, inf
    return frames, b.info()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", default="chapter1")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--png_every", type=int, default=0, help="also dump every Nth frame as png (debug)")
    a = ap.parse_args()
    world = load_world(a.chapter)
    d = json.load(open(a.run))
    frames, inf = render_actions(world, d["actions"], d["frameskip"], a.scale, a.title)
    write_mp4(frames, a.out)
    print(f"wrote {a.out}: {len(frames)} frames, finished={bool(int(inf[IF['flags']]) & 1)} "
          f"igt={inf[IF['chapter_frames']] * IGT_PER_FRAME:.3f}s deaths={int(inf[IF['deaths']])}")
    if a.png_every:
        from PIL import Image
        for i in range(0, len(frames), a.png_every):
            Image.fromarray(frames[i]).save(a.out.replace(".mp4", f"_{i:05d}.png"))


if __name__ == "__main__":
    main()
