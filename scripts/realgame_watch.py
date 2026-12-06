"""Watch (and optionally film) play in the real game at normal speed, 60 frames per second.

    python scripts/realgame_watch.py --run runs/realgame_search_room1/best.json     # a saved run
    python scripts/realgame_watch.py --run runs/realgame_search_room1/best.json --video best_room1.mp4
    python scripts/realgame_watch.py --model runs/realgame_dqn_room1/model          # SB3 DQN policy
    python scripts/realgame_watch.py                                                # random agent
"""
import argparse
import json
import os
import tempfile

import numpy as np

from celeste_rl.realgame.bridge import Bridge
from celeste_rl.realgame.gym_env import CelesteRealEnv


def raw_to_mp4(raw_path, out_path, scale=4, fps=60):
    import imageio
    with open(raw_path, "rb") as f:
        w, h = (int(v) for v in np.frombuffer(f.read(8), dtype=np.int32))
        n, prev = 0, None
        with imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
            while True:
                buf = f.read(w * h * 3)
                if len(buf) < w * h * 3:
                    break
                if buf == prev:   # the window redrew without a new game frame
                    continue
                prev = buf
                img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
                wr.append_data(img.repeat(scale, 0).repeat(scale, 1))
                n += 1
    return n


def play_run(a):
    run = json.load(open(a.run))
    raw = None
    with Bridge() as b:
        b.set_draw_every(1)
        b.set_paced(False)
        b.reset(run.get("area", 1), run["room"], full=True)   # load quickly, then slow down
        b.set_paced(True)
        if a.video:
            raw = os.path.join(tempfile.gettempdir(), "celeste_rl_frames.raw")
            b.record(raw)
        b.step(0, 30)
        for _ in range(a.repeat):
            s = b.reset(run.get("area", 1), run["room"])
            for m, n in run["segments"]:
                s = b.step(m, n)
            ok = s.get("room") != run["room"]
            s = b.step(0, 90)                                  # let the room transition play
            print("replayed %d frames: %s" % (run["frames"], "room cleared, now in room " + str(s.get("room"))
                                              if ok else "DID NOT CLEAR"), flush=True)
        if a.video:
            b.record(None)
        b.set_paced(False)
    if a.video:
        n = raw_to_mp4(raw, a.video)
        os.remove(raw)
        print(f"wrote {a.video} ({n} frames, {n / 60:.1f} s)")


def play_policy(a):
    env = CelesteRealEnv(room=a.room, frameskip=a.frameskip, realtime=True)
    model = None
    if a.model:
        from stable_baselines3 import DQN
        model = DQN.load(a.model, device="cpu")
    try:
        for ep in range(a.episodes):
            obs, _ = env.reset()
            done, info = False, {}
            while not done:
                if model is None:
                    act = env.action_space.sample()
                else:
                    act, _ = model.predict(obs, deterministic=not a.sample)
                obs, r, term, trunc, info = env.step(int(act))
                done = term or trunc
            print(f"episode {ep + 1}: " + (f"cleared in {info['clear_time']} frames" if info["clear_time"]
                                            else "did not clear") + f", deaths {info['deaths']}", flush=True)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="best.json written by realgame_search.py")
    ap.add_argument("--video", default=None, help="with --run: also save an mp4 of the gameplay")
    ap.add_argument("--repeat", type=int, default=1, help="with --run: play it this many times")
    ap.add_argument("--room", default="1")
    ap.add_argument("--model", default=None, help="SB3 DQN checkpoint (without .zip); random agent if omitted")
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the greedy one")
    a = ap.parse_args()
    if a.run:
        play_run(a)
    else:
        play_policy(a)


if __name__ == "__main__":
    main()
