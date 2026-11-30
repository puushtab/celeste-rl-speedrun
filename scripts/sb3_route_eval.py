"""Where along the searched route can a trained SB3 policy finish the room?

Loads the models saved by `scripts/sb3_bench.py --save_models` and runs each one greedily from every
savestate on the room's Go-Explore route (runs/ge_room{R}/demo.npz) and from the spawn.  A policy that only
learned the end of the room clears from late route states but not from early ones.

usage: python scripts/sb3_route_eval.py --dir runs/sb3_restart_diag --room 4
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/sb3_restart_diag")
    ap.add_argument("--room", type=int, default=4)
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from sb3_contrib import QRDQN
    from stable_baselines3 import DQN, PPO

    from celeste_rl.gym_env import CelesteSimEnv
    from celeste_rl.sim import IF, info_raw
    torch.set_num_threads(1)
    d = np.load(f"runs/ge_room{a.room}/demo.npz")
    states = d["states"][info_raw(d["states"])[:, IF["room"]] == a.room]
    env = CelesteSimEnv(room=a.room, reward_mode="time", frameskip=a.frameskip)
    classes = {"PPO": PPO, "DQN": DQN, "QR-DQN": QRDQN}

    def run(model, start):
        obs, _ = env.reset(seed=0)
        if start is not None:
            obs = env.set_state((start.copy(), 0))
        done, info = False, {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(act))
            done = term or trunc
        return info.get("clear_time")

    rows = []
    for path in sorted(glob.glob(f"{a.dir}/room{a.room}_*.zip")):
        name = os.path.basename(path)[:-4]
        _, mode, algo, seed = name.split("_", 1)[0], *name.split("_", 1)[1].rsplit("_", 2)
        model = classes[algo].load(path, device="cpu")
        spawn = run(model, None)
        clears = [run(model, s) for s in states]
        ok = [c is not None for c in clears]
        # earliest route position from which every later start also clears
        tail = len(ok)
        while tail > 0 and ok[tail - 1]:
            tail -= 1
        rows.append(dict(model=name, mode=mode, algo=algo, seed=int(seed), spawn_clear=spawn,
                         route_states=len(ok), route_cleared=int(sum(ok)),
                         solved_tail_from=round(tail / len(ok), 3), clears=clears))
        print(f"{name:32s} spawn {str(spawn):>5s}  route {sum(ok):3d}/{len(ok)} cleared, "
              f"solves every start after {100 * tail / len(ok):5.1f}% of the route", flush=True)
    out = a.out or f"{a.dir}/route_eval.json"
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
