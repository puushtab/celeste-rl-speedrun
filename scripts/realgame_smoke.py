"""Smoke test of the real-game bridge: connect, reset, step, check determinism, measure speed.

    python scripts/realgame_smoke.py [--room 1] [--steps 2000] [--loads 20]
"""
import argparse
import time

import numpy as np

from celeste_rl.realgame.bridge import Bridge, buttons
from celeste_rl.realgame.gym_env import CelesteRealEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="1")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--draw_every", type=int, default=0)
    ap.add_argument("--loads", type=int, default=20, help="savestate loads in the determinism check (0 = skip)")
    a = ap.parse_args()

    with Bridge() as b:
        print("hello:", b.info)
        t = time.time()
        s = b.reset(1, a.room, full=True)
        print(f"full reset: {time.time() - t:.2f} s -> room {s['room']} player {s['player']}")
        g = b.grid()
        print("\n".join(g["rows"]))
        ents = b.entities()
        kinds = {}
        for e in ents:
            kinds[e["type"]] = kinds.get(e["type"], 0) + 1
        print("entities:", kinds)
        print("rooms:", [r["name"] for r in b.rooms()][:12], "...")

        # determinism: the same inputs from the same reset must give the same trajectory
        rng = np.random.default_rng(0)
        seq = [(buttons(*(int(v) for v in rng.integers(-1, 2, 2)), *(int(v) for v in rng.integers(0, 2, 3))), 2)
               for _ in range(60)]
        ends = []
        for _ in range(3):
            b.reset(1, a.room)
            traj = []
            for m, n in seq:
                s = b.step(m, n)
                p = s.get("player") or {}
                traj.append((p.get("x"), p.get("y"), p.get("vx"), p.get("vy"), s["died"]))
            ends.append(hash(tuple(traj)))
        print("determinism over 3 replays of 120 random frames:", "OK" if len(set(ends)) == 1 else "MISMATCH")

        t = time.time()
        b.reset(1, a.room)
        print(f"fast reset: {time.time() - t:.3f} s")

        # savestate determinism (Speedrun Tool): the same inputs after every load must give the
        # same trajectory. The chapter search relies on this.
        if a.loads:
            for _ in range(600):   # wait until the respawn is over and a savestate can be taken
                s = b.state()
                p = s.get("player") or {}
                if not s.get("transitioning") and p.get("in_control") and not s.get("died"):
                    break
                b.step(0, 1)
            b.save_state("smoke")
            ends, load_ms = [], []
            for _ in range(a.loads):
                t = time.time()
                b.load_state("smoke")
                load_ms.append(1000 * (time.time() - t))
                traj = []
                for m, n in seq:
                    s = b.step(m, n)
                    p = s.get("player") or {}
                    traj.append((p.get("x"), p.get("y"), p.get("vx"), p.get("vy"), s["died"]))
                ends.append(hash(tuple(traj)))
            b.clear_state("smoke")
            same = max(ends.count(e) for e in set(ends))
            print(f"savestate determinism: {same} of {a.loads} loads gave the same 120-frame trajectory"
                  f" -> {'OK' if same == a.loads else 'MISMATCH'}; load {np.median(load_ms):.1f} ms median,"
                  f" first {load_ms[0]:.0f} ms, max {max(load_ms):.0f} ms")

    env = CelesteRealEnv(room=a.room, draw_every=a.draw_every)
    obs, info = env.reset()
    print("obs", obs.shape, "room", info)
    t, frames0 = time.time(), env._s["frames"]
    ret, eps, deaths = 0.0, 0, 0
    for _ in range(a.steps):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ret += r
        if term or trunc:
            eps += 1
            deaths += info["deaths"]
            print(f"  episode end: cleared={term} clear_time={info['clear_time']} deaths={info['deaths']} return={ret:.1f}")
            ret = 0.0
            obs, _ = env.reset()
    dt = time.time() - t
    frames = env._s["frames"] - frames0
    print(f"{a.steps} agent steps, {frames} game frames in {dt:.1f} s: "
          f"{a.steps / dt:.0f} steps/s, {frames / dt:.0f} frames/s ({frames / dt / 60:.1f}x real time)")
    env.close()


if __name__ == "__main__":
    main()
