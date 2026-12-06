"""Train SB3 DQN on one room of the real game (same hyperparameters as scripts/sb3_bench.py).

    python scripts/realgame_dqn.py --room 1 --steps 120000 --out runs/realgame_dqn_room1
"""
import argparse
import json
import os
import time

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from celeste_rl.realgame.gym_env import CelesteRealEnv


class Log(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path, self.eps, self.t0 = path, [], time.time()

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.eps.append({"step": self.num_timesteps, "clear_time": info["clear_time"],
                                 "deaths": info["deaths"], "wall": round(time.time() - self.t0, 1)})
                if len(self.eps) % 50 == 0:
                    last = self.eps[-50:]
                    cl = [e["clear_time"] for e in last if e["clear_time"] is not None]
                    print(f"step {self.num_timesteps:7d}  episodes {len(self.eps):5d}  cleared {len(cl)}/50"
                          f"  best {min(cl) if cl else None}  {self.eps[-1]['wall']:.0f} s", flush=True)
                    json.dump(self.eps, open(self.path, "w"))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="1")
    ap.add_argument("--steps", type=int, default=120_000)
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draw_every", type=int, default=0)
    ap.add_argument("--out", default="runs/realgame_dqn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = CelesteRealEnv(room=a.room, frameskip=a.frameskip, reward_mode="shaped", draw_every=a.draw_every)
    model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000, batch_size=128,
                gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1_000,
                exploration_fraction=0.4, exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[128, 128]),
                seed=a.seed, device="cpu", verbose=0)
    cb = Log(os.path.join(a.out, "episodes.json"))
    model.learn(a.steps, callback=cb)
    json.dump(cb.eps, open(cb.path, "w"))
    model.save(os.path.join(a.out, "model"))

    # greedy evaluation, drawn at normal speed so it can be watched
    env.bridge.set_draw_every(1)
    obs, _ = env.reset()
    actions, done, info = [], False, {}
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        actions.append(int(act))
        obs, r, term, trunc, info = env.step(act)
        done = term or trunc
    print("greedy run:", "cleared in %d frames (%.2f s)" % (info["clear_time"], info["igt"])
          if info["clear_time"] else "did not clear", "deaths", info["deaths"])
    json.dump({"actions": actions, "frameskip": a.frameskip, "clear_time": info["clear_time"]},
              open(os.path.join(a.out, "greedy.json"), "w"))
    env.close()


if __name__ == "__main__":
    main()
