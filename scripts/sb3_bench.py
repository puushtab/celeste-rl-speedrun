"""Run the algo_bench notebook's learners (SB3 PPO, DQN, QR-DQN) on simulator rooms.

Same model settings and greedy-evaluation protocol as notebooks/algo_bench.ipynb, with
CelesteSimEnv in place of MockRoom.  Runs in parallel processes, one CSV per run.

usage: python scripts/sb3_bench.py --rooms 0 3 4 --seeds 0 1 2 3 4 --workers 4
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from multiprocessing import get_context

OUT = os.environ.get("SB3_BENCH_OUT", "runs/sb3_bench")
SAVE_MODELS = os.environ.get("SB3_BENCH_SAVE_MODELS", "") == "1"
STEPS = {"time": 60_000, "shaped": 150_000, "time_restart": 150_000, "shaped_restart": 150_000}
RESTART_P = 0.5
N_EVALS = 20
FRAMESKIP = 4


def make_model(algo, env, gamma, seed):
    from sb3_contrib import QRDQN
    from stable_baselines3 import DQN, PPO
    net = dict(net_arch=[128, 128])
    if algo == "PPO":
        return PPO("MlpPolicy", env, n_steps=1024, batch_size=128, n_epochs=8, gamma=gamma, gae_lambda=0.95,
                   ent_coef=0.01, learning_rate=3e-4, policy_kwargs=net, seed=seed, device="cpu", verbose=0)
    common = dict(learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000, batch_size=128, gamma=gamma,
                  train_freq=4, gradient_steps=1, target_update_interval=1_000, exploration_fraction=0.4,
                  exploration_final_eps=0.05, policy_kwargs=net, seed=seed, device="cpu", verbose=0)
    if algo == "DQN":
        return DQN("MlpPolicy", env, **common)
    if algo == "QR-DQN":
        common["policy_kwargs"] = dict(net_arch=[128, 128], n_quantiles=50)
        return QRDQN("MlpPolicy", env, **common)
    raise ValueError(algo)


def run_one(job):
    room, mode, algo, seed = job
    path = f"{OUT}/room{room}_{mode}_{algo}_{seed}.csv"
    if os.path.exists(path):
        return path
    import numpy as np
    import pandas as pd
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    from celeste_rl.gym_env import CelesteSimEnv
    torch.set_num_threads(1)
    steps = STEPS[mode]
    base = CelesteSimEnv(room=room, reward_mode=mode.replace("_restart", ""), frameskip=FRAMESKIP)
    if mode.endswith("_restart"):
        # restart-from-searched-states arm: episodes start from a savestate on the
        # Go-Explore route of this room with probability RESTART_P (else from the spawn)
        import gymnasium as gym
        d = np.load(f"runs/ge_room{room}/demo.npz")
        from celeste_rl.sim import IF, info_raw
        st = d["states"][info_raw(d["states"])[:, IF["room"]] == room]
        rng = np.random.default_rng(seed)

        class Restart(gym.Wrapper):
            def reset(self, **kw):
                obs, info = self.env.reset(**kw)
                if rng.random() < RESTART_P:
                    obs = self.env.unwrapped.set_state((st[rng.integers(len(st))].copy(), 0))
                return obs, info
        base = Restart(base)
    env = Monitor(base)
    eval_env = CelesteSimEnv(room=room, reward_mode="time", frameskip=FRAMESKIP)
    model = make_model(algo, env, 0.995, seed)
    rows = []

    def greedy():
        obs, _ = eval_env.reset(seed=10_000)
        done, ret, info = False, 0.0, {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(int(a))
            ret += r
            done = term or trunc
        return ret, info.get("clear_time")

    class Eval(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % (steps // N_EVALS) == 0:
                ret, ct = greedy()
                rows.append(dict(steps=self.num_timesteps, eval_return=ret, clear_frames=ct))
            return True

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=Eval())
    sps = steps / (time.time() - t0)
    df = pd.DataFrame(rows).assign(room=room, mode=mode, algo=algo, seed=seed, steps_per_s=round(sps))
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    if SAVE_MODELS:  # policy weights only (no replay buffer), for scripts/sb3_route_eval.py
        model.save(path[:-4] + ".zip")
    best = df.clear_frames.dropna()
    print(f"room {room + 1} {mode:6s} {algo:6s} seed {seed}: best clear "
          f"{(int(best.min()) if len(best) else None)} f, final {df.eval_return.iloc[-1]:.1f}, {sps:.0f} steps/s",
          flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, nargs="+", default=[0, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--algos", nargs="+", default=["PPO", "DQN", "QR-DQN"])
    ap.add_argument("--modes", nargs="+", default=["shaped", "time"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="output dir (default runs/sb3_bench)")
    ap.add_argument("--save_models", action="store_true", help="also save each final model as .zip")
    ap.add_argument("--qr_seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="QR-DQN is ~5x slower on CPU (50 quantiles x 72 actions); run fewer seeds")
    a = ap.parse_args()
    out = a.out or OUT
    os.environ["SB3_BENCH_OUT"] = out  # read by the spawned workers
    if a.save_models:
        os.environ["SB3_BENCH_SAVE_MODELS"] = "1"
    os.makedirs(out, exist_ok=True)
    jobs = [j for j in itertools.product(a.rooms, a.modes, a.algos, a.seeds)
            if not (j[2] == "QR-DQN" and j[3] not in a.qr_seeds)]
    # longest first: QR-DQN shaped, then the rest
    cost = {"QR-DQN": 2.3, "DQN": 1.1, "PPO": 1.0}
    jobs.sort(key=lambda j: -STEPS[j[1]] * cost[j[2]])
    # one job per worker process: a replay buffer (~0.9 GB) is not always freed between
    # jobs, and a long-lived worker grew to 6 GB and was OOM-killed (its job was lost)
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(run_one, jobs):
            pass


if __name__ == "__main__":
    main()
