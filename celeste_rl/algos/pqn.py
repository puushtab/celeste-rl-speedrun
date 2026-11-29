"""PQN: Parallelised Q-Network (Gallici et al. 2024, "Simplifying Deep Temporal
Difference Learning").  Q-learning with LayerNorm, Q(lambda) targets computed on
short on-policy rollouts from many vectorised envs, epsilon-greedy exploration,
no replay buffer and no target network.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from ..chapter import load_world
from ..env import StartSampler, VecEnv
from .common import MLP, Logger, better, run_chapter


def train(args):
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    world = load_world(args.chapter)
    sampler = StartSampler(world, arrival_prob=args.arrival_prob, seed=args.seed)
    env = VecEnv(world, args.n_envs, frameskip=args.frameskip, max_ep_frames=args.max_ep_frames,
                 cfg_kwargs=dict(prog_scale=args.prog_scale, time_penalty=args.time_penalty,
                                 room_bonus=args.room_bonus, finish_bonus=args.finish_bonus,
                                 death_penalty=args.death_penalty),
                 sampler=sampler, nthreads=args.sim_threads, seed=args.seed)
    q = MLP(env.obs_dim, env.n_actions, args.hidden, args.depth, out_std=0.01, layernorm=True)
    opt = torch.optim.RAdam(q.parameters(), lr=args.lr)
    logger = Logger(args.run_dir)
    logger.save_json("args.json", vars(args))
    N, T = args.n_envs, args.n_steps
    obs = torch.from_numpy(env.reset())
    n_updates = args.total_steps // (N * T)
    steps = 0
    ep_stats = deque(maxlen=500)
    best_eval = None
    t0 = time.time()
    for update in range(1, n_updates + 1):
        frac = (update - 1) / n_updates
        eps = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end) * frac / args.eps_decay_frac)
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - frac if args.anneal else 1.0)
        O = torch.zeros((T + 1, N, env.obs_dim))
        A = torch.zeros((T, N), dtype=torch.long)
        R = torch.zeros((T, N))
        D = torch.zeros((T, N))
        for t in range(T):
            O[t] = obs
            with torch.no_grad():
                qv = q(obs)
            a = qv.argmax(-1).numpy()
            rand = rng.random(N) < eps
            a[rand] = rng.integers(0, env.n_actions, rand.sum())
            nobs, rew, done, trunc, final_obs, stats = env.step(a)
            if final_obs is not None:
                with torch.no_grad():
                    fq = q(torch.from_numpy(final_obs)).max(-1).values.numpy()
                rew[np.flatnonzero(trunc)] += args.gamma * fq
            A[t] = torch.from_numpy(a)
            R[t] = torch.from_numpy(rew)
            D[t] = torch.from_numpy((done | trunc).astype(np.float32))
            ep_stats.extend(stats)
            obs = torch.from_numpy(nobs)
        O[T] = obs
        steps += N * T
        # Q(lambda) targets
        with torch.no_grad():
            qmax = q(O.reshape(-1, env.obs_dim)).max(-1).values.reshape(T + 1, N)
        G = torch.zeros((T, N))
        nxt = qmax[T]
        for t in reversed(range(T)):
            boot = qmax[t + 1]
            nxt = R[t] + args.gamma * (1 - D[t]) * (args.lam * nxt + (1 - args.lam) * boot)
            G[t] = nxt
        bO = O[:T].reshape(-1, env.obs_dim)
        bA = A.reshape(-1)
        bG = G.reshape(-1)
        B = N * T
        mb = B // args.n_minibatches
        for _ in range(args.update_epochs):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                qa = q(bO[idx]).gather(1, bA[idx, None]).squeeze(1)
                loss = 0.5 * ((qa - bG[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), args.max_grad_norm)
                opt.step()
        sps = steps / (time.time() - t0)
        if update % args.log_every == 0 or update == 1:
            st = list(ep_stats)
            full = [s for s in st if s["start_room"] == 0 and s["finished"]]
            logger.log(update=update, steps=steps, sps=round(sps), eps=round(eps, 4), loss=round(loss.item(), 4),
                       ep_len=round(float(np.mean([s["frames"] for s in st])) if st else 0, 1),
                       rooms_cleared=round(float(np.mean([s["rooms_cleared"] for s in st])) if st else 0, 3),
                       death_rate=round(float(np.mean([s["died"] for s in st])) if st else 0, 3),
                       pass_rate=[round(x, 2) for x in env.sampler.pass_rate],
                       best_full=min([s["chapter_frames"] for s in full]) if full else None)
        if update % args.eval_every == 0 or update == n_updates:
            def act_fn(o):
                with torch.no_grad():
                    return q(torch.from_numpy(o)).argmax(-1).numpy()
            res = run_chapter(act_fn, args.frameskip, max_frames=args.eval_max_frames)
            logger.log(update=update, steps=steps, eval_finished=res["finished"], eval_room=res["room"],
                       eval_frames=res["chapter_frames"], eval_deaths=res["deaths"])
            torch.save(q.state_dict(), os.path.join(args.run_dir, "last.pt"))
            if better(res, best_eval):
                best_eval = res
                torch.save(q.state_dict(), os.path.join(args.run_dir, "best.pt"))
                logger.save_json("best_eval.json", res)
            print(f"[{args.run_dir}] upd {update}/{n_updates} steps {steps} sps {sps:.0f} eps {eps:.3f} "
                  f"eval room {res['room']} fin {res['finished']} t {res['seconds']:.2f}s", flush=True)
    return best_eval


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--chapter", default="chapter1")
    p.add_argument("--run_dir", default="runs/pqn")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total_steps", type=int, default=50_000_000)
    p.add_argument("--n_envs", type=int, default=256)
    p.add_argument("--n_steps", type=int, default=32)
    p.add_argument("--n_minibatches", type=int, default=8)
    p.add_argument("--update_epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--anneal", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.65)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.01)
    p.add_argument("--eps_decay_frac", type=float, default=0.25)
    p.add_argument("--max_grad_norm", type=float, default=10.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--max_ep_frames", type=int, default=900)
    p.add_argument("--prog_scale", type=float, default=0.0125)
    p.add_argument("--time_penalty", type=float, default=0.01)
    p.add_argument("--room_bonus", type=float, default=1.0)
    p.add_argument("--finish_bonus", type=float, default=5.0)
    p.add_argument("--death_penalty", type=float, default=2.0)
    p.add_argument("--arrival_prob", type=float, default=0.5)
    p.add_argument("--torch_threads", type=int, default=4)
    p.add_argument("--sim_threads", type=int, default=4)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_max_frames", type=int, default=60 * 240)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
