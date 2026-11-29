"""PPO (clipped, GAE, vectorised envs) for the chapter environment.

CleanRL-style implementation tuned for a 4-core CPU: separate actor / critic
MLPs over the 1070-d observation, Discrete(72) actions, truncation
bootstrapping, room curriculum + arrival-state starts (see env.py), optional
demonstration-state starts for a backward curriculum (Go-Explore phase 2).
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ..chapter import load_world
from ..env import StartSampler, VecEnv
from .common import MLP, Logger, better, run_chapter, run_chapter_batch


class Agent(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=256, depth=2):
        super().__init__()
        self.actor = MLP(obs_dim, n_actions, hidden, depth, out_std=0.01)
        self.critic = MLP(obs_dim, 1, hidden, depth, out_std=1.0)

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def act(self, x, deterministic=False):
        logits = self.actor(x)
        if deterministic:
            return logits.argmax(-1)
        return Categorical(logits=logits).sample()


class DemoCurriculum:
    """Backward curriculum over states of a demonstration trajectory (Salimans & Chen 2018).

    Starts are sampled from demo states with index >= cursor; the cursor moves back when the
    success rate (finishing the chapter from those starts no slower than the demo + slack) is high."""

    def __init__(self, demo_states, demo_frames_left, step_back=8, window=24, threshold=0.6, seed=0,
                 mode="uniform"):
        self.S = demo_states
        self.left = demo_frames_left
        self.mode = mode
        self.cursor = len(demo_states) - 1 if mode == "backward" else 0
        self.step_back = step_back
        self.window = window
        self.threshold = threshold
        self.rng = np.random.default_rng(seed)
        self.hist = deque(maxlen=200)

    def sample(self, k):
        lo = self.cursor
        hi = min(len(self.S), self.cursor + self.window) if self.mode == "backward" else len(self.S) - 1
        idx = self.rng.integers(lo, hi, size=k)
        return idx, self.S[idx]

    def report(self, success):
        self.hist.append(float(success))
        if len(self.hist) >= 100 and np.mean(self.hist) >= self.threshold and self.cursor > 0:
            self.cursor = max(0, self.cursor - self.step_back)
            self.hist.clear()


def train(args):
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    world = load_world(args.chapter)
    sampler = StartSampler(world, arrival_prob=args.arrival_prob, room_weights=args.room_weights, seed=args.seed,
                           fixed_room=args.fixed_room)
    demo = None
    if args.demo:
        d = np.load(args.demo)
        demo = DemoCurriculum(d["states"], d["frames_left"], step_back=args.demo_step_back,
                              threshold=args.demo_threshold, seed=args.seed, mode=args.demo_mode)
    env = VecEnv(world, args.n_envs, frameskip=args.frameskip, max_ep_frames=args.max_ep_frames,
                 cfg_kwargs=dict(prog_scale=args.prog_scale, time_penalty=args.time_penalty,
                                 room_bonus=args.room_bonus, finish_bonus=args.finish_bonus,
                                 death_penalty=args.death_penalty),
                 sampler=sampler, nthreads=args.sim_threads, seed=args.seed, count_bonus=args.count_bonus)
    agent = Agent(env.obs_dim, env.n_actions, args.hidden, args.depth)
    if args.init:
        agent.load_state_dict(torch.load(args.init, map_location="cpu"))
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    logger = Logger(args.run_dir)
    if args.demo and args.bc_steps > 0:
        bc_pretrain(agent, np.load(args.demo), args, logger)
    bc_X = bc_Y = None
    if args.demo and args.bc_coef > 0:
        from ..sim import obs_raw
        _d = np.load(args.demo)
        bc_X = torch.from_numpy(obs_raw(_d["states"][:-1]))
        bc_Y = torch.from_numpy(_d["actions"].astype(np.int64))
    logger.save_json("args.json", vars(args))

    N, T = args.n_envs, args.n_steps
    obs_buf = torch.zeros((T, N, env.obs_dim))
    act_buf = torch.zeros((T, N), dtype=torch.long)
    logp_buf = torch.zeros((T, N))
    rew_buf = torch.zeros((T, N))
    done_buf = torch.zeros((T, N))
    val_buf = torch.zeros((T, N))
    demo_idx = np.full(N, -1)

    obs = env.reset()
    if demo is not None:
        _apply_demo_starts(env, demo, np.arange(N), demo_idx, args.demo_prob)
        obs = env.batch.obs().copy()
    obs_t = torch.from_numpy(obs)
    total_steps = 0
    n_updates = args.total_steps // (N * T)
    ep_stats = deque(maxlen=500)
    best_eval = None
    t_start = time.time()
    for update in range(1, n_updates + 1):
        frac = 1.0 - (update - 1) / n_updates
        for g in opt.param_groups:
            g["lr"] = args.lr * (frac if args.anneal else 1.0)
        ent_coef = args.ent_coef * (frac if args.anneal_ent else 1.0) + args.ent_min
        for t in range(T):
            obs_buf[t] = obs_t
            with torch.no_grad():
                logits = agent.actor(obs_t)
                dist = Categorical(logits=logits)
                a = dist.sample()
                logp_buf[t] = dist.log_prob(a)
                val_buf[t] = agent.value(obs_t)
            act_buf[t] = a
            nobs, rew, done, trunc, final_obs, stats = env.step(a.numpy())
            if final_obs is not None:
                with torch.no_grad():
                    fv = agent.value(torch.from_numpy(final_obs)).numpy()
                rew[np.flatnonzero(trunc)] += args.gamma * fv
            ended = done | trunc
            if demo is not None and ended.any():
                ix = np.flatnonzero(ended)
                for i, s in zip(ix, [s for s in stats]):
                    if demo_idx[i] >= 0:
                        demo.report(s["finished"] or s["rooms_cleared"] > 0)
                _apply_demo_starts(env, demo, ix, demo_idx, args.demo_prob)
                nobs = env.batch.obs().copy()
            rew_buf[t] = torch.from_numpy(rew)
            done_buf[t] = torch.from_numpy(ended.astype(np.float32))
            ep_stats.extend(stats)
            obs_t = torch.from_numpy(nobs)
        total_steps += N * T
        # GAE
        with torch.no_grad():
            next_v = agent.value(obs_t)
        adv = torch.zeros_like(rew_buf)
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * nv * nonterm - val_buf[t]
            last = delta + args.gamma * args.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + val_buf
        b_obs = obs_buf.reshape(-1, env.obs_dim)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = val_buf.reshape(-1)
        B = N * T
        mb = B // args.n_minibatches
        clipfracs = []
        for ep in range(args.update_epochs):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                logits = agent.actor(b_obs[idx])
                dist = Categorical(logits=logits)
                newlogp = dist.log_prob(b_act[idx])
                ent = dist.entropy().mean()
                ratio = (newlogp - b_logp[idx]).exp()
                a_ = b_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                v = agent.value(b_obs[idx])
                v_clip = b_val[idx] + (v - b_val[idx]).clamp(-args.clip_v, args.clip_v)
                vl = 0.5 * torch.max((v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent + args.vf_coef * vl
                if bc_X is not None:
                    bi = torch.randint(0, len(bc_X), (min(256, len(bc_X)),))
                    bc_c = args.bc_coef * (frac if args.anneal_bc else 1.0) + args.bc_min
                    loss = loss + bc_c * nn.functional.cross_entropy(agent.actor(bc_X[bi]), bc_Y[bi])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())
        sps = total_steps / (time.time() - t_start)
        if update % args.log_every == 0 or update == 1:
            st = list(ep_stats)
            full = [s for s in st if s["start_room"] == 0 and s["finished"]]
            logger.log(update=update, steps=total_steps, sps=round(sps), entropy=round(ent.item(), 3),
                       vloss=round(vl.item(), 4), clipfrac=round(float(np.mean(clipfracs)), 3),
                       ep_len=round(float(np.mean([s["frames"] for s in st])) if st else 0, 1),
                       rooms_cleared=round(float(np.mean([s["rooms_cleared"] for s in st])) if st else 0, 3),
                       death_rate=round(float(np.mean([s["died"] for s in st])) if st else 0, 3),
                       pass_rate=[round(x, 2) for x in env.sampler.pass_rate],
                       demo_cursor=(demo.cursor if demo is not None else None),
                       full_runs=len(full),
                       best_full=min([s["chapter_frames"] for s in full]) if full else None)
        if update % args.eval_every == 0 or update == n_updates:
            def act_fn(o):
                with torch.no_grad():
                    return agent.act(torch.from_numpy(o), deterministic=True).numpy()
            res = run_chapter(act_fn, args.frameskip, max_frames=args.eval_max_frames)
            def logits_fn(o):
                with torch.no_grad():
                    return agent.actor(torch.from_numpy(o)).numpy()
            samp = run_chapter_batch(logits_fn, args.frameskip, n=args.eval_samples, temp=1.0,
                                     max_frames=args.eval_max_frames, seed=update)
            fin = [r for r in samp if r["finished"]]
            bs = min(fin, key=lambda r: (r["deaths"] > 0, r["chapter_frames"])) if fin else None
            logger.log(update=update, steps=total_steps, eval_finished=res["finished"], eval_room=res["room"],
                       eval_frames=res["chapter_frames"], eval_deaths=res["deaths"],
                       sample_finish_rate=len(fin) / len(samp),
                       sample_best_frames=(bs["chapter_frames"] if bs else None),
                       sample_best_deaths=(bs["deaths"] if bs else None),
                       sample_mean_room=float(np.mean([r["room"] for r in samp])))
            if bs is not None:
                prev = getattr(train, "_best_sample", None)
                if prev is None or (bs["deaths"], bs["chapter_frames"]) < (prev["deaths"], prev["chapter_frames"]):
                    train._best_sample = bs
                    logger.save_json("best_sample_run.json", bs)
            torch.save(agent.state_dict(), os.path.join(args.run_dir, "last.pt"))
            if better(res, best_eval):
                best_eval = res
                torch.save(agent.state_dict(), os.path.join(args.run_dir, "best.pt"))
                logger.save_json("best_eval.json", {k: v for k, v in res.items()})
            print(f"[{args.run_dir}] upd {update}/{n_updates} steps {total_steps} sps {sps:.0f} "
                  f"eval room {res['room']} fin {res['finished']} t {res['seconds']:.2f}s deaths {res['deaths']}",
                  flush=True)
    return best_eval


def bc_pretrain(agent, d, args, logger):
    """Behaviour cloning of the actor on the demonstration (Go-Explore phase-2 warm start)."""
    from ..sim import obs_raw
    S, A = d["states"][:-1], d["actions"]
    X = torch.from_numpy(obs_raw(S))
    Y = torch.from_numpy(A.astype(np.int64))
    opt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
    for it in range(args.bc_steps):
        idx = torch.randint(0, len(X), (min(512, len(X)),))
        loss = nn.functional.cross_entropy(agent.actor(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (agent.actor(X).argmax(-1) == Y).float().mean().item()
    logger.log(bc_loss=round(loss.item(), 4), bc_acc=round(acc, 3))
    print(f"BC pretrain: loss {loss.item():.3f} acc {acc:.3f}", flush=True)


def _apply_demo_starts(env, demo, ix, demo_idx, prob):
    rng = demo.rng
    use = ix[rng.random(len(ix)) < prob]
    demo_idx[ix] = -1
    if len(use):
        di, st = demo.sample(len(use))
        env.batch.states[use] = st
        env.batch.set_ep_frames(use, 0)
        from ..sim import IF as _IF
        r = env.batch.info()[use, _IF["room"]].astype(np.int64)
        env.start_room[use] = r
        env.prev_room[use] = r
        demo_idx[use] = di


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--chapter", default="chapter1")
    p.add_argument("--run_dir", default="runs/ppo")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total_steps", type=int, default=50_000_000)
    p.add_argument("--n_envs", type=int, default=256)
    p.add_argument("--n_steps", type=int, default=128)
    p.add_argument("--n_minibatches", type=int, default=8)
    p.add_argument("--update_epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal", type=int, default=1)
    p.add_argument("--anneal_ent", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--clip_v", type=float, default=10.0)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--ent_min", type=float, default=0.0005)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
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
    p.add_argument("--room_weights", default="fail")
    p.add_argument("--fixed_room", type=int, default=None)
    p.add_argument("--demo", default="")
    p.add_argument("--demo_prob", type=float, default=0.75)
    p.add_argument("--demo_step_back", type=int, default=8)
    p.add_argument("--demo_threshold", type=float, default=0.6)
    p.add_argument("--demo_mode", default="uniform")
    p.add_argument("--bc_steps", type=int, default=0)
    p.add_argument("--eval_samples", type=int, default=16)
    p.add_argument("--count_bonus", type=float, default=0.0)
    p.add_argument("--bc_coef", type=float, default=0.0)
    p.add_argument("--bc_min", type=float, default=0.0)
    p.add_argument("--anneal_bc", type=int, default=1)
    p.add_argument("--init", default="")
    p.add_argument("--torch_threads", type=int, default=4)
    p.add_argument("--sim_threads", type=int, default=4)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--eval_max_frames", type=int, default=60 * 240)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
