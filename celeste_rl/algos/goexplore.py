"""Go-Explore (Ecoffet et al. 2021), phase 1, adapted to speedrunning.

* Cells: (room, tile x, tile y, dashes, coarse horizontal-speed bucket, state class).
* Each cell stores the state reached in the FEWEST in-game frames (ties broken by
  remaining distance), so the archive doubles as a speedrun optimiser: whenever a
  faster way into a cell is found, everything explored from it inherits the gain.
* Return = restore the simulator state (exact, deterministic); explore = random
  actions with random hold durations (or a policy, see --policy).
* Selection favours (a) rarely chosen cells, (b) the progress frontier while the
  chapter is unfinished, (c) cells whose time recently improved.
Trajectories are stored as a parent-pointer tree so the best run can be replayed.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ..chapter import load_world
from ..sim import IF, N_ACTIONS, STATE_SIZE, info_raw, make_cfg, reset_raw, step_raw


class NodeTree:
    def __init__(self, cap=1 << 20):
        self.parent = np.full(cap, -1, np.int32)
        self.action = np.zeros(cap, np.int8)
        self.n = 1  # node 0 = root

    def add(self, parents: np.ndarray, actions: np.ndarray) -> np.ndarray:
        k = len(parents)
        while self.n + k > len(self.parent):
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1, np.int32)])
            self.action = np.concatenate([self.action, np.zeros(len(self.action), np.int8)])
        ids = np.arange(self.n, self.n + k, dtype=np.int32)
        self.parent[ids] = parents
        self.action[ids] = actions
        self.n += k
        return ids

    def add_one(self, parent: int, action: int) -> int:
        if self.n >= len(self.parent):
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1, np.int32)])
            self.action = np.concatenate([self.action, np.zeros(len(self.action), np.int8)])
        i = self.n
        self.parent[i] = parent
        self.action[i] = action
        self.n += 1
        return i

    def path(self, node: int) -> list[int]:
        out = []
        while node > 0:
            out.append(int(self.action[node]))
            node = int(self.parent[node])
        return out[::-1]


class Archive:
    def __init__(self, cap=1 << 16):
        self.index: dict[int, int] = {}
        self.states = np.zeros((cap, STATE_SIZE), np.uint8)
        self.frames = np.zeros(cap, np.int64)
        self.dist = np.zeros(cap, np.float32)
        self.room = np.zeros(cap, np.int32)
        self.node = np.zeros(cap, np.int32)
        self.chosen = np.zeros(cap, np.int64)
        self.improved_at = np.zeros(cap, np.int64)
        self.n = 0

    def _grow(self):
        cap = len(self.frames) * 2
        for k in ("states", "frames", "dist", "room", "node", "chosen", "improved_at"):
            a = getattr(self, k)
            b = np.zeros((cap,) + a.shape[1:], a.dtype)
            b[: len(a)] = a
            setattr(self, k, b)

    def would_update(self, key, frames, dist):
        i = self.index.get(key)
        if i is None:
            return True
        return frames < self.frames[i] or (frames == self.frames[i] and dist < self.dist[i] - 1e-3)

    def update(self, key, state, frames, dist, room, node, it):
        i = self.index.get(key)
        if i is None:
            if self.n >= len(self.frames):
                self._grow()
            i = self.n
            self.n += 1
            self.index[key] = i
        elif not (frames < self.frames[i] or (frames == self.frames[i] and dist < self.dist[i] - 1e-3)):
            return False
        self.states[i] = state
        self.frames[i] = frames
        self.dist[i] = dist
        self.room[i] = room
        self.node[i] = node
        self.improved_at[i] = it
        return True


def cell_keys(info: np.ndarray, pos_q: int = 8, vx_q: float = 70.0) -> np.ndarray:
    room = info[:, IF["room"]].astype(np.int64)
    cx = (info[:, IF["x"]] // pos_q).astype(np.int64) + 8
    cy = (info[:, IF["y"]] // pos_q).astype(np.int64) + 8
    d = info[:, IF["dashes"]].astype(np.int64)
    vx = np.clip(np.round(info[:, IF["vx"]] / vx_q), -4, 4).astype(np.int64) + 4
    st = info[:, IF["state"]].astype(np.int64)
    st = np.where(st == 1, 1, 0)  # climbing vs not
    return ((((room * 256 + cx) * 256 + cy) * 2 + d) * 9 + vx) * 2 + st


def run(args):
    rng = np.random.default_rng(args.seed)
    world = load_world(args.chapter)
    nr = world.n_rooms
    os.makedirs(args.run_dir, exist_ok=True)
    logf = open(os.path.join(args.run_dir, "log.jsonl"), "a")
    cfg = make_cfg(respawn_on_death=0, max_ep_frames=0)
    tree = NodeTree()
    arch = Archive()
    s0 = reset_raw(1, args.start_room)
    inf0 = info_raw(s0)
    arch.update(int(cell_keys(inf0)[0]), s0[0], 0, float(inf0[0, IF["last_dist"]]), args.start_room, 0, 0)
    target = args.target_room if args.target_room > 0 else nr
    best = None  # (frames, node)
    policy = None
    if args.policy:
        import torch
        from .ppo import Agent
        from ..sim import OBS_DIM, obs_raw
        policy = Agent(OBS_DIM, N_ACTIONS, args.hidden, args.depth)
        policy.load_state_dict(torch.load(args.policy, map_location="cpu"))
        torch.set_num_threads(2)
    t0 = time.time()
    B, T = args.batch, args.explore_steps
    total_steps = 0
    it = 0
    while True:
        it += 1
        n = arch.n
        # ---- select ----
        chosen = arch.chosen[:n].astype(np.float64)
        w = 1.0 / np.sqrt(chosen + 1.0)
        if best is None:
            d = arch.dist[:n].astype(np.float64)
            w *= 0.05 + np.exp(-(d - d.min()) / args.frontier_scale)
        else:
            # optimisation mode: prefer cells on/near the best route & recently improved cells
            rec = (it - arch.improved_at[:n]) < args.recent_window
            w *= 1.0 + args.recent_bonus * rec
        p = w / w.sum()
        sel = rng.choice(n, size=B, p=p)
        np.add.at(arch.chosen, sel, 1)
        states = arch.states[sel].copy()
        start_nodes = arch.node[sel].copy()
        seg_act = np.zeros((B, T), np.int8)
        seg_node = np.full((B, T), -1, np.int64)

        def materialize(j, t):
            k = t
            while k >= 0 and seg_node[j, k] < 0:
                k -= 1
            parent = int(seg_node[j, k]) if k >= 0 else int(start_nodes[j])
            for u in range(k + 1, t + 1):
                parent = tree.add_one(parent, int(seg_act[j, u]))
                seg_node[j, u] = parent
            return parent

        alive = np.ones(B, bool)
        # random action with random hold durations
        act = rng.integers(0, N_ACTIONS, size=B)
        hold = rng.geometric(1.0 / args.mean_hold, size=B)
        for t in range(T):
            if policy is not None and rng.random() < args.policy_prob:
                import torch
                with torch.no_grad():
                    from ..sim import obs_raw
                    logits = policy.actor(torch.from_numpy(obs_raw(states)))
                    act = torch.distributions.Categorical(logits=logits / args.policy_temp).sample().numpy()
            else:
                hold -= 1
                re = hold <= 0
                if re.any():
                    act[re] = rng.integers(0, N_ACTIONS, size=re.sum())
                    hold[re] = rng.geometric(1.0 / args.mean_hold, size=re.sum())
            idx = np.flatnonzero(alive)
            if len(idx) == 0:
                break
            sub = states[idx]
            _, done, _ = step_raw(sub, act[idx].astype(np.int32), args.frameskip, cfg, args.threads)
            states[idx] = sub
            seg_act[idx, t] = act[idx]
            total_steps += len(idx)
            info = info_raw(sub)
            flags = info[:, IF["flags"]].astype(np.int64)
            dead = (flags & 2) == 2
            fin = ((flags & 1) == 1) | (info[:, IF["room"]] >= target)
            frames = info[:, IF["chapter_frames"]].astype(np.int64)
            for j in np.flatnonzero(fin):
                if best is None or frames[j] < best[0]:
                    best = (int(frames[j]), materialize(int(idx[j]), t))
                    print(f"[it {it}] NEW BEST chapter finish: {best[0]} frames ({best[0] * 0.017:.3f}s IGT)", flush=True)
                    logf.write(json.dumps(dict(it=it, steps=total_steps, best_frames=best[0], wall=time.time() - t0)) + "\n")
            ok = ~dead & ~fin
            keys = cell_keys(info)
            dist = info[:, IF["last_dist"]]
            rooms = info[:, IF["room"]].astype(np.int32)
            # dedupe inside the batch: keep fastest per key
            order = np.lexsort((dist, frames, keys))
            ks = keys[order]
            first = np.ones(len(ks), bool)
            first[1:] = ks[1:] != ks[:-1]
            for o in order[first]:
                if not ok[o]:
                    continue
                kk, ff, dd = int(keys[o]), int(frames[o]), float(dist[o])
                if arch.would_update(kk, ff, dd):
                    arch.update(kk, sub[o], ff, dd, int(rooms[o]), materialize(int(idx[o]), t), it)
            alive[idx[~ok]] = False
        if it % args.log_every == 0:
            n = arch.n
            max_room = int(arch.room[:n].max())
            rec = dict(it=it, steps=total_steps, cells=n, max_room=max_room, min_dist=float(arch.dist[:n].min()),
                       best_frames=(best[0] if best else None), nodes=tree.n, wall=round(time.time() - t0, 1))
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(rec, flush=True)
        if it % args.save_every == 0 or (args.max_iters and it >= args.max_iters) or \
                (time.time() - t0) > args.max_seconds:
            save(args, world, tree, arch, best)
        if (args.max_iters and it >= args.max_iters) or (time.time() - t0) > args.max_seconds:
            break
    return best


def save(args, world, tree, arch, best):
    out = dict(best_frames=None)
    if best is not None:
        acts = tree.path(best[1])
        out = dict(best_frames=best[0], best_seconds_igt=best[0] * 0.017, frameskip=args.frameskip, actions=acts)
        # demo states for backward-curriculum RL: states along the best run + frames left to finish
        s = reset_raw(1, args.start_room)
        cfg = make_cfg(respawn_on_death=0)
        states = [s[0].copy()]
        fr = [0]
        for a in acts:
            step_raw(s, np.array([a], np.int32), args.frameskip, cfg)
            states.append(s[0].copy())
            fr.append(int(info_raw(s)[0, IF["chapter_frames"]]))
        fr = np.array(fr)
        np.savez_compressed(os.path.join(args.run_dir, "demo.npz"), states=np.array(states), frames=fr,
                            frames_left=fr[-1] - fr, actions=np.array(acts, np.int32), frameskip=args.frameskip)
    n = arch.n
    out.update(cells=int(n), max_room=int(arch.room[:n].max()))
    with open(os.path.join(args.run_dir, "best.json"), "w") as f:
        json.dump(out, f)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--chapter", default="chapter1")
    p.add_argument("--run_dir", default="runs/goexplore")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--explore_steps", type=int, default=40)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--mean_hold", type=float, default=4.0)
    p.add_argument("--frontier_scale", type=float, default=120.0)
    p.add_argument("--recent_window", type=int, default=50)
    p.add_argument("--recent_bonus", type=float, default=4.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--max_iters", type=int, default=0)
    p.add_argument("--max_seconds", type=float, default=3600)
    p.add_argument("--start_room", type=int, default=0)
    p.add_argument("--target_room", type=int, default=0, help="stop when this room index is reached (0 = chapter end)")
    p.add_argument("--policy", default="")
    p.add_argument("--policy_prob", type=float, default=0.5)
    p.add_argument("--policy_temp", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
