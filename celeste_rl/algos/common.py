"""Shared RL utilities: networks, chapter evaluation, logging."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from ..sim import IF, info_raw, make_cfg, obs_raw, reset_raw, step_raw


def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, depth=2, out_std=0.01, layernorm=False, act=nn.ReLU):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers.append(layer_init(nn.Linear(d, hidden)))
            if layernorm:
                layers.append(nn.LayerNorm(hidden))
            layers.append(act())
            d = hidden
        layers.append(layer_init(nn.Linear(d, out_dim), std=out_std))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def run_chapter(act_fn, frameskip: int, start_state=None, max_frames: int = 60 * 300, respawn: bool = True,
                max_deaths: int = 30):
    """Play a full chapter (from room 0 spawn unless start_state) with a deterministic act_fn(obs)->actions.

    Returns dict(finished, chapter_frames, deaths, room, actions, seconds)."""
    s = reset_raw(1, 0) if start_state is None else start_state[None].copy()
    cfg = make_cfg(respawn_on_death=int(respawn), max_ep_frames=0)
    actions = []
    while True:
        o = obs_raw(s)
        a = int(np.asarray(act_fn(o)).reshape(-1)[0])
        actions.append(a)
        _, done, _ = step_raw(s, np.array([a], np.int32), frameskip, cfg)
        inf = info_raw(s)[0]
        flags = int(inf[IF["flags"]])
        if flags & 1:
            fr = int(inf[IF["chapter_frames"]])
            return dict(finished=True, chapter_frames=fr, seconds=fr / 60.0, deaths=int(inf[IF["deaths"]]),
                        room=int(inf[IF["room"]]), actions=actions, frameskip=frameskip)
        if done or inf[IF["chapter_frames"]] >= max_frames or inf[IF["deaths"]] >= max_deaths:
            fr = int(inf[IF["chapter_frames"]])
            return dict(finished=False, chapter_frames=fr, seconds=fr / 60.0, deaths=int(inf[IF["deaths"]]),
                        room=int(inf[IF["room"]]), actions=actions, frameskip=frameskip,
                        dist=float(inf[IF["last_dist"]]))


class Logger:
    def __init__(self, run_dir):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self.f = open(os.path.join(run_dir, "log.jsonl"), "a")
        self.t0 = time.time()

    def log(self, **kw):
        kw["wall"] = round(time.time() - self.t0, 1)
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()

    def save_json(self, name, obj):
        with open(os.path.join(self.run_dir, name), "w") as f:
            json.dump(obj, f)


def better(a, b):
    """Is chapter result a better than b? (more rooms, then finished faster, then fewer deaths)."""
    if b is None:
        return True
    ka = (a["finished"], a["room"], -a["chapter_frames"] if a["finished"] else -a.get("dist", 0), -a["deaths"])
    kb = (b["finished"], b["room"], -b["chapter_frames"] if b["finished"] else -b.get("dist", 0), -b["deaths"])
    return ka > kb


def run_chapter_batch(logits_fn, frameskip: int, n: int = 32, temp: float = 1.0, max_frames: int = 60 * 300,
                      max_deaths: int = 30, seed: int = 0):
    """Play n full chapters in parallel with a sampled policy (temp=0 -> greedy).

    logits_fn(obs[n, D]) -> logits[n, A]. Returns list of result dicts (see run_chapter)."""
    rng = np.random.default_rng(seed)
    s = reset_raw(n, 0)
    cfg = make_cfg(respawn_on_death=1, max_ep_frames=0)
    acts = [[] for _ in range(n)]
    active = np.ones(n, bool)
    res = [None] * n
    while active.any():
        idx = np.flatnonzero(active)
        sub = s[idx]
        lg = np.asarray(logits_fn(obs_raw(sub)), np.float64)
        if temp <= 0:
            a = lg.argmax(-1)
        else:
            z = lg / temp
            z = z - z.max(-1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(-1, keepdims=True)
            u = rng.random((len(idx), 1))
            a = (p.cumsum(-1) < u).sum(-1)
            a = np.minimum(a, lg.shape[1] - 1)
        a = a.astype(np.int32)
        step_raw(sub, a, frameskip, cfg)
        s[idx] = sub
        inf = info_raw(sub)
        for k, i in enumerate(idx):
            acts[i].append(int(a[k]))
            fl = int(inf[k, IF["flags"]])
            fr = int(inf[k, IF["chapter_frames"]])
            if fl & 1 or fr >= max_frames or inf[k, IF["deaths"]] >= max_deaths:
                res[i] = dict(finished=bool(fl & 1), chapter_frames=fr, seconds=fr / 60.0,
                              deaths=int(inf[k, IF["deaths"]]), room=int(inf[k, IF["room"]]), actions=acts[i],
                              frameskip=frameskip, dist=float(inf[k, IF["last_dist"]]))
                active[i] = False
    return res
