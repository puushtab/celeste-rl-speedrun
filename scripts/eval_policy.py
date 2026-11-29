"""Final evaluation of a trained PPO policy: greedy full-chapter run + stochastic robustness.

usage: python scripts/eval_policy.py runs/ppo_demo_bc/best.pt runs/ppo_demo_bc/final_eval.json
"""
import json
import sys

import numpy as np
import torch

from celeste_rl.algos.common import run_chapter, run_chapter_batch
from celeste_rl.algos.ppo import Agent
from celeste_rl.chapter import load_world
from celeste_rl.sim import N_ACTIONS, OBS_DIM

ckpt, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(4)
world = load_world("chapter1")
agent = Agent(OBS_DIM, N_ACTIONS)
agent.load_state_dict(torch.load(ckpt, map_location="cpu"))


def act_fn(o):
    with torch.no_grad():
        return agent.act(torch.from_numpy(o), deterministic=True).numpy()


def logits_fn(o):
    with torch.no_grad():
        return agent.actor(torch.from_numpy(o)).numpy()


g = run_chapter(act_fn, 2, max_frames=60 * 240)
samp = run_chapter_batch(logits_fn, 2, n=64, temp=1.0, max_frames=60 * 240, seed=123)
fin = [r for r in samp if r["finished"]]
clean = [r for r in fin if r["deaths"] == 0]
res = dict(greedy=dict(finished=g["finished"], frames=g["chapter_frames"], deaths=g["deaths"], room=g["room"]),
           actions=g["actions"], frameskip=2,
           sampled=dict(n=len(samp), finished=len(fin), deathless=len(clean),
                        sub60=sum(1 for r in fin if r["chapter_frames"] <= 3529),
                        median_frames=(float(np.median([r["chapter_frames"] for r in fin])) if fin else None),
                        best_frames=(min(r["chapter_frames"] for r in clean) if clean else None)))
json.dump(res, open(out, "w"))
print(json.dumps({k: v for k, v in res.items() if k != "actions"}, indent=1))
