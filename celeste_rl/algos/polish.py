"""Frame-level polishing of a full-chapter input sequence (local search, TAS-style).

Starts from any finished run (e.g. Go-Explore phase 1 or a policy rollout) given
at some frameskip, expands it to one input per frame and repeatedly proposes
batched local mutations (re-time, delete, duplicate, retarget or toggle the
inputs of a short window).  Every candidate is re-simulated exactly from the
saved state before the mutation to the end of the chapter; the fastest finishing
candidate replaces the current run if it saves frames.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ..chapter import IGT_PER_FRAME, load_world
from ..sim import IF, N_ACTIONS, decode_action, encode_action, info_raw, make_cfg, reset_raw, step_raw

CFG = make_cfg(respawn_on_death=0, max_ep_frames=0)


def simulate_all(actions: np.ndarray):
    """Return states before every frame (len L+1) and the finish frame count (or None)."""
    s = reset_raw(1, 0)
    states = np.zeros((len(actions) + 1, s.shape[1]), np.uint8)
    states[0] = s[0]
    for i, a in enumerate(actions):
        step_raw(s, np.array([a], np.int32), 1, CFG)
        states[i + 1] = s[0]
        fl = int(info_raw(s)[0, IF["flags"]])
        if fl & 1:
            return states[: i + 2], int(info_raw(s)[0, IF["chapter_frames"]]), i + 1
        if fl & 2:
            return states[: i + 2], None, i + 1
    return states, None, len(actions)


def mutate(acts: np.ndarray, rng) -> tuple[np.ndarray, int]:
    L = len(acts)
    p = int(rng.integers(0, L))
    n = int(rng.integers(1, 5))
    kind = rng.integers(0, 6)
    a = acts.copy()
    if kind == 0:  # random action over a window
        a[p:p + n] = rng.integers(0, N_ACTIONS)
    elif kind == 1:  # delete frames
        a = np.concatenate([a[:p], a[p + n:]])
    elif kind == 2:  # duplicate a frame
        a = np.concatenate([a[:p], np.repeat(a[p:p + 1], n), a[p:]])
    elif kind == 3:  # extend previous input over the window
        if p > 0:
            a[p:p + n] = a[p - 1]
    elif kind == 4:  # toggle a button over the window
        b = rng.integers(0, 3)
        for i in range(p, min(L, p + n)):
            mx, my, j, d, g = decode_action(int(a[i]))
            if b == 0:
                j ^= 1
            elif b == 1:
                d ^= 1
            else:
                g ^= 1
            a[i] = encode_action(mx, my, j, d, g)
    else:  # change direction over the window
        mx, my = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        for i in range(p, min(L, p + n)):
            _, _, j, d, g = decode_action(int(a[i]))
            a[i] = encode_action(mx, my, j, d, g)
    return a, p


def evaluate(cands, starts, start_pos, limit):
    """Simulate candidates from their start states; return finish frames (inf if not finished)."""
    K = len(cands)
    s = starts.copy()
    res = np.full(K, np.inf)
    fin_pos = np.zeros(K, np.int64)
    alive = np.ones(K, bool)
    pos = start_pos.copy()
    while alive.any():
        idx = np.flatnonzero(alive)
        a = np.array([cands[i][pos[i]] if pos[i] < len(cands[i]) else cands[i][-1] for i in idx], np.int32)
        sub = s[idx]
        step_raw(sub, a, 1, CFG)
        s[idx] = sub
        pos[idx] += 1
        inf = info_raw(sub)
        fl = inf[:, IF["flags"]].astype(np.int64)
        fr = inf[:, IF["chapter_frames"]]
        fin = (fl & 1) == 1
        dead = (fl & 2) == 2
        res[idx[fin]] = fr[fin]
        fin_pos[idx[fin]] = pos[idx[fin]]
        stop = fin | dead | (fr >= limit) | (pos[idx] > np.array([len(cands[i]) for i in idx]) + 120)
        alive[idx[stop]] = False
    return res, fin_pos


def polish(actions, frameskip, seconds=600, batch=128, seed=0, log=None):
    rng = np.random.default_rng(seed)
    acts = np.repeat(np.asarray(actions, np.int32), frameskip)
    states, best, L = simulate_all(acts)
    if best is None:
        raise ValueError("input run does not finish the chapter")
    acts = acts[:L]
    t0 = time.time()
    hist = [(0.0, best)]
    it = 0
    while time.time() - t0 < seconds:
        it += 1
        cands, pos = [], []
        for _ in range(batch):
            c, p = mutate(acts, rng)
            cands.append(c)
            pos.append(p)
        pos = np.array(pos)
        res, fin_pos = evaluate(cands, states[pos], pos, best)
        k = int(np.argmin(res))
        if res[k] < best:
            best = int(res[k])
            c = cands[k]
            n_need = int(fin_pos[k])
            if n_need > len(c):  # finished on padded frames: make the padding explicit
                c = np.concatenate([c, np.repeat(c[-1:], n_need - len(c))])
            acts = c[:n_need]
            states, b2, L = simulate_all(acts)
            assert b2 == best, (b2, best)
            acts = acts[:L]
            hist.append((time.time() - t0, best))
            msg = f"[polish it {it}] {best} frames ({best * IGT_PER_FRAME:.3f}s IGT)"
            print(msg, flush=True)
            if log:
                log.write(json.dumps(dict(it=it, t=time.time() - t0, frames=best)) + "\n")
                log.flush()
    return acts.tolist(), best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", default="chapter1")
    ap.add_argument("--run", required=True, help="json with actions + frameskip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    load_world(a.chapter)
    d = json.load(open(a.run))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    log = open(a.out.replace(".json", "_log.jsonl"), "a")
    acts, best, hist = polish(d["actions"], d["frameskip"], a.seconds, a.batch, a.seed, log)
    json.dump(dict(actions=acts, frameskip=1, best_frames=best, best_seconds_igt=best * IGT_PER_FRAME,
                   source=a.run, history=hist), open(a.out, "w"))
    print(f"final {best} frames = {best * IGT_PER_FRAME:.3f}s IGT")


if __name__ == "__main__":
    main()
