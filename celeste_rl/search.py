"""Beam search 'TAS solver' over the simulator (planning baseline).

Breadth-first in time: every depth = `frameskip` frames, all beam states are
expanded with every action, deduplicated on a coarse state key, and the best
`beam` states (least remaining distance, bonus for an available dash) survive.
The first depth at which a state leaves the room gives the room time.
"""
from __future__ import annotations

import numpy as np

from .sim import IF, N_ACTIONS, info_raw, make_cfg, step_raw

DEFAULT_ACTIONS = np.arange(N_ACTIONS, dtype=np.int32)


def state_key(info: np.ndarray, vq: float = 20.0) -> np.ndarray:
    room = info[:, IF["room"]].astype(np.int64)
    x = info[:, IF["x"]].astype(np.int64)
    y = info[:, IF["y"]].astype(np.int64)
    vx = np.round(info[:, IF["vx"]] / vq).astype(np.int64) + 64
    vy = np.round(info[:, IF["vy"]] / vq).astype(np.int64) + 64
    d = info[:, IF["dashes"]].astype(np.int64)
    st = info[:, IF["state"]].astype(np.int64)
    return ((((((room * 1024 + x) * 1024 + y + 64) * 128 + vx) * 128 + vy) * 2 + d) * 4 + st)


def beam_search(start: np.ndarray, beam: int = 1000, frameskip: int = 2, max_depth: int = 600,
                actions: np.ndarray = DEFAULT_ACTIONS, dash_bonus: float = 12.0, stop_room: int | None = None,
                verbose: bool = False, nthreads: int = 0):
    """start: (S,) uint8 state. Returns dict(success, frames, actions, final_state, depth).

    Success = the state leaves its starting room (or finishes the chapter), or reaches `stop_room`.
    """
    cfg = make_cfg(max_ep_frames=0, respawn_on_death=0)
    s0 = start[None].copy()
    room0 = int(info_raw(s0)[0, IF["room"]])
    target_room = room0 + 1 if stop_room is None else stop_room
    states = s0
    parents: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    A = len(actions)
    for depth in range(max_depth):
        n = len(states)
        cand = np.repeat(states, A, axis=0)
        ca = np.tile(actions, n).astype(np.int32)
        par = np.repeat(np.arange(n), A)
        _, done, _ = step_raw(cand, ca, frameskip, cfg, nthreads)
        info = info_raw(cand)
        flags = info[:, IF["flags"]].astype(np.int64)
        finished = (flags & 1) == 1
        dead = (flags & 2) == 2
        success = finished | (info[:, IF["room"]] >= target_room)
        if success.any():
            idx = np.flatnonzero(success)
            # prefer most progress inside the new room (least remaining distance)
            best = idx[np.argmin(info[idx, IF["last_dist"]])]
            parents.append(par)
            acts.append(ca)
            seq = []
            k = best
            for dpt in range(len(parents) - 1, -1, -1):
                seq.append(int(acts[dpt][k]))
                k = int(parents[dpt][k])
            seq.reverse()
            return dict(success=True, depth=depth + 1, frames=int(info[best, IF["chapter_frames"]]),
                        actions=seq, final_state=cand[best].copy(), frameskip=frameskip)
        alive = ~dead & ~done
        if not alive.any():
            return dict(success=False, depth=depth + 1, frames=None, actions=None, final_state=None,
                        frameskip=frameskip)
        idx = np.flatnonzero(alive)
        score = -info[idx, IF["last_dist"]] + dash_bonus * info[idx, IF["dashes"]]
        keys = state_key(info[idx])
        order = np.argsort(-score, kind="stable")
        _, first = np.unique(keys[order], return_index=True)
        keep = order[np.sort(first)]
        keep = keep[np.argsort(-score[keep], kind="stable")][:beam]
        sel = idx[keep]
        states = cand[sel]
        parents.append(par[sel])
        acts.append(ca[sel])
        if verbose and depth % 20 == 0:
            print(f"depth {depth} beam {len(states)} best_dist {-score[keep[0]]:.1f}")
    return dict(success=False, depth=max_depth, frames=None, actions=None, final_state=None, frameskip=frameskip)


def replay(start: np.ndarray, actions, frameskip: int, cfg=None):
    """Replay an action sequence from a state; returns list of states after each step."""
    cfg = cfg or make_cfg()
    s = start[None].copy()
    out = [s[0].copy()]
    for a in actions:
        step_raw(s, np.array([a], np.int32), frameskip, cfg)
        out.append(s[0].copy())
    return out
