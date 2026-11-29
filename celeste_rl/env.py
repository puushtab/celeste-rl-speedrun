"""Vectorised RL environment over a whole chapter.

Episodes start in a room chosen by a curriculum (rooms the agent fails more
often are sampled more), from either the room's spawn (at rest) or a recorded
*arrival state* (the exact state with which some earlier episode entered that
room, so momentum carried across rooms is part of the training distribution).
An episode continues through later rooms until death, chapter completion or
the frame limit (truncation -> bootstrap with the value of the final obs).
"""
from __future__ import annotations

import numpy as np

from .sim import IF, OBS_DIM, STATE_SIZE, Batch, World, make_cfg, obs_raw, reset_raw


class StartSampler:
    def __init__(self, world: World, arrival_prob: float = 0.5, arrival_cap: int = 512,
                 room_weights: str = "fail", fixed_room: int | None = None, seed: int = 0,
                 extra_starts: dict | None = None, extra_prob: float = 0.0):
        self.world = world
        self.nr = world.n_rooms
        self.rng = np.random.default_rng(seed)
        self.arrival_prob = arrival_prob
        self.cap = arrival_cap
        self.arrivals = [np.zeros((0, STATE_SIZE), np.uint8) for _ in range(self.nr)]
        self.arr_ptr = [0] * self.nr
        self.room_weights = room_weights
        self.fixed_room = fixed_room
        # per-room pass rate EMA (episode started in room r and left it alive)
        self.pass_rate = np.zeros(self.nr)
        self.spawn_states = reset_raw(self.nr, np.arange(self.nr))
        self.extra_starts = extra_starts or {}
        self.extra_prob = extra_prob

    def add_arrivals(self, states: np.ndarray, rooms: np.ndarray):
        for s, r in zip(states, rooms):
            r = int(r)
            if r <= 0 or r >= self.nr:
                continue
            a = self.arrivals[r]
            if len(a) < self.cap:
                self.arrivals[r] = np.concatenate([a, s[None]])
            else:
                a[self.arr_ptr[r] % self.cap] = s
                self.arr_ptr[r] += 1

    def update_pass(self, room: int, passed: bool, alpha=0.02):
        self.pass_rate[room] += alpha * (float(passed) - self.pass_rate[room])

    def room_probs(self):
        if self.room_weights == "uniform":
            p = np.ones(self.nr)
        else:
            p = (1.0 - self.pass_rate) + 0.15
        return p / p.sum()

    def sample(self, k: int) -> np.ndarray:
        if self.fixed_room is not None:
            rooms = np.full(k, self.fixed_room)
        else:
            rooms = self.rng.choice(self.nr, size=k, p=self.room_probs())
        out = self.spawn_states[rooms].copy()
        for i, r in enumerate(rooms):
            u = self.rng.random()
            ex = self.extra_starts.get(int(r))
            if ex is not None and len(ex) and u < self.extra_prob:
                out[i] = ex[self.rng.integers(len(ex))]
            elif len(self.arrivals[r]) and self.rng.random() < self.arrival_prob:
                out[i] = self.arrivals[r][self.rng.integers(len(self.arrivals[r]))]
        return out


class VecEnv:
    def __init__(self, world: World, n_envs: int, frameskip: int = 2, max_ep_frames: int = 900,
                 cfg_kwargs: dict | None = None, sampler: StartSampler | None = None, nthreads: int = 4,
                 seed: int = 0, count_bonus: float = 0.0):
        self.world = world
        self.n = n_envs
        self.frameskip = frameskip
        kw = dict(max_ep_frames=max_ep_frames)
        kw.update(cfg_kwargs or {})
        self.cfg = make_cfg(**kw)
        self.batch = Batch(n_envs, nthreads)
        self.sampler = sampler or StartSampler(world, seed=seed)
        self.obs_dim = OBS_DIM
        self.n_actions = 72
        self.start_room = np.zeros(n_envs, np.int64)
        self.prev_room = np.zeros(n_envs, np.int64)
        # count-based exploration bonus (Tang et al. 2017): beta / sqrt(N(cell)), hashed cell counts
        self.count_bonus = count_bonus
        self.counts = np.zeros(1 << 22, np.int64) if count_bonus > 0 else None

    def _restart(self, idx):
        if len(idx) == 0:
            return
        st = self.sampler.sample(len(idx))
        self.batch.states[idx] = st
        self.batch.set_ep_frames(idx, 0)
        r = self.batch.info()[idx, IF["room"]].astype(np.int64)
        self.start_room[idx] = r
        self.prev_room[idx] = r

    def reset(self):
        self._restart(np.arange(self.n))
        return self.batch.obs().copy()

    def step(self, actions):
        rew, done, trunc = self.batch.step(actions, self.frameskip, self.cfg)
        info = self.batch.info()
        room = info[:, IF["room"]].astype(np.int64)
        if self.counts is not None:
            key = ((room * 4096 + (info[:, IF["x"]] // 8).astype(np.int64)) * 4096
                   + (info[:, IF["y"]] // 8).astype(np.int64)) * 2 + info[:, IF["dashes"]].astype(np.int64)
            h = (key * 2654435761) % len(self.counts)
            np.add.at(self.counts, h, 1)
            rew = rew + (self.count_bonus / np.sqrt(self.counts[h])).astype(np.float32) * (~done)
        # record arrival states (entered a new room this step, still alive)
        entered = (room != self.prev_room) & ~done
        if entered.any():
            ix = np.flatnonzero(entered)
            self.sampler.add_arrivals(self.batch.states[ix], room[ix])
        self.prev_room = room
        ended = done | trunc
        stats = []
        final_obs = None
        if ended.any():
            ix = np.flatnonzero(ended)
            if trunc.any():
                final_obs = obs_raw(self.batch.states[np.flatnonzero(trunc)])
            for i in ix:
                flags = int(info[i, IF["flags"]])
                cleared = int(room[i] - self.start_room[i]) + int(bool(flags & 1))
                s = dict(start_room=int(self.start_room[i]), end_room=int(room[i]), finished=bool(flags & 1),
                         died=bool(flags & 2), rooms_cleared=cleared,
                         frames=int(info[i, IF["ep_frames"]]), chapter_frames=int(info[i, IF["chapter_frames"]]))
                stats.append(s)
                self.sampler.update_pass(s["start_room"], s["rooms_cleared"] > 0)
            self._restart(ix)
        obs = self.batch.obs().copy()
        return obs, rew, done, trunc, final_obs, stats
