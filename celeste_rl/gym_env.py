"""Gymnasium wrapper of the simulator, API-compatible with the bench notebook's MockRoom.

    env = CelesteSimEnv(room=3, reward_mode="shaped")     # one room, starts at its spawn
    env = CelesteSimEnv(room=None)                         # whole chapter from room 1

Conventions (same as notebooks/algo_bench.ipynb):
* reward_mode="time": -1 per decision step, measured in in-game frames: the reward of a
  step is -(in-game frames elapsed) / frameskip.  Freeze frames are free and deaths (~2 s
  respawn) cost what they cost in the game.  Room transitions (40 f) are charged in chapter
  mode; in single-room mode the transition into the next room is not charged, and
  info["clear_time"] excludes it.  Either way the episode return is minus the clear time
  in steps of `frameskip` frames.
* reward_mode="shaped": the time reward plus Phi(next) - Phi(now) with
  Phi = -(geodesic distance to the exit) / (dash distance per step): potential-based for the
  undiscounted return; with a discount gamma, strict policy invariance would need gamma * Phi(next).
* Death respawns at the room spawn while the clock keeps running (not terminal).
* The episode ends at the exit of the room (single-room mode) or of the chapter.
* get_state() / set_state(state): exact savestates (716 bytes), the primitive that
  Speedrun Tool gives in the real game.
* info["clear_time"]: in-game frames to clear (None if not cleared); info["igt"]: seconds.

Only one World can be active per process (the C simulator keeps it globally).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .chapter import IGT_PER_FRAME, load_world
from .sim import IF, N_ACTIONS, OBS_DIM, Batch, make_cfg

_WORLDS = {}


def _world(chapter):
    if chapter not in _WORLDS:
        _WORLDS.clear()
        _WORLDS[chapter] = load_world(chapter)
    return _WORLDS[chapter]


class CelesteSimEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, room: int | None = 0, chapter: str = "chapter1", reward_mode: str = "time",
                 frameskip: int = 4, max_steps: int | None = None, render_mode: str | None = None):
        assert reward_mode in ("time", "shaped")
        self.world = _world(chapter)
        self.chapter = chapter
        self.room = room
        self.reward_mode = reward_mode
        self.frameskip = frameskip
        if max_steps is None:
            max_steps = (600 if room is not None else 60 * 120) // frameskip
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.batch = Batch(1)
        self.cfg = make_cfg(respawn_on_death=1, max_ep_frames=0, prog_scale=0.0, time_penalty=0.0,
                            room_bonus=0.0, finish_bonus=0.0, death_penalty=0.0)
        self._renderer = None
        self.phi_scale = 1.0 / (4.0 * frameskip)  # dash moves ~4 px per frame

    # ---- savestates -------------------------------------------------------
    def get_state(self):
        return (self.batch.states[0].copy(), self.t)

    def set_state(self, state):
        """Restore a savestate. The clock (clear_time) and the shaping potential restart from it."""
        s, self.t = state
        self.batch.states[0] = s
        self.batch.set_ep_frames([0], 0)
        inf = self.batch.info()[0]
        self.start_frames = int(inf[IF["chapter_frames"]])
        self._phi = self._potential(inf, False)
        return self.batch.obs()[0].copy()

    # ---- gym API ------------------------------------------------------------
    def _info(self, inf, cleared):
        frames = int(inf[IF["chapter_frames"]]) - self.start_frames
        return dict(clear_time=(frames if cleared else None), igt=(frames * IGT_PER_FRAME if cleared else None),
                    room=int(inf[IF["room"]]), x=float(inf[IF["x"]]), y=float(inf[IF["y"]]),
                    deaths=int(inf[IF["deaths"]]), frames=frames)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.batch.reset(rooms=np.array([self.room or 0], np.int32))
        self.t = 0
        inf = self.batch.info()[0]
        self.start_frames = int(inf[IF["chapter_frames"]])
        self.start_room = int(inf[IF["room"]])
        self._phi = self._potential(inf, False)
        return self.batch.obs()[0].copy(), self._info(inf, False)

    def _potential(self, inf, cleared):
        if cleared:
            return 0.0
        dist = float(inf[IF["last_dist"]])
        if self.room is not None:  # remaining distance inside this room only
            dist -= float(self.world.suffix[self.start_room])
        return -dist * self.phi_scale

    def step(self, action):
        before = int(self.batch.info()[0, IF["chapter_frames"]])
        self.batch.step(np.array([int(action)], np.int32), self.frameskip, self.cfg)
        self.t += 1
        inf = self.batch.info()[0]
        elapsed = int(inf[IF["chapter_frames"]]) - before
        reward = -elapsed / self.frameskip
        flags = int(inf[IF["flags"]])
        if self.room is not None:
            cleared = int(inf[IF["room"]]) > self.start_room or bool(flags & 1)
            if cleared and int(inf[IF["room"]]) > self.start_room:
                # don't charge the transition into the next room to this room's time
                reward += self.world.transition_frames / self.frameskip
        else:
            cleared = bool(flags & 1)
        if self.reward_mode == "shaped":
            phi = self._potential(inf, cleared)
            reward += phi - self._phi
            self._phi = phi
        truncated = (not cleared) and self.t >= self.max_steps
        info = self._info(inf, cleared)
        if cleared and self.room is not None:
            info["clear_time"] -= self.world.transition_frames if int(inf[IF["room"]]) > self.start_room else 0
            info["igt"] = info["clear_time"] * IGT_PER_FRAME
        return self.batch.obs()[0].copy(), float(reward), bool(cleared), bool(truncated), info

    def render(self):
        from .render import Renderer
        if self._renderer is None:
            self._renderer = Renderer(self.world, scale=2)
        return self._renderer.frame(self.batch, 0)


def register():
    if "CelesteSim-v0" not in gym.registry:
        gym.register("CelesteSim-v0", entry_point="celeste_rl.gym_env:CelesteSimEnv")
