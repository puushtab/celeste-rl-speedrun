"""ctypes bindings for the C simulator + world (level) loading.

The simulator keeps one global World per process.  Environment states are
plain bytes (``np.uint8[n, state_size]``) so they can be copied, archived and
restored freely (Go-Explore, search, backward curriculum).
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "csrc" / "sim.c"
BUILD_DIR = HERE / "_build"

# tile ids (must match sim.c)
T_EMPTY, T_SOLID, T_SPIKE_U, T_SPIKE_D, T_SPIKE_L, T_SPIKE_R, T_REFILL, T_SPRING, T_CRUMBLE, T_EXIT = range(10)
ST_NORMAL, ST_CLIMB, ST_DASH = 0, 1, 2

CHAR_TO_TILE = {
    ".": T_EMPTY, " ": T_EMPTY, "#": T_SOLID, "^": T_SPIKE_U, "v": T_SPIKE_D,
    "<": T_SPIKE_L, ">": T_SPIKE_R, "o": T_REFILL, "s": T_SPRING, "c": T_CRUMBLE,
    "E": T_EXIT, "P": T_EMPTY,
}

N_ACTIONS = 72


def decode_action(a: int):
    """-> (mx, my, jump, dash, grab); my = -1 is up."""
    return a % 3 - 1, (a // 3) % 3 - 1, (a // 9) % 2, (a // 18) % 2, (a // 36) % 2


def encode_action(mx=0, my=0, jump=0, dash=0, grab=0) -> int:
    return (mx + 1) + 3 * (my + 1) + 9 * jump + 18 * dash + 36 * grab


def _build_lib() -> Path:
    BUILD_DIR.mkdir(exist_ok=True)
    digest = hashlib.sha1(SRC.read_bytes()).hexdigest()[:12]
    out = BUILD_DIR / f"_sim_{digest}.so"
    if not out.exists():
        tmp = out.with_suffix(f".tmp{os.getpid()}.so")
        cmd = ["gcc", "-O2", "-fPIC", "-shared", "-fopenmp", "-ffp-contract=off", "-fno-fast-math",
               "-std=c11", "-o", str(tmp), str(SRC), "-lm"]
        subprocess.check_call(cmd)
        os.replace(tmp, out)
    return out


_LIB = None
_ACTIVE_WORLD = None


class RewardCfg(C.Structure):
    _fields_ = [
        ("prog_scale", C.c_float),
        ("time_penalty", C.c_float),
        ("room_bonus", C.c_float),
        ("finish_bonus", C.c_float),
        ("death_penalty", C.c_float),
        ("max_ep_frames", C.c_int),
        ("respawn_on_death", C.c_int),
    ]


def lib():
    global _LIB
    if _LIB is None:
        L = C.CDLL(str(_build_lib()))
        P = C.c_void_p
        L.sim_state_size.restype = C.c_int
        L.sim_obs_dim.restype = C.c_int
        L.sim_info_dim.restype = C.c_int
        L.sim_max_rooms.restype = C.c_int
        L.sim_max_ent.restype = C.c_int
        L.sim_max_groups.restype = C.c_int
        L.sim_set_world.argtypes = [C.c_int, P, P, P, P, P, P, P, P, P, P, P, C.c_int, C.c_int, C.c_int]
        L.sim_reset.argtypes = [P, C.c_int, P]
        L.sim_step.argtypes = [P, C.c_int, P, C.c_int, C.POINTER(RewardCfg), P, P, P, C.c_int]
        L.sim_frame.argtypes = [P, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        L.sim_obs.argtypes = [P, C.c_int, P, C.c_int]
        L.sim_info.argtypes = [P, C.c_int, P]
        L.sim_entities.argtypes = [P, P]
        L.sim_set_ep_frames.argtypes = [P, C.c_int, C.c_int]
        L.sim_distance_field.argtypes = [P, C.c_int, C.c_int, P]
        _LIB = L
    return _LIB


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(C.c_void_p)


# --------------------------------------------------------------------------
# Rooms / world
# --------------------------------------------------------------------------
@dataclass
class Room:
    name: str
    rows: list[str]
    w: int = 0
    h: int = 0
    tiles: np.ndarray = None
    groups: np.ndarray = None
    spawn: tuple[int, int] = (0, 0)
    ents: list = field(default_factory=list)  # (type, x0, y0, x1, y1, tx, ty)
    n_groups: int = 0
    dist: np.ndarray = None
    length: float = 0.0

    def parse(self):
        rows = [r.rstrip("\n") for r in self.rows]
        self.h = len(rows)
        self.w = max(len(r) for r in rows)
        rows = [r.ljust(self.w, ".") for r in rows]
        t = np.zeros((self.h, self.w), np.uint8)
        g = -np.ones((self.h, self.w), np.int8)
        spawn = None
        for ty, row in enumerate(rows):
            for tx, ch in enumerate(row):
                if ch not in CHAR_TO_TILE:
                    raise ValueError(f"room {self.name}: unknown tile {ch!r} at {tx},{ty}")
                t[ty, tx] = CHAR_TO_TILE[ch]
                if ch == "P":
                    spawn = (tx * 8 + 4, (ty + 1) * 8)
        if spawn is None:
            raise ValueError(f"room {self.name}: no spawn 'P'")
        # crumble groups: horizontal runs
        ng = 0
        for ty in range(self.h):
            tx = 0
            while tx < self.w:
                if t[ty, tx] == T_CRUMBLE:
                    s = tx
                    while tx < self.w and t[ty, tx] == T_CRUMBLE:
                        g[ty, tx] = ng
                        tx += 1
                    ng += 1
                else:
                    tx += 1
        ents = []
        for ty in range(self.h):
            for tx in range(self.w):
                if t[ty, tx] == T_REFILL:
                    cx, cy = tx * 8 + 4, ty * 8 + 4
                    ents.append((T_REFILL, cx - 8, cy - 8, cx + 8, cy + 8, tx, ty))
                elif t[ty, tx] == T_SPRING:
                    ents.append((T_SPRING, tx * 8 - 4, ty * 8 + 2, tx * 8 + 12, ty * 8 + 8, tx, ty))
        self.tiles, self.groups, self.spawn, self.ents, self.n_groups = t, g, spawn, ents, ng
        if not (t == T_EXIT).any():
            raise ValueError(f"room {self.name}: no exit 'E'")
        return self


class World:
    """All rooms of a chapter, uploaded to the C simulator."""

    def __init__(self, rooms: list[Room], transition_frames: int = 0, death_frames: int = 0,
                 freeze_counts: int = 0):
        L = lib()
        self.rooms = [r.parse() if r.tiles is None else r for r in rooms]
        if len(self.rooms) > L.sim_max_rooms():
            raise ValueError("too many rooms")
        tiles, groups, dists, info = [], [], [], []
        ent_t, ex0, ey0, ex1, ey1 = [], [], [], [], []
        toff = doff = eoff = 0
        for r in self.rooms:
            if len(r.ents) > L.sim_max_ent() or r.n_groups > L.sim_max_groups():
                raise ValueError(f"room {r.name}: too many entities")
            d = np.zeros((r.h * 8 + 1, r.w * 8), np.float32)
            tt = np.ascontiguousarray(r.tiles)
            L.sim_distance_field(_ptr(tt), r.w, r.h, _ptr(d))
            r.dist = d
            r.length = float(d[min(r.spawn[1], r.h * 8), r.spawn[0]])
            if r.length >= 1e5:
                raise ValueError(f"room {r.name}: exit unreachable from spawn in distance field")
            info += [r.w, r.h, r.spawn[0], r.spawn[1], toff, doff, eoff, len(r.ents), r.n_groups]
            tiles.append(r.tiles.ravel())
            groups.append(r.groups.ravel())
            dists.append(d.ravel())
            for e in r.ents:
                ent_t.append(e[0]); ex0.append(e[1]); ey0.append(e[2]); ex1.append(e[3]); ey1.append(e[4])
            toff += r.w * r.h
            doff += d.size
            eoff += len(r.ents)
        lengths = np.array([r.length for r in self.rooms], np.float32)
        suffix = np.zeros_like(lengths)
        for i in range(len(lengths) - 2, -1, -1):
            suffix[i] = suffix[i + 1] + lengths[i + 1]
        self.lengths, self.suffix = lengths, suffix
        self._keep = dict(
            info=np.array(info, np.int32), len=lengths, suf=suffix,
            tiles=np.concatenate(tiles).astype(np.uint8), groups=np.concatenate(groups).astype(np.int8),
            dist=np.concatenate(dists).astype(np.float32),
            et=np.array(ent_t + [0], np.int32), ex0=np.array(ex0 + [0], np.int32), ey0=np.array(ey0 + [0], np.int32),
            ex1=np.array(ex1 + [0], np.int32), ey1=np.array(ey1 + [0], np.int32),
        )
        k = self._keep
        L.sim_set_world(len(self.rooms), _ptr(k["info"]), _ptr(k["len"]), _ptr(k["suf"]), _ptr(k["tiles"]),
                        _ptr(k["groups"]), _ptr(k["dist"]), _ptr(k["et"]), _ptr(k["ex0"]), _ptr(k["ey0"]),
                        _ptr(k["ex1"]), _ptr(k["ey1"]), int(transition_frames), int(death_frames),
                        int(freeze_counts))
        self.transition_frames = transition_frames
        self.death_frames = death_frames
        global _ACTIVE_WORLD
        _ACTIVE_WORLD = self  # the C side points into our arrays: keep them alive
        self.total_length = float(lengths.sum())

    @property
    def n_rooms(self):
        return len(self.rooms)


# --------------------------------------------------------------------------
# Batched states
# --------------------------------------------------------------------------
STATE_SIZE = None
OBS_DIM = None
INFO_DIM = None
MAX_ENT = None
MAX_GROUPS = None
MAX_ROOMS = None


def _init_dims():
    global STATE_SIZE, OBS_DIM, INFO_DIM, MAX_ENT, MAX_GROUPS, MAX_ROOMS
    L = lib()
    STATE_SIZE = L.sim_state_size()
    OBS_DIM = L.sim_obs_dim()
    INFO_DIM = L.sim_info_dim()
    MAX_ENT = L.sim_max_ent()
    MAX_GROUPS = L.sim_max_groups()
    MAX_ROOMS = L.sim_max_rooms()


_init_dims()

INFO_FIELDS = ["room", "x", "y", "vx", "vy", "dashes", "state", "stamina", "chapter_frames", "room_frames",
               "ep_frames", "deaths", "rooms_cleared", "flags", "last_dist", "facing_duck"]
IF = {k: i for i, k in enumerate(INFO_FIELDS)}


class Batch:
    """A batch of simulator states with stepping/observation helpers."""

    def __init__(self, n: int, nthreads: int = 0):
        self.n = n
        self.states = np.zeros((n, STATE_SIZE), np.uint8)
        self.nthreads = nthreads
        self._rew = np.zeros(n, np.float32)
        self._done = np.zeros(n, np.uint8)
        self._trunc = np.zeros(n, np.uint8)
        self._obs = np.zeros((n, OBS_DIM), np.float32)
        self._info = np.zeros((n, INFO_DIM), np.float32)

    def reset(self, rooms=None, idx=None):
        L = lib()
        if idx is None:
            r = np.zeros(self.n, np.int32) if rooms is None else np.ascontiguousarray(rooms, np.int32)
            L.sim_reset(_ptr(self.states), self.n, _ptr(r))
        else:
            idx = np.asarray(idx)
            sub = np.zeros((len(idx), STATE_SIZE), np.uint8)
            r = np.zeros(len(idx), np.int32) if rooms is None else np.ascontiguousarray(rooms, np.int32)
            L.sim_reset(_ptr(sub), len(idx), _ptr(r))
            self.states[idx] = sub

    def step(self, actions: np.ndarray, frameskip: int, cfg: RewardCfg):
        a = np.ascontiguousarray(actions, np.int32)
        lib().sim_step(_ptr(self.states), self.n, _ptr(a), frameskip, C.byref(cfg), _ptr(self._rew),
                       _ptr(self._done), _ptr(self._trunc), self.nthreads)
        return self._rew.copy(), self._done.astype(bool), self._trunc.astype(bool)

    def obs(self) -> np.ndarray:
        lib().sim_obs(_ptr(self.states), self.n, _ptr(self._obs), self.nthreads)
        return self._obs

    def info(self) -> np.ndarray:
        lib().sim_info(_ptr(self.states), self.n, _ptr(self._info))
        return self._info.copy()

    def frame(self, i: int, mx=0, my=0, jump=0, dash=0, grab=0):
        row = self.states[i]
        lib().sim_frame(row.ctypes.data_as(C.c_void_p), mx, my, jump, dash, grab)

    def entities(self, i: int) -> np.ndarray:
        out = np.zeros(MAX_ENT + MAX_GROUPS, np.float32)
        lib().sim_entities(self.states[i].ctypes.data_as(C.c_void_p), _ptr(out))
        return out

    def set_ep_frames(self, idx, v=0):
        for i in np.atleast_1d(idx):
            lib().sim_set_ep_frames(self.states[i].ctypes.data_as(C.c_void_p), 1, int(v))


def make_cfg(prog_scale=0.0125, time_penalty=0.01, room_bonus=1.0, finish_bonus=5.0, death_penalty=2.0,
             max_ep_frames=0, respawn_on_death=0) -> RewardCfg:
    return RewardCfg(prog_scale, time_penalty, room_bonus, finish_bonus, death_penalty, max_ep_frames,
                     respawn_on_death)


# --------------------------------------------------------------------------
# Raw helpers on arbitrary state arrays (used by search / Go-Explore)
# --------------------------------------------------------------------------
def step_raw(states: np.ndarray, actions: np.ndarray, frameskip: int, cfg: RewardCfg, nthreads: int = 0):
    n = len(states)
    a = np.ascontiguousarray(actions, np.int32)
    rew = np.zeros(n, np.float32)
    done = np.zeros(n, np.uint8)
    trunc = np.zeros(n, np.uint8)
    lib().sim_step(_ptr(states), n, _ptr(a), frameskip, C.byref(cfg), _ptr(rew), _ptr(done), _ptr(trunc), nthreads)
    return rew, done.astype(bool), trunc.astype(bool)


def info_raw(states: np.ndarray) -> np.ndarray:
    out = np.zeros((len(states), INFO_DIM), np.float32)
    lib().sim_info(_ptr(states), len(states), _ptr(out))
    return out


def obs_raw(states: np.ndarray, nthreads: int = 0) -> np.ndarray:
    out = np.zeros((len(states), OBS_DIM), np.float32)
    lib().sim_obs(_ptr(states), len(states), _ptr(out), nthreads)
    return out


def reset_raw(n: int, rooms=None) -> np.ndarray:
    s = np.zeros((n, STATE_SIZE), np.uint8)
    r = np.zeros(n, np.int32) if rooms is None else np.ascontiguousarray(np.broadcast_to(rooms, (n,)), np.int32)
    lib().sim_reset(_ptr(s), n, _ptr(r))
    return s
