"""Gymnasium env on the real game, mirroring celeste_rl.gym_env.CelesteSimEnv where it can.

    env = CelesteRealEnv(room="1")          # Forsaken City, room "1"; ends on leaving the room

* Actions: the same Discrete(72) held-button set as the simulator.
* reward_mode="time": -(frames elapsed) / frameskip per step, so the return is minus the
  clear time in steps.  reward_mode="shaped" adds Phi(next) - Phi(now), with Phi = -(geodesic
  distance to the room's exit) / (dash distance per step), as in the simulator env.
* Death is not terminal: the game respawns the player (about 1.5 s, charged to the reward) and
  the clock keeps running.
* The episode ends when the player enters another room, or the chapter is completed.
* Observation: 14 player numbers + a 15x11 tile window with 2 channels (solid, spikes).
  In the solid channel 1 is a wall and 0.5 a solid that can be got through (dash block, crumble
  platform, falling or moving block); fake walls are 0, like free cells.

Limits: the spikes are read once per room, and the solid cells are read again only when a block
breaks, crumbles, starts to fall or comes back (the mod's `breakables` count changes), so moving
blocks (zip movers) are seen where they were at that time; every episode starts from the room's
spawn point.
"""
from __future__ import annotations

import heapq

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .bridge import DEFAULT_PORT, Bridge, action_to_mask

N_ACTIONS = 72
WIN_W, WIN_H = 15, 11
N_SCALARS = 14
OBS_DIM = N_SCALARS + 2 * WIN_W * WIN_H
IGT_PER_FRAME = 0.017


# Cell kinds reported by the bridge (mod 0.2+), see Grid() in RLBridgeModule.cs.
WALL_KINDS = "#E"          # never passable
FREE_KINDS = ".WJ"         # free, fake wall, jump-through ledge
# Solids the player can get through or that get out of the way, with the extra cost (in px)
# of crossing one of their cells: dash blocks break on a dash, crumble platforms crumble,
# falling blocks fall, moving blocks move, dream blocks are dashed through.
PASS_COST = {"D": 8.0, "C": 16.0, "F": 16.0, "M": 24.0, "R": 4.0}


class RoomMap:
    """Static view of one room: solid cells, spike cells, geodesic distance to the exits.

    `solid` is what blocks the player at load time (as the observation sees it).  `kind` says
    what each cell is; the distance to the exits goes through fake walls, and through breakable,
    falling and moving solids at an extra cost, so the search is pulled towards hidden shortcuts
    instead of treating them as walls.  `passable=False` restores the old all-solids-are-walls map.
    """

    def __init__(self, bridge: Bridge, rooms: list[dict], exclude: set[str], passable: bool = True):
        g = bridge.grid()
        self.name = g["room"]
        self.x0, self.y0, self.pw, self.ph = g["bounds"]
        self.solid = np.array([[c == "#" for c in row] for row in g["rows"]], dtype=bool)
        self.h, self.w = self.solid.shape
        self.breakables = bridge.state().get("breakables")   # block count `solid` was read at
        if "kinds" in g:
            self.kind = np.array([list(row) for row in g["kinds"]], dtype="<U1")
        else:   # old mod: every solid is a wall
            self.kind = np.where(self.solid, "#", ".")
        # cost of entering each cell; inf = wall
        self.cost = np.full(self.solid.shape, np.inf, dtype=np.float32)
        if passable:
            self.cost[np.isin(self.kind, list(FREE_KINDS)) & ~self.solid] = 8.0
            for k, extra in PASS_COST.items():
                self.cost[self.kind == k] = 8.0 + extra
            # an entity solid that is switched off right now (cassette blocks): passable, at a cost
            self.cost[(self.kind == "E") & ~self.solid] = 8.0 + 16.0
        else:
            self.cost[~self.solid] = 8.0
        self.hazard = np.zeros_like(self.solid)
        for e in bridge.entities():
            if "Spikes" in e["type"]:
                cx0 = int((e["x"] - self.x0) // 8)
                cy0 = int((e["y"] - self.y0) // 8)
                cx1 = int((e["x"] + max(e["w"], 1) - 1 - self.x0) // 8)
                cy1 = int((e["y"] + max(e["h"], 1) - 1 - self.y0) // 8)
                self.hazard[max(cy0, 0):cy1 + 1, max(cx0, 0):cx1 + 1] = True
        self.dist = self._geodesic(rooms, exclude)
        finite = self.dist[np.isfinite(self.dist)]
        self.max_dist = float(finite.max()) if finite.size else 1.0

    def _exit_cells(self, rooms, exclude):
        """Free border cells that touch another room (rooms can sit up to 8 px apart)."""
        cells = []
        x0, y0, x1, y1 = self.x0, self.y0, self.x0 + self.pw, self.y0 + self.ph
        gap = 8
        for r in rooms:
            if r["name"] == self.name or r["name"] in exclude:
                continue
            rx, ry, rw, rh = r["bounds"]
            ox0, ox1 = max(x0, rx), min(x1, rx + rw)   # horizontal overlap
            oy0, oy1 = max(y0, ry), min(y1, ry + rh)   # vertical overlap
            cols = range((ox0 - x0) // 8, min(self.w, (ox1 - x0 + 7) // 8))
            rws = range((oy0 - y0) // 8, min(self.h, (oy1 - y0 + 7) // 8))
            if 0 <= rx - x1 <= gap and oy1 > oy0:            # neighbour on the right
                cells += [(self.w - 1, cy) for cy in rws]
            elif 0 <= x0 - (rx + rw) <= gap and oy1 > oy0:   # on the left
                cells += [(0, cy) for cy in rws]
            elif 0 <= y0 - (ry + rh) <= gap and ox1 > ox0:   # above
                cells += [(cx, 0) for cx in cols]
            elif 0 <= ry - y1 <= gap and ox1 > ox0:          # below
                cells += [(cx, self.h - 1) for cx in cols]
        return [(cx, cy) for cx, cy in cells if np.isfinite(self.cost[cy, cx])]

    def _geodesic(self, rooms, exclude):
        """Dijkstra from the exit cells; stepping into a cell costs self.cost of that cell."""
        dist = np.full(self.solid.shape, np.inf, dtype=np.float32)
        q = []
        for cx, cy in self._exit_cells(rooms, exclude):
            dist[cy, cx] = 0.0
            q.append((0.0, cx, cy))
        heapq.heapify(q)
        while q:
            d0, cx, cy = heapq.heappop(q)
            if d0 > dist[cy, cx]:
                continue
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if 0 <= nx < self.w and 0 <= ny < self.h:
                    d = d0 + float(self.cost[ny, nx])   # inf for walls
                    if d < dist[ny, nx]:
                        dist[ny, nx] = d
                        heapq.heappush(q, (d, nx, ny))
        return dist

    def refresh(self, bridge: Bridge, breakables=None):
        """Read the solid cells again (a block broke, crumbled, fell or came back). The kinds
        and the distances stay as they were at load, so the shaping potential does not jump."""
        g = bridge.grid()
        if g["room"] == self.name:
            self.solid = np.array([[c == "#" for c in row] for row in g["rows"]], dtype=bool)
            self.breakables = breakables

    def summary(self) -> dict:
        """How many cells of each kind the room has, e.g. {'D': 12, 'W': 6}."""
        ks, ns = np.unique(self.kind, return_counts=True)
        return {str(k): int(n) for k, n in zip(ks, ns) if k not in ".#"}

    def cell(self, x, y):
        cx = int(np.clip((x - self.x0) // 8, 0, self.w - 1))
        cy = int(np.clip((y - 6 - self.y0) // 8, 0, self.h - 1))   # y is the feet; use the body
        return cx, cy

    def distance(self, x, y):
        cx, cy = self.cell(x, y)
        d = self.dist[cy, cx]
        if not np.isfinite(d):   # inside a wall cell (clipping) or sealed pocket: nearest finite
            ys, xs = np.nonzero(np.isfinite(self.dist))
            if xs.size == 0:
                return 0.0
            k = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
            d = self.dist[ys[k], xs[k]]
        return float(d)

    def window(self, x, y):
        cx, cy = self.cell(x, y)
        out = np.zeros((2, WIN_H, WIN_W), dtype=np.float32)
        for j in range(WIN_H):
            for i in range(WIN_W):
                gx, gy = cx + i - WIN_W // 2, cy + j - WIN_H // 2
                if 0 <= gx < self.w and 0 <= gy < self.h:
                    if self.solid[gy, gx]:   # 1 = wall, 0.5 = solid that breaks, falls or moves
                        out[0, j, i] = 0.5 if self.kind[gy, gx] in PASS_COST else 1.0
                    out[1, j, i] = self.hazard[gy, gx]
        return out


class CelesteRealEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, room: str | None = "1", area: int = 1, reward_mode: str = "shaped",
                 frameskip: int = 2, max_steps: int | None = None, host: str = "127.0.0.1",
                 port: int = DEFAULT_PORT, draw_every: int = 1, full_reset: bool = False,
                 realtime: bool = False):
        assert reward_mode in ("time", "shaped")
        self.room, self.area = room, area
        self.reward_mode = reward_mode
        self.frameskip = frameskip
        self.max_steps = max_steps if max_steps is not None else 1200 // frameskip
        self.full_reset = full_reset
        self.realtime = realtime   # normal speed, every frame drawn, for watching
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.bridge = Bridge(host, port)
        self.bridge.set_draw_every(1 if realtime else draw_every)
        self.bridge.set_paced(realtime)
        self.phi_scale = 1.0 / (4.0 * frameskip)   # a dash moves about 4 px per frame
        self._maps: dict[str, RoomMap] = {}
        self._rooms = None
        self.map: RoomMap | None = None

    # ---- helpers ------------------------------------------------------------
    def _load_map(self, s):
        name = s["room"]
        if name not in self._maps:
            if self._rooms is None:
                self._rooms = self.bridge.rooms()
            self._maps[name] = RoomMap(self.bridge, self._rooms, exclude=set())
        self.map = self._maps[name]
        self._sync_map(s)

    def _sync_map(self, s):
        """Keep the solid cells in step with the room's breakable blocks."""
        n = s.get("breakables")
        if n is not None and n != self.map.breakables and s.get("room") == self.map.name:
            self.map.refresh(self.bridge, n)

    def _phi(self, s):
        p = s["player"]
        return -self.map.distance(p["x"], p["y"]) * self.phi_scale

    def _obs(self, s):
        p, m = s["player"], self.map
        d = m.distance(p["x"], p["y"])
        cx, cy = m.cell(p["x"], p["y"])

        def dd(nx, ny):
            if 0 <= nx < m.w and 0 <= ny < m.h and np.isfinite(m.dist[ny, nx]):
                return m.dist[ny, nx]
            return d
        scal = np.array([
            (p["x"] - m.x0) / 320.0, (p["y"] - m.y0) / 184.0,
            (p["x"] % 8) / 8.0, (p["y"] % 8) / 8.0,
            p["vx"] / 240.0, p["vy"] / 240.0,
            float(p["dashes"]), p["stamina"] / 110.0,
            float(p["on_ground"]), float(p["facing"]), p["state"] / 10.0,
            d / max(m.max_dist, 1.0),
            (dd(cx - 1, cy) - dd(cx + 1, cy)) / 16.0, (dd(cx, cy - 1) - dd(cx, cy + 1)) / 16.0,
        ], dtype=np.float32)
        return np.concatenate([scal, m.window(p["x"], p["y"]).ravel()])

    # ---- gym API ------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = self.bridge.reset(self.area, self.room, full=self.full_reset)
        self.start_room = s["room"]
        self._load_map(s)
        self.t = 0
        self.frames0 = s["frames"]
        self.deaths = 0
        self._last_phi = self._phi(s)
        self._s = s
        return self._obs(s), {"room": s["room"]}

    def step(self, action):
        f0 = self._s["frames"]
        s = self.bridge.step(action_to_mask(int(action)), self.frameskip)
        died = bool(s.get("died"))
        cleared = s.get("room") != self.start_room or bool(s.get("completed"))
        if died and not cleared:
            # play the death and respawn out; its frames are charged to this step
            self.deaths += 1
            s = self.bridge.reset(self.area, self.start_room)
        if not cleared:
            self._sync_map(s)
        self.t += 1
        elapsed = s["frames"] - f0
        reward = -elapsed / self.frameskip
        if self.reward_mode == "shaped":
            phi = 0.0 if cleared else self._phi(s)
            reward += phi - self._last_phi
            self._last_phi = phi
        self._s = s
        total = s["frames"] - self.frames0
        info = {"room": s.get("room"), "died": died, "deaths": self.deaths,
                "clear_time": total if cleared else None, "igt": total * IGT_PER_FRAME}
        obs = self._obs(s) if (not cleared and "player" in s) else np.zeros(OBS_DIM, np.float32)
        return obs, float(reward), cleared, (not cleared and self.t >= self.max_steps), info

    def close(self):
        try:
            self.bridge.set_paced(False)
        except Exception:
            pass
        self.bridge.close()
