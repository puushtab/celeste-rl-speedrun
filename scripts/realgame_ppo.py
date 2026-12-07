"""PPO on the real game, trained on a demonstration: the best chapter run found by the search.

    python scripts/realgame_ppo.py --ports 32290,32291,... --demo best.json --out runs/ppo --hours 10

This is Go-Explore's second phase (robustification: Ecoffet et al. 2021, with the backward
algorithm of Salimans & Chen 2018), done the way celeste_rl/algos/ppo.py does it in the simulator:

1. The demonstration (run.json / best.json of scripts/realgame_parallel.py) is replayed frame by
   frame on every game instance. That gives a savestate at every room entry, the room maps, and
   the observation seen at every frame.
2. The actor is cloned from the demonstration (cross-entropy on its one action per frame).
3. PPO then trains from states of the demonstration. Per room, a cursor says how far back from
   the exit the starts go: episodes start within --window frames after it, and it moves back by
   --step_back frames once the room is left through the right exit, at most --slack frames
   slower than the demonstration, in --threshold of the last --hist episodes. A room whose cursor
   has reached its entry is also played from the policy's own arrival states: after a good exit
   the instance carries on into it without a reset. --mode uniform starts anywhere instead.

Environment, one game instance per worker process:
* Actions: Discrete(128), the 7 held buttons. The search's runs use every combination, so the
  72 actions of the simulator are not enough to replay them. One action per frame.
* Observation: the one of CelesteRealEnv (14 player numbers, 15x11 tile window with solid and
  spike channels) + the room (one-hot along the route) + the frames since the room was entered
  (as sines and cosines) + the buttons held on the frame before.
* Reward per frame: --prog_scale x the decrease of the geodesic distance to the exit (px)
  - --time_penalty; + --room_bonus on leaving through the right exit, + --finish_bonus at the
  chapter end, - --death_penalty on dying or leaving through another exit.
* An episode is one room, as in CelesteRealEnv: it ends at the exit, on death, or when the room
  takes --extra frames more than the slack allows (truncated, value bootstrapped).

Every --eval_every updates the greedy policy is run room by room from the demonstration's entry
states, and through the whole chapter from a fresh load; a completed chapter run is saved as
policy_run.json (same format as the search's runs) and policy_run.tas.

The sampled actions also explore around the demonstration. An episode that leaves its room in
fewer frames than the demonstration, from the demonstration's entry state, is replayed on another
instance; if the replay agrees, its inputs are kept in faster.json and written as
pass<n>/rooms/<room>.json, the format of the search's route library (scripts/realgame_parallel.py
--library): with <out> placed (or linked) under the searches' --share folder they try it.

--init starts from the weights of an earlier training (another demonstration) instead of from scratch.
"""

import argparse
import glob
import json
import os
import sys
import time
import traceback
from collections import Counter, deque
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realgame_chapter as rc  # noqa: E402
from realgame_parallel import enter, room_outcome  # noqa: E402
from celeste_rl.realgame.bridge import Bridge  # noqa: E402
from celeste_rl.realgame.export_tas import build as build_tas  # noqa: E402
from celeste_rl.realgame.gym_env import OBS_DIM as ENV_OBS, CelesteRealEnv, RoomMap  # noqa: E402

N_ACTIONS = 128                          # every combination of the 7 buttons
CLOCK = (4, 8, 16, 32, 64, 128, 256)     # periods, in frames, of the room clock in the observation
T0 = time.time()


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_demo(path):
    """The run as one dict per room: room, target, acts (one button mask per frame), idle."""
    run = json.load(open(path))
    demo = []
    for r in run["rooms"]:
        acts = np.array([m for m, n in r["segs"] for _ in range(n)], dtype=np.int64)
        demo.append(dict(room=r["room"], target=r["target"], acts=acts[:r["frames"]], idle=r.get("idle", 0)))
    return run, demo


def segments(masks):
    """[mask per frame] -> [[mask, frames], ...]"""
    out = []
    for m in masks:
        if out and out[-1][0] == int(m):
            out[-1][1] += 1
        else:
            out.append([int(m), 1])
    return out


def export_route(out, n, k, d, frames, segs, **more):
    """<out>/pass<n>/rooms/<k>_<room>_to_<target>.json, read like a per-room result of the search by
    read_library of scripts/realgame_parallel.py."""
    folder = os.path.join(out, f"pass{n}", "rooms")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{k:02d}_{d['room']}_to_{d['target']}")
    json.dump(dict(room=d["room"], target=d["target"], source="ppo", best=dict(frames=frames, segs=segs), **more), open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path + ".json")
    return path + ".json"


def forward(layers, x):
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            np.maximum(x, 0.0, out=x)
    return x


class Game:
    """One game instance, played one room at a time along the demonstration's route."""

    def __init__(self, port, a, demo, seed):
        self.b = Bridge(port=port, timeout=180)
        self.b.set_draw_every(0)
        self.b.set_paced(False)
        for slot in [f"r{k}" for k in range(len(demo) + 2)] + ["t"]:     # left by a search on this instance
            try:
                self.b.clear_state(slot)
            except Exception:
                pass
        self.a, self.demo, self.n = a, demo, len(demo)
        self.len = [len(d["acts"]) for d in demo]
        self.rng = np.random.default_rng(seed)
        self.maps = {}
        self.shim = type("Shim", (), {})()      # what CelesteRealEnv's observation code needs of `self`
        self.shim.bridge = self.b
        self.obs_dim = ENV_OBS + self.n + 2 * len(CLOCK) + 1 + 7
        self.k = self.t = self.prev = self.t0 = self.idle = 0
        self.ep = []                            # buttons of the running episode, one per frame
        self.arrival = False
        self.dist = 0.0
        self.cur_obs = None

    # ---- observation ---------------------------------------------------------
    def sync(self, s):
        self.shim.map = self.maps[self.k]
        CelesteRealEnv._sync_map(self.shim, s)

    def distance(self, s):
        p = s["player"]
        return self.maps[self.k].distance(p["x"], p["y"])

    def obs(self, s):
        self.shim.map = self.maps[self.k]
        x = np.zeros(self.obs_dim, np.float32)
        x[:ENV_OBS] = CelesteRealEnv._obs(self.shim, s)
        x[ENV_OBS + self.k] = 1.0
        j = ENV_OBS + self.n
        for i, period in enumerate(CLOCK):
            ang = 2.0 * np.pi * self.t / period
            x[j + 2 * i], x[j + 2 * i + 1] = np.sin(ang), np.cos(ang)
        j += 2 * len(CLOCK)
        x[j] = self.t / 256.0
        for i in range(7):
            x[j + 1 + i] = (self.prev >> i) & 1
        return x

    # ---- the demonstration ---------------------------------------------------
    def walk_demo(self):
        """Replays the demonstration frame by frame from a fresh chapter load: savestate p<k> at
        the entry of room k, the room maps, and the observation at every frame.
        Returns (None, [observations per room]) or (what went wrong, None)."""
        b, a = self.b, self.a
        s = b.reset(a.area, self.demo[0]["room"], full=True)
        rooms = {r["name"]: r for r in b.rooms()}
        b.save_state("p0")
        out = []
        for k, d in enumerate(self.demo):
            if s.get("room") != d["room"]:
                return f"room '{s.get('room')}' where the demonstration has '{d['room']}'", None
            self.maps[k] = RoomMap(b, [rooms[d["target"]]] if d["target"] else [], exclude=set())
            self.k, self.t, self.prev = k, 0, 0
            x = np.zeros((self.len[k], self.obs_dim), np.float32)
            o = None
            for f, m in enumerate(d["acts"]):
                self.sync(s)
                x[f] = self.obs(s)
                s = b.step(int(m), 1)
                self.t, self.prev = f + 1, int(m)
                o = room_outcome(s, d["room"], d["target"])
                if o:
                    break
            if o != "ok" or self.t != self.len[k]:
                return f"room '{d['room']}': {o} after {self.t} frames, {self.len[k]} in the demonstration", None
            out.append(x)
            if d["target"] is None:
                break
            idle, s = enter(b, a.final, f"p{k + 1}")
            if idle is None:
                return f"entering '{d['target']}': {s}", None
        return None, out

    def reset(self, k, t):
        """Room k as the demonstration has it after t frames."""
        b, acts = self.b, self.demo[k]["acts"]
        s = b.load_state(f"p{k}")
        self.k, self.t, self.prev = k, 0, 0
        self.sync(s)
        i = 0
        while i < t:
            j = i
            while j < t and acts[j] == acts[i]:
                j += 1
            s = b.step(int(acts[i]), j - i)
            i = j
        self.t, self.t0, self.arrival, self.ep = t, t, False, []
        self.prev = int(acts[t - 1]) if t else 0
        self.sync(s)
        self.dist = self.distance(s)
        return self.obs(s)

    def arrive(self):
        """After a good exit: wait for control in the next room and carry on there."""
        idle, s = rc.settle(self.b, self.a.final)
        if self.k + 1 >= self.n or s.get("room") != self.demo[self.k + 1]["room"] or "player" not in s:
            return None
        self.k, self.t, self.prev, self.t0, self.arrival, self.idle = self.k + 1, 0, 0, 0, True, idle
        self.ep = []
        self.sync(s)
        self.dist = self.distance(s)
        return self.obs(s)

    def new_start(self, cur):
        a, rng = self.a, self.rng
        if a.mode == "uniform":
            k = int(rng.integers(self.n))
            t = int(rng.integers(self.len[k])) if rng.random() < a.demo_prob else 0
        else:
            todo = [k for k in range(self.n) if cur[k] > 0]
            k = int(rng.choice(todo)) if todo and rng.random() < a.focus else int(rng.integers(self.n))
            if cur[k] > 0:
                t = int(rng.integers(cur[k], min(self.len[k], cur[k] + a.window)))
            else:
                t = 0 if rng.random() < 0.5 else int(rng.integers(self.len[k]))
        return self.reset(k, t)

    # ---- one frame -----------------------------------------------------------
    def step(self, m):
        """Returns (observation or None, reward, terminated, truncated, episode summary or None)."""
        a, d = self.a, self.demo[self.k]
        s = self.b.step(int(m), 1)
        self.t, self.prev = self.t + 1, int(m)
        self.ep.append(int(m))
        o = room_outcome(s, d["room"], d["target"])
        if o is None:
            self.sync(s)
            dist = self.distance(s)
            r = a.prog_scale * (self.dist - dist) - a.time_penalty
            self.dist = dist
            if self.t >= self.len[self.k] + a.slack + a.extra:
                return self.obs(s), r, False, True, self.summary(False, "slow")
            return self.obs(s), r, False, False, None
        if o == "ok":
            r = a.prog_scale * self.dist - a.time_penalty + a.room_bonus + (a.finish_bonus if d["target"] is None else 0.0)
            return None, r, True, False, self.summary(True, "ok")
        return None, -a.time_penalty - a.death_penalty, True, False, self.summary(False, o)

    def summary(self, ok, why):
        out = dict(k=self.k, t0=self.t0, frames=self.t, ok=ok, why=why, arrival=self.arrival,
                   fast=bool(ok and self.t <= self.len[self.k] + self.a.slack))
        if ok and not self.arrival and self.t < self.len[self.k]:     # faster than the demonstration, from its entry state
            out["route"] = segments([int(m) for m in self.demo[self.k]["acts"][:self.t0]] + self.ep)
        return out

    def check_route(self, k, segs, ahead):
        """Replays inputs for room k from the demonstration's entry state. Returns (frames to the
        right exit or None, how many of the next `ahead` rooms the demonstration's inputs still
        clear after it, in the demonstration's frames)."""
        b, d = self.b, self.demo[k]
        b.load_state(f"p{k}")
        self.cur_obs = None
        frames, o = 0, None
        for m in (m for m, n in segs for _ in range(n)):
            s = b.step(int(m), 1)
            frames += 1
            o = room_outcome(s, d["room"], d["target"])
            if o:
                break
        if o != "ok":
            return None, 0
        kept = 0
        for j in range(k + 1, min(self.n, k + 1 + ahead)):
            dj = self.demo[j]
            idle, s = rc.settle(b, self.a.final)
            if s.get("room") != dj["room"] or "player" not in s:
                break
            f, o = 0, None
            for m in dj["acts"]:
                s = b.step(int(m), 1)
                f += 1
                o = room_outcome(s, dj["room"], dj["target"])
                if o:
                    break
            if o != "ok" or f != self.len[j]:
                break
            kept += 1
        return frames, kept

    # ---- commands ------------------------------------------------------------
    def rollout(self, w, n_steps, cur):
        a, rng = self.a, self.rng
        obs = self.cur_obs if self.cur_obs is not None else self.new_start(cur)
        X = np.zeros((n_steps, self.obs_dim), np.float32)
        A = np.zeros(n_steps, np.int64)
        LP, R, D, V = (np.zeros(n_steps, np.float32) for _ in range(4))
        stats = []
        for i in range(n_steps):
            logits = forward(w["actor"], obs)
            logits = logits - logits.max()
            logp = logits - np.log(np.exp(logits).sum())
            act = int(np.argmax(logp + rng.gumbel(size=N_ACTIONS)))
            X[i], A[i], LP[i], V[i] = obs, act, logp[act], forward(w["critic"], obs)[0]
            nobs, r, term, trunc, info = self.step(act)
            if trunc:
                r += a.gamma * float(forward(w["critic"], nobs)[0])
            R[i], D[i] = r, float(term or trunc)
            if term or trunc:
                stats.append(info)
                nobs = None
                if info["ok"] and a.chain and self.k + 1 < self.n and cur[self.k + 1] == 0:
                    nobs = self.arrive()
                if nobs is None:
                    nobs = self.new_start(cur)
            obs = nobs
        self.cur_obs = obs
        return X, A, LP, R, D, V, float(forward(w["critic"], obs)[0]), stats

    def greedy_room(self, w, obs, limit):
        """Plays the room with the most likely action each frame. Returns (summary, masks)."""
        masks = []
        while True:
            act = int(np.argmax(forward(w["actor"], obs)))
            masks.append(act)
            obs, r, term, trunc, info = self.step(act)
            if term or trunc or len(masks) >= limit:
                return info or self.summary(False, "slow"), masks

    def eval_rooms(self, w, ks):
        out = []
        for k in ks:
            info, _ = self.greedy_room(w, self.reset(k, 0), 4000)
            out.append((k, info["ok"], info["frames"], info["why"]))
        self.cur_obs = None
        return out

    def eval_chapter(self, w):
        """The greedy policy through the whole chapter from a fresh load, no savestates."""
        b, a = self.b, self.a
        s = b.reset(a.area, self.demo[0]["room"], full=True)
        self.k, self.t, self.prev, self.t0, self.arrival, self.ep = 0, 0, 0, 0, True, []
        self.sync(s)
        self.dist = self.distance(s)
        obs, route, why = self.obs(s), [], "ok"
        while True:
            info, masks = self.greedy_room(w, obs, 4000)
            if not info["ok"]:
                why = f"room '{self.demo[self.k]['room']}': {info['why']} after {info['frames']} frames"
                break
            route.append(dict(room=self.demo[self.k]["room"], target=self.demo[self.k]["target"],
                              frames=info["frames"], segs=segments(masks), idle=0))
            if self.k + 1 >= self.n:
                break
            obs = self.arrive()
            if obs is None:
                why = f"after room '{route[-1]['room']}': not in the next room of the route"
                break
            route[-1]["idle"] = self.idle
        s = b.state()
        self.cur_obs = None
        return dict(rooms=len(route), why=why, route=route, time=s.get("time"), deaths=s.get("deaths"),
                    completed=bool(s.get("completed") or (s.get("cutscene") and s.get("room") == a.final)))


def worker(idx, port, conn, a, demo):
    try:
        g = Game(port, a, demo, a.seed * 1000 + idx)
        while True:
            msg = conn.recv()
            if msg[0] == "quit":
                break
            conn.send((msg[0], idx, getattr(g, msg[0])(*msg[1:])))
    except Exception as e:   # the trainer carries on without this instance
        try:
            conn.send(("dead", idx, repr(e) + " | " + " / ".join(x.strip() for x in traceback.format_exc().strip().splitlines()[-5:-1])))
        except Exception:
            pass


class Pool:
    def __init__(self, ports, a, demo):
        ctx = mp.get_context("fork")
        self.conns = {}
        for i, port in enumerate(ports):
            pc, cc = ctx.Pipe()
            ctx.Process(target=worker, args=(i, port, cc, a, demo), daemon=True).start()
            cc.close()
            self.conns[i] = pc

    def drop(self, i, why):
        if i in self.conns:
            say(f"instance {i} is out: {why}")
            del self.conns[i]

    def ask(self, msgs, timeout=900):
        """Sends msgs[i] to instance i and returns {i: answer}; instances that fail are dropped."""
        for i, m in msgs.items():
            try:
                self.conns[i].send(m)
            except Exception as e:
                self.drop(i, f"send failed ({e!r})")
        got, t_end = {}, time.time() + timeout
        while (set(msgs) & set(self.conns)) - set(got) and time.time() < t_end:
            back = {self.conns[i]: i for i in (set(msgs) & set(self.conns)) - set(got)}
            for c in mp_wait(list(back), 1.0):
                i = back[c]
                try:
                    m = c.recv()
                except (EOFError, OSError):
                    self.drop(i, "process ended")
                    continue
                if m[0] == "dead":
                    self.drop(i, m[2])
                else:
                    got[i] = m[2]
        for i in (set(msgs) & set(self.conns)) - set(got):
            self.drop(i, f"no answer in {timeout} s")
        return got

    def all(self, *msg, timeout=900):
        return self.ask({i: msg for i in list(self.conns)}, timeout)


def train(a):
    run, demo = load_demo(a.demo)
    a.final = demo[-1]["room"]
    n_rooms, length = len(demo), [len(d["acts"]) for d in demo]
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def log(**kw):
        kw["wall"] = round(time.time() - T0, 1)
        logf.write(json.dumps(kw) + "\n")
        logf.flush()

    ports = [int(p) for p in a.ports.split(",")]
    pool = Pool(ports, a, demo)           # forked before torch is imported: the workers only need numpy
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    torch.set_num_threads(a.torch_threads)
    torch.manual_seed(a.seed)
    say(f"PPO on {len(ports)} instances; demonstration: {run['frames']} frames, {n_rooms} rooms ({a.demo})")

    # 1. the demonstration on every instance
    walked = pool.all("walk_demo")
    for i, (err, _) in sorted(walked.items()):
        if err:
            pool.drop(i, "the demonstration does not replay: " + err)
    good = {i: x for i, (err, x) in walked.items() if not err}
    if not good:
        say("the demonstration replays on no instance: stopping")
        return
    first = good[min(good)]
    same = sum(all(np.array_equal(u, v) for u, v in zip(first, x)) for x in good.values())
    X = torch.from_numpy(np.concatenate(first))
    Y = torch.from_numpy(np.concatenate([d["acts"] for d in demo]))
    room_of = np.concatenate([np.full(length[k], k) for k in range(n_rooms)])
    obs_dim = X.shape[1]
    say(f"demonstration replayed frame by frame on {len(good)} instances ({same} see identical observations): "
        f"{len(X)} frames, observation of {obs_dim} numbers")

    k0, i0 = n_rooms // 2, min(pool.conns)
    res = pool.ask({i0: ("check_route", k0, segments(demo[k0]["acts"]), a.ahead)}).get(i0)
    replay_ok = bool(res) and res[0] == length[k0] and res[1] == min(a.ahead, n_rooms - 1 - k0)
    say(f"check of the replay used for faster routes, room '{demo[k0]['room']}': exit after {res and res[0]} frames ({length[k0]} in the "
        f"demonstration), the demonstration's inputs then clear {res and res[1]} of the next {min(a.ahead, n_rooms - 1 - k0)} rooms"
        + ("" if replay_ok else " -> faster routes will not be kept"))

    def mlp(out, std):
        layers, d = [], obs_dim
        for _ in range(a.depth):
            lin = nn.Linear(d, a.hidden)
            nn.init.orthogonal_(lin.weight, np.sqrt(2))
            nn.init.constant_(lin.bias, 0.0)
            layers += [lin, nn.ReLU()]
            d = a.hidden
        lin = nn.Linear(d, out)
        nn.init.orthogonal_(lin.weight, std)
        nn.init.constant_(lin.bias, 0.0)
        return nn.Sequential(*layers, lin)

    actor, critic = mlp(N_ACTIONS, 0.01), mlp(1, 1.0)
    params = list(actor.parameters()) + list(critic.parameters())

    def weights():
        return {name: [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
                       for m in net if isinstance(m, nn.Linear)] for name, net in (("actor", actor), ("critic", critic))}

    def evaluate(tag, update, steps):
        """Greedy policy: every room from the demonstration's entry state, then the whole chapter."""
        w, ids = weights(), sorted(pool.conns)
        got = pool.ask({i: ("eval_rooms", w, [k for k in range(n_rooms) if k % len(ids) == j]) for j, i in enumerate(ids)})
        res = sorted(r for v in got.values() for r in v)
        ok = [k for k, good_, f, why in res if good_]
        gain = sum(length[k] - f for k, good_, f, why in res if good_)
        ch = next(iter(pool.ask({min(pool.conns): ("eval_chapter", w)}).values()), None) if pool.conns else None
        line = (f"{tag}: greedy policy clears {len(ok)} of {n_rooms} rooms from the demonstration's entry states"
                + (f" ({gain:+d} frames saved on them)" if ok else ""))
        if ch:
            frames = sum(r["frames"] + r["idle"] for r in ch["route"])
            line += (f"; whole chapter from a fresh load: completed in {frames} frames, timer {ch['time']} s, deaths {ch['deaths']}"
                     if ch["completed"] else f"; whole chapter from a fresh load: {ch['rooms']} rooms, then {ch['why']}")
        say(line)
        log(kind="eval", tag=tag, update=update, steps=steps, rooms_ok=ok, room_frames={demo[k]["room"]: f for k, g_, f, w_ in res},
            fail={demo[k]["room"]: w_ for k, g_, f, w_ in res if not g_},
            chapter_rooms=ch and ch["rooms"], chapter_completed=bool(ch and ch["completed"]), chapter_time=ch and ch["time"])
        return len(ok), ch

    def keep_run(ch):
        segs = []
        for r in ch["route"]:
            segs += r["segs"] + ([[0, r["idle"]]] if r["idle"] else [])
        out = dict(area=a.area, room=demo[0]["room"], frames=sum(n for _, n in segs), segments=segs, rooms=ch["route"],
                   chapter_time=ch["time"], deaths=ch["deaths"], policy=True)
        json.dump(out, open(os.path.join(a.out, "policy_run.json"), "w"))
        open(os.path.join(a.out, "policy_run.tas"), "w").write("\n".join(build_tas(out)) + "\n")
        return out["frames"]

    # 2. behaviour cloning, or the saved state of an earlier start
    state_path, last = os.path.join(a.out, "state.json"), os.path.join(a.out, "last.pt")
    cur = [max(0, n - 1 - a.step_back) for n in length]     # per room: earliest start frame
    update = steps = 0
    best = None                                             # (rooms cleared, -frames) of the best chapter run
    if os.path.exists(state_path) and os.path.exists(last):
        st = json.load(open(state_path))
        sd = torch.load(last, map_location="cpu")
        actor.load_state_dict(sd["actor"])
        critic.load_state_dict(sd["critic"])
        cur, update, steps, best = st["cursor"], st["update"], st["steps"], st.get("best") and tuple(st["best"])
        say(f"resuming at update {update} ({steps} steps), cursors {cur}")
    else:
        if a.init:
            sd = torch.load(a.init, map_location="cpu")
            actor.load_state_dict(sd["actor"])
            critic.load_state_dict(sd["critic"])
            say(f"starting from the weights of {a.init}")
        bc_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
        for it in range(a.bc_steps):
            idx = torch.randint(0, len(X), (min(512, len(X)),))
            loss = nn.functional.cross_entropy(actor(X[idx]), Y[idx])
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
        with torch.no_grad():
            hit = (actor(X).argmax(-1) == Y).numpy()
        say(f"behaviour cloning, {a.bc_steps} steps: loss {loss.item():.4f}, the most likely action is the demonstration's "
            f"on {100 * hit.mean():.1f}% of the frames (worst room: {100 * min(hit[room_of == k].mean() for k in range(n_rooms)):.0f}%)")
        log(kind="bc", steps=a.bc_steps, loss=round(loss.item(), 5), acc=round(float(hit.mean()), 4),
            acc_rooms=[round(float(hit[room_of == k].mean()), 3) for k in range(n_rooms)])
        n_ok, ch = evaluate("after cloning", 0, 0)
        if ch and ch["completed"]:
            best = (ch["rooms"], -keep_run(ch))
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), os.path.join(a.out, "cloned.pt"))
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"))

    # 3. PPO from states of the demonstration
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    hist = [deque(maxlen=a.hist) for _ in range(n_rooms)]
    recent = deque(maxlen=2000)
    found_path = os.path.join(a.out, "faster.json")       # per room: the fastest route a sampled episode has found
    found = {int(k): v for k, v in json.load(open(found_path)).items()} if os.path.exists(found_path) else {}
    n_pass, n_faster, tries = len(glob.glob(os.path.join(a.out, "pass*"))), 0, Counter()

    def keep_route(k, frames, segs, finder):
        """A sampled episode left room k in fewer frames than the demonstration: replay, keep, export."""
        nonlocal n_pass
        name, need = demo[k]["room"], min(a.ahead, n_rooms - 1 - k)
        i0 = min([i for i in pool.conns if i != finder] or list(pool.conns))
        res = pool.ask({i0: ("check_route", k, segs, a.ahead)}).get(i0)
        if not res or res[0] != frames:
            say(f"room '{name}': a sampled episode exits in {frames} frames, but the replay of its inputs gives {res and res[0]}: not kept")
            return
        have = found.get(k)
        if have and frames == have["frames"] and res[1] <= have["kept"]:
            return
        found[k] = dict(room=name, frames=frames, demo_frames=length[k], kept=res[1], need=need, update=update, segs=segs)
        n_pass += 1
        export_route(a.out, n_pass, k, demo[k], frames, segs, demo_frames=length[k], next_rooms_kept=res[1])
        json.dump(found, open(found_path + ".tmp", "w"))
        os.replace(found_path + ".tmp", found_path)
        say(f"room '{name}': a sampled episode exits in {frames} frames, {length[k] - frames} fewer than the demonstration; replayed on "
            f"another instance: same, and the demonstration's inputs still clear {res[1]} of the next {need} rooms after it -> pass{n_pass}/rooms")
        log(kind="faster", update=update, room=name, frames=frames, demo_frames=length[k], kept=res[1], need=need)
    t_end, t_loop, steps0 = T0 + a.hours * 3600, time.time(), steps
    while time.time() < t_end and pool.conns:
        update += 1
        got = pool.all("rollout", weights(), a.n_steps, cur)
        if not got:
            break
        ids = sorted(got)
        obs_b, act_b, logp_b, rew_b, done_b, val_b = (torch.from_numpy(np.stack([got[i][j] for i in ids], 1)) for j in range(6))
        next_v = torch.tensor([got[i][6] for i in ids], dtype=torch.float32)
        T, N = rew_b.shape
        steps += T * N
        cands = {}
        for i in ids:
            for e in got[i][7]:
                route = e.pop("route", None)
                recent.append(e)
                k = e["k"]
                if route is not None:
                    n_faster += 1
                    have = found.get(k)
                    again = have and e["frames"] == have["frames"] and have["kept"] < have["need"] and tries[k] < 30
                    if (not have or e["frames"] < have["frames"] or again) and (k not in cands or e["frames"] < cands[k][0]):
                        cands[k] = (e["frames"], route, i)
                if cur[k] > 0 and e["t0"] >= cur[k]:
                    hist[k].append(e["fast"])
                    if len(hist[k]) >= a.hist and np.mean(hist[k]) >= a.threshold:
                        cur[k] = max(0, cur[k] - a.step_back)
                        hist[k].clear()
        for k, (frames, route, finder) in sorted(cands.items()):
            if pool.conns and replay_ok:
                tries[k] += 1
                try:
                    keep_route(k, frames, route, finder)
                except Exception as e:      # never worth stopping the training for
                    say(f"room '{demo[k]['room']}': keeping a faster route failed: {e!r}")
        adv, lastgae = torch.zeros_like(rew_b), torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else val_b[t + 1]
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + a.gamma * nv * nonterm - val_b[t]
            lastgae = delta + a.gamma * a.gae_lambda * nonterm * lastgae
            adv[t] = lastgae
        ret = adv + val_b
        b_obs, b_act, b_logp = obs_b.reshape(-1, obs_dim), act_b.reshape(-1), logp_b.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_b.reshape(-1)
        B = T * N
        bc_c = a.bc_min + (a.bc_coef - a.bc_min) * max(0.0, 1.0 - update / a.bc_updates)
        only_critic = update <= a.critic_warmup
        clipfrac = []
        for _ in range(a.epochs):
            perm = torch.randperm(B)
            for s0 in range(0, B, B // a.minibatches):
                idx = perm[s0:s0 + B // a.minibatches]
                dist = Categorical(logits=actor(b_obs[idx]))
                ratio = (dist.log_prob(b_act[idx]) - b_logp[idx]).exp()
                ad = b_adv[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                ent = dist.entropy().mean()
                v = critic(b_obs[idx]).squeeze(-1)
                v_clip = b_val[idx] + (v - b_val[idx]).clamp(-a.clip_v, a.clip_v)
                vl = 0.5 * torch.max((v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                bi = torch.randint(0, len(X), (256,))
                bc = nn.functional.cross_entropy(actor(X[bi]), Y[bi])
                loss = a.vf_coef * vl + bc_c * bc + (0.0 if only_critic else pg - a.ent_coef * ent)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                opt.step()
                clipfrac.append(((ratio - 1).abs() > a.clip).float().mean().item())
        if update % a.log_every == 0 or update == 1:
            eps = list(recent)
            entry = [e for e in eps if e["t0"] == 0]
            sps = (steps - steps0) / max(time.time() - t_loop, 1e-9)
            done_rooms = sum(c == 0 for c in cur)
            say(f"update {update}: {steps} steps, {sps:.0f} steps/s; room cursors at the entry: {done_rooms} of {n_rooms}, "
                f"{100 * (1 - sum(cur) / sum(length)):.0f}% of the demonstration covered; last {len(eps)} episodes: "
                f"{100 * np.mean([e['ok'] for e in eps]) if eps else 0:.0f}% exit, "
                f"{100 * np.mean([e['fast'] for e in eps]) if eps else 0:.0f}% within {a.slack} frames of the demonstration; "
                f"entropy {ent.item():.3f}, value loss {vl.item():.3f}, cloning loss {bc.item():.3f}; exits faster than the "
                f"demonstration so far: {n_faster} episodes, "
                + (", ".join(f"'{v['room']}' -{v['demo_frames'] - v['frames']}" for k, v in sorted(found.items())) or "no room"))
            log(kind="train", update=update, steps=steps, sps=round(sps), cursor=list(cur), rooms_at_entry=done_rooms,
                episodes=len(eps), exit_rate=round(float(np.mean([e["ok"] for e in eps])), 3) if eps else None,
                fast_rate=round(float(np.mean([e["fast"] for e in eps])), 3) if eps else None,
                entry_exit_rate=round(float(np.mean([e["ok"] for e in entry])), 3) if entry else None,
                entropy=round(ent.item(), 4), vloss=round(vl.item(), 4), bc_loss=round(bc.item(), 4),
                clipfrac=round(float(np.mean(clipfrac)), 3), bc_coef=round(bc_c, 3), only_critic=only_critic,
                faster_episodes=n_faster, faster_rooms={v["room"]: v["demo_frames"] - v["frames"] for v in found.values()})
        if update % a.eval_every == 0:
            n_ok, ch = evaluate(f"update {update}", update, steps)
            torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), last + ".tmp")
            os.replace(last + ".tmp", last)
            if ch and ch["completed"]:      # good.pt: the latest weights whose greedy run completes the chapter
                torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), os.path.join(a.out, "good.pt.tmp"))
                os.replace(os.path.join(a.out, "good.pt.tmp"), os.path.join(a.out, "good.pt"))
            if ch:
                score = (ch["rooms"], -sum(r["frames"] + r["idle"] for r in ch["route"]) if ch["completed"] else 0)
                if best is None or score > tuple(best):
                    best = score
                    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), os.path.join(a.out, "best.pt"))
                    if ch["completed"]:
                        say(f"best policy run so far: {keep_run(ch)} frames, chapter timer {ch['time']} s -> policy_run.json, policy_run.tas")
            json.dump(dict(update=update, steps=steps, cursor=list(cur), best=best), open(state_path + ".tmp", "w"))
            os.replace(state_path + ".tmp", state_path)
    if update:
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), last + ".tmp")
        os.replace(last + ".tmp", last)
        json.dump(dict(update=update, steps=steps, cursor=list(cur), best=best), open(state_path + ".tmp", "w"))
        os.replace(state_path + ".tmp", state_path)
    say(f"stopping after {update} updates, {steps} steps" + ("" if pool.conns else ": no instance left"))
    for c in pool.conns.values():
        try:
            c.send(("quit",))
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", required=True, help="comma-separated bridge ports, one per game instance")
    ap.add_argument("--demo", required=True, help="run.json / best.json of the search: the demonstration")
    ap.add_argument("--out", default="realgame/runs/ppo")
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--area", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="weights (last.pt, best.pt) of an earlier training to start from")
    ap.add_argument("--ahead", type=int, default=2, help="rooms after a faster route in which the demonstration's inputs are replayed")
    # starts
    ap.add_argument("--mode", default="backward", choices=("backward", "uniform"))
    ap.add_argument("--window", type=int, default=24, help="starts are within this many frames after the room's cursor")
    ap.add_argument("--step_back", type=int, default=8, help="frames the cursor moves back at a time")
    ap.add_argument("--hist", type=int, default=16, help="episodes of a room the success rate is taken over")
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--slack", type=int, default=20, help="frames slower than the demonstration that still count as a success")
    ap.add_argument("--extra", type=int, default=60, help="frames past the slack after which a room is given up")
    ap.add_argument("--focus", type=float, default=0.7, help="share of the starts in rooms whose cursor is not at the entry yet")
    ap.add_argument("--demo_prob", type=float, default=0.75, help="--mode uniform: share of the starts inside a room")
    ap.add_argument("--chain", type=int, default=1, help="carry on into the next room after a good exit, once that room is covered")
    # reward
    ap.add_argument("--prog_scale", type=float, default=0.0125)
    ap.add_argument("--time_penalty", type=float, default=0.01)
    ap.add_argument("--room_bonus", type=float, default=1.0)
    ap.add_argument("--finish_bonus", type=float, default=5.0)
    ap.add_argument("--death_penalty", type=float, default=2.0)
    # PPO
    ap.add_argument("--n_steps", type=int, default=256, help="frames per instance and update")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--clip_v", type=float, default=10.0)
    ap.add_argument("--ent_coef", type=float, default=0.001)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--critic_warmup", type=int, default=20, help="first updates that only train the critic")
    # cloning
    ap.add_argument("--bc_steps", type=int, default=6000, help="cloning steps before PPO")
    ap.add_argument("--bc_coef", type=float, default=1.0, help="weight of the cloning loss during PPO, at the start")
    ap.add_argument("--bc_min", type=float, default=0.1, help="... and after --bc_updates updates")
    ap.add_argument("--bc_updates", type=int, default=3000)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--torch_threads", type=int, default=4)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
