"""Small helpers shared by the tutorial notebooks.

* `setup()` finds the repo root, puts it on sys.path and makes it the working directory, so
  `import celeste_rl` works and relative paths such as `report/...` resolve the same way as in scripts/.
* `check(name, fn, test)` runs the tests of an exercise and prints a one-line verdict instead of
  raising, so a notebook with unfinished exercises still runs from top to bottom.
* `LineRunner` is the toy environment written in notebook 01 and reused in notebook 02.
* `fresh_sim_env(...)` builds a `CelesteSimEnv` after forgetting any cached World (see notebook 03).
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np

QUICK = os.environ.get("TUTORIAL_QUICK") == "1"  # tiny budgets: only checks that every cell runs


def setup(verbose: bool = True) -> Path:
    here = Path.cwd()
    root = next((p for p in [here, *here.parents] if (p / "celeste_rl").is_dir()), None)
    if root is None:
        raise RuntimeError("run the notebook from inside the celeste-rl-speedrun repo")
    for p in (str(root), str(root / "notebooks" / "tutorial")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(root)
    if verbose:
        print("repo root:", root)
    return root


def budget(full: int, quick: int | None = None) -> int:
    """Training budget: `full` normally, a tiny one when TUTORIAL_QUICK=1."""
    return (quick if quick is not None else max(1, full // 20)) if QUICK else full


def check(name: str, fn, test) -> None:
    """Run test(fn). Prints PASS, TODO (NotImplementedError) or FAIL with the reason."""
    _run_check(name, fn, test)


def _run_check(name: str, fn, test) -> bool:
    try:
        test(fn)
    except NotImplementedError:
        print(f"[TODO] {name}: not implemented yet. Fill in the function above, then re-run this cell.")
        return False
    except AssertionError as e:
        print(f"[FAIL] {name}: {e}")
        return False
    except Exception:
        print(f"[FAIL] {name}: the function raised an error:")
        traceback.print_exc(limit=3)
        return False
    print(f"[PASS] {name}: all tests passed.")
    return True


def close(a, b, tol=1e-6) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0))


# ---------------------------------------------------------------------------------------------
# LineRunner: the toy env of notebook 01
# ---------------------------------------------------------------------------------------------
import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402


class LineRunner(gym.Env):
    """A 1-D speedrun toy with Celeste's cost structure.

    The track has `length` cells. The player starts at cell 0 and the exit is the last cell.
    Actions: 0 = step left, 1 = step right, 2 = jump (two cells to the right).
    Landing on a pit sends the player back to cell 0 and the clock keeps running (death is
    not terminal, as in Celeste). Every step costs -1, so the return is minus the clear time.
    reward_mode="shaped" adds Phi(s') - Phi(s) with Phi(s) = -(cells left to the exit) / 2.
    With probability `slip` an action does nothing (stochastic transitions).
    """

    metadata = {"render_modes": ["ansi"]}
    MOVES = (-1, 1, 2)

    def __init__(self, length: int = 12, pits=(4, 8), max_steps: int = 50, reward_mode: str = "time",
                 slip: float = 0.0, render_mode: str | None = None):
        assert reward_mode in ("time", "shaped")
        self.length, self.pits, self.max_steps = length, tuple(pits), max_steps
        self.reward_mode, self.slip, self.render_mode = reward_mode, slip, render_mode
        self.observation_space = spaces.Discrete(length)
        self.action_space = spaces.Discrete(3)
        self.pos, self.t, self.deaths = 0, 0, 0

    def potential(self, pos: int) -> float:
        return -(self.length - 1 - pos) / 2.0

    def transition(self, pos: int, action: int):
        """Deterministic model (ignores slip): (next_pos, died)."""
        nxt = int(np.clip(pos + self.MOVES[action], 0, self.length - 1))
        if nxt in self.pits:
            return 0, True
        return nxt, False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos, self.t, self.deaths = 0, 0, 0
        return self.pos, {"deaths": 0}

    def step(self, action):
        assert self.action_space.contains(action), action
        old = self.pos
        if self.slip > 0 and self.np_random.random() < self.slip:
            nxt, died = old, False
        else:
            nxt, died = self.transition(old, int(action))
        self.pos = nxt
        self.deaths += int(died)
        self.t += 1
        terminated = self.pos == self.length - 1
        truncated = (not terminated) and self.t >= self.max_steps
        reward = -1.0
        if self.reward_mode == "shaped":
            phi_next = 0.0 if terminated else self.potential(self.pos)
            reward += phi_next - self.potential(old)
        return self.pos, reward, terminated, truncated, {"deaths": self.deaths}

    def render(self):
        cells = ["_" if i in self.pits else "." for i in range(self.length)]
        cells[-1] = "E"
        cells[self.pos] = "@"
        return "".join(cells)


# ---------------------------------------------------------------------------------------------
# Simulator helpers
# ---------------------------------------------------------------------------------------------
def fresh_sim_env(**kw):
    """CelesteSimEnv(**kw), re-uploading its chapter to the C simulator first.

    The C simulator holds ONE world per process. celeste_rl.gym_env caches the chapter it
    loaded, so if you built another World in between (a custom room, a subset of rooms), an env
    made afterwards would silently step in the wrong rooms. Clearing the cache avoids that."""
    from celeste_rl import gym_env
    gym_env._WORLDS.clear()
    return gym_env.CelesteSimEnv(**kw)


def show_frames(frames, cols=4, scale=1.0, titles=None):
    import matplotlib.pyplot as plt
    rows = (len(frames) + cols - 1) // cols
    h, w = frames[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w / 100 * scale, rows * h / 100 * scale + 0.3 * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, f in enumerate(frames):
        ax = axes.flat[k]
        ax.imshow(f)
        if titles:
            ax.set_title(titles[k], fontsize=8)
    plt.tight_layout()
    plt.show()


def pick(name: str, student, reference, test):
    """Use the student's implementation if it passes `test`, else the reference one (from solutions.py).

    Lets the demo cells that follow an exercise run before the exercise is done."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        ok = _run_check(name, student, test)
    print(f"using {'your' if ok else 'the reference'} {name}")
    return student if ok else reference
