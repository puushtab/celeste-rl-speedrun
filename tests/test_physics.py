"""Physics sanity checks of the simulator against documented movement values."""
import numpy as np
from celeste_rl.sim import Room, World, Batch, IF

FLAT = [
    "########################################",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#......................................#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#.........................#............#",
    "#P........................#...........E#",
    "########################################",
]


def world():
    return World([Room("flat", FLAT)])


def run(seq, b=None):
    """seq: list of (frames, mx, my, jump, dash, grab). returns trajectory of info rows."""
    if b is None:
        b = Batch(1)
        b.reset()
    traj = [b.info()[0]]
    for n, mx, my, j, d, g in seq:
        for _ in range(n):
            b.frame(0, mx, my, j, d, g)
            traj.append(b.info()[0])
    return np.array(traj), b


def test_run_speed():
    world()
    t, _ = run([(30, 1, 0, 0, 0, 0)])
    vx = t[:, IF["vx"]]
    assert abs(vx[-1] - 90) < 1e-3, vx[-1]
    # 90/1000 s to reach max speed -> ~6 frames
    assert (vx >= 90 - 1e-3).argmax() <= 7


def test_full_jump_height():
    world()
    t, _ = run([(2, 0, 0, 0, 0, 0), (60, 0, 0, 1, 0, 0)])
    y = t[:, IF["y"]]
    h = y[0] - y.min()
    print("full jump height px", h)
    assert 20 <= h <= 30, h


def test_short_hop():
    world()
    t, _ = run([(2, 0, 0, 0, 0, 0), (1, 0, 0, 1, 0, 0), (60, 0, 0, 0, 0, 0)])
    y = t[:, IF["y"]]
    h = y[0] - y.min()
    print("short hop height px", h)
    assert h < 15


def test_dash_distance():
    world()
    t, _ = run([(2, 0, 0, 0, 0, 0), (1, 1, 0, 0, 1, 0), (30, 0, 0, 0, 0, 0)])
    x = t[:, IF["x"]]
    print("ground dash travel px", x[-1] - x[0])
    assert 40 <= x[-1] - x[0] <= 80


def test_up_dash():
    world()
    t, _ = run([(2, 0, 0, 0, 0, 0), (1, 0, -1, 0, 1, 0), (40, 0, -1, 0, 0, 0)])
    y = t[:, IF["y"]]
    print("up dash height px", y[0] - y.min())
    assert 35 <= y[0] - y.min() <= 70


def test_super_and_hyper():
    world()
    # super: ground horizontal dash then jump during dash
    t, _ = run([(2, 0, 0, 0, 0, 0), (1, 1, 0, 0, 1, 0), (5, 1, 0, 0, 0, 0), (1, 1, 0, 1, 0, 0), (1, 1, 0, 1, 0, 0)])
    vx = t[:, IF["vx"]]
    print("super vx", vx[-2:], "vy", t[-2:, IF["vy"]])
    assert vx[-1] > 200
    world()
    # hyper: down-diagonal ground dash then jump
    t, _ = run([(2, 0, 0, 0, 0, 0), (1, 1, 1, 0, 1, 0), (5, 1, 1, 0, 0, 0), (1, 1, 0, 1, 0, 0), (1, 1, 0, 1, 0, 0)])
    vx, vy = t[:, IF["vx"]], t[:, IF["vy"]]
    print("hyper vx", vx[-2:], "vy", vy[-2:])
    assert vx[-1] > 280 and vy[-1] > -80


def test_wall_jump_and_climb():
    world()
    # run right to the wall at tile 26 then wall jump
    t, b = run([(150, 1, 0, 0, 0, 0)])
    x_wall = t[-1, IF["x"]]
    t, b = run([(1, 1, 0, 1, 0, 0), (10, 1, 0, 1, 0, 0)], b)  # jump at wall
    t2, b = run([(20, 1, 0, 1, 0, 0)], b)
    t3, b = run([(1, 1, 0, 0, 0, 0), (1, 1, 0, 1, 0, 0), (5, 1, 0, 1, 0, 0)], b)  # press again near wall
    print("after walljump vx", t3[-6:, IF["vx"]])
    # climb test
    world()
    t, b = run([(150, 1, 0, 0, 0, 0), (60, 0, -1, 0, 0, 1)])
    print("climb state", t[-1, IF["state"]], "y", t[0, IF["y"]], t[-1, IF["y"]], "stamina", t[-1, IF["stamina"]])
    assert t[-1, IF["state"]] == 1 and t[-1, IF["y"]] < t[0, IF["y"]] - 20


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
