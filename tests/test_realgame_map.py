"""Offline checks of the real-game room map (no game needed): a fake bridge serves a small room."""
import numpy as np

from celeste_rl.realgame.gym_env import RoomMap

KINDS = ["##########",
         "#....D...#",
         "#....D....",
         "#....D...#",
         "##########"]
ROOMS = [dict(name="a", bounds=[0, 0, 80, 40]), dict(name="b", bounds=[80, 0, 80, 40])]


class FakeBridge:
    def __init__(self, kinds=KINDS, with_kinds=True):
        self.kinds, self.with_kinds = kinds, with_kinds

    def grid(self):
        g = dict(room="a", bounds=[0, 0, 80, 40], rows=[r.replace("D", "#").replace("W", ".") for r in self.kinds])
        if self.with_kinds:
            g["kinds"] = self.kinds
        return g

    def entities(self):
        return [dict(type="Spikes", x=8, y=24, w=8, h=8)]

    def state(self):
        return dict(breakables=1)


def test_dash_block_is_passable_at_a_cost():
    m = RoomMap(FakeBridge(), ROOMS, set())
    # player feet at (12, 22): cell (1, 2); 8 cells to the exit column, one of them a dash block (+8)
    assert m.distance(12, 22) == 8 * 8 + 8
    assert m.summary() == {"D": 3}
    assert m.breakables == 1


def test_old_behaviour_and_old_mod_keep_solids_as_walls():
    walls = RoomMap(FakeBridge(), ROOMS, set(), passable=False)
    old_mod = RoomMap(FakeBridge(with_kinds=False), ROOMS, set())
    for m in (walls, old_mod):
        assert not np.isfinite(m.dist[2, 1])   # the left part is cut off from the exit
        assert np.isfinite(m.dist[2, 8])


def test_fake_wall_is_free_and_observation_marks_breakables():
    kinds = [r.replace("D", "W") if i == 2 else r for i, r in enumerate(KINDS)]
    m = RoomMap(FakeBridge(kinds), ROOMS, set())
    assert m.distance(12, 22) == 8 * 8          # straight through the fake wall, no extra cost
    w = RoomMap(FakeBridge(), ROOMS, set()).window(12, 22)
    assert set(np.unique(w[0]).tolist()) == {0.0, 0.5, 1.0}   # free, breakable, wall
    assert w[1].sum() == 1                       # the spike cell
