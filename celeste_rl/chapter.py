"""Chapter assembly: rooms files -> World."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .sim import Room, World

LEVELS = Path(__file__).resolve().parent / "levels"

# in-game time charged outside simulated gameplay (frames @60fps)
TRANSITION_FRAMES = 40  # ~0.65 s camera pan + walk-in; counts toward in-game time
DEATH_FRAMES = 120      # ~2.0 s death animation + wipe + respawn (only matters if the agent dies)
FREEZE_COUNTS = 0       # freeze frames are excluded from in-game time
IGT_PER_FRAME = 0.017   # chapter timer adds 0.017 s per counted frame (ms rounding)

CHAPTERS = {
    "chapter1": ["rooms_b1.py", "rooms_b2.py", "rooms_b3.py", "rooms_b4.py"],
    "dev": ["rooms_dev.py"],
}


def load_rooms_file(path):
    spec = importlib.util.spec_from_file_location(f"rooms_{Path(path).stem}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return [Room(name, [r for r in txt.strip("\n").split("\n")]) for name, txt in m.ROOMS]


_CACHE = {}


def load_world(name: str = "chapter1", rooms: list[str] | None = None) -> World:
    files = CHAPTERS[name] if name in CHAPTERS else [name]
    out = []
    for f in files:
        p = Path(f) if Path(f).exists() else LEVELS / f
        out.extend(load_rooms_file(p))
    if rooms:
        out = [r for r in out if r.name in rooms]
    return World(out, transition_frames=TRANSITION_FRAMES, death_frames=DEATH_FRAMES, freeze_counts=FREEZE_COUNTS)
