"""Socket client for the CelesteRLBridge Everest mod (realgame/mod).

The game must be running with the mod installed.  One text line per request, one JSON line
per reply.  While a client is attached the game only advances when asked to, so stepping is
lockstep and deterministic with respect to the inputs sent.

    b = Bridge()                       # connects to 127.0.0.1:32290 (or $CELESTE_RL_PORT) and takes control
    s = b.reset(area=1, room="1")      # Forsaken City, first room
    s = b.step(buttons(mx=1, jump=1), frames=2)
    b.close()                          # hands the game back to the keyboard
"""
from __future__ import annotations

import json
import os
import socket

L, R, U, D, J, X, G = 1, 2, 4, 8, 16, 32, 64
# Same variable as the mod reads, so several game instances can run side by side on one machine.
DEFAULT_PORT = int(os.environ.get("CELESTE_RL_PORT", "32290"))


def buttons(mx=0, my=0, jump=0, dash=0, grab=0) -> int:
    """Held-button mask. my = -1 is up, as in the simulator."""
    m = 0
    if mx < 0:
        m |= L
    elif mx > 0:
        m |= R
    if my < 0:
        m |= U
    elif my > 0:
        m |= D
    if jump:
        m |= J
    if dash:
        m |= X
    if grab:
        m |= G
    return m


def action_to_mask(a: int) -> int:
    """Same Discrete(72) layout as celeste_rl.sim.decode_action."""
    return buttons(a % 3 - 1, (a // 3) % 3 - 1, (a // 9) % 2, (a // 18) % 2, (a // 36) % 2)


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout: float = 60.0):
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise BridgeError(
                f"cannot reach the game on {host}:{port} ({e}). Start Celeste (Everest) with the "
                "CelesteRLBridge mod installed; see realgame/README.md.") from e
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("rb")
        self.info = self.call("hello")

    def call(self, line: str) -> dict:
        self.sock.sendall(line.encode() + b"\n")
        raw = self.rfile.readline()
        if not raw:
            raise BridgeError("the game closed the connection")
        out = json.loads(raw)
        if "error" in out:
            raise BridgeError(out["error"])
        return out

    def step(self, mask: int, frames: int = 1) -> dict:
        return self.call(f"step {mask} {frames}")

    def reset(self, area: int = 1, room: str | None = None, full: bool = False) -> dict:
        """Start (or restart) a room. The fast path kills and respawns the player in place;
        `full=True` reloads the chapter, which also rewinds the timer and every entity."""
        return self.call(f"reset {area} {room or '-'} {'full' if full else 'fast'}")

    def state(self) -> dict:
        return self.call("state")

    def grid(self) -> dict:
        return self.call("grid")

    def entities(self) -> list[dict]:
        return self.call("entities")["entities"]

    def rooms(self) -> list[dict]:
        return self.call("rooms")["rooms"]

    def set_draw_every(self, n: int):
        """Draw 1 of every n frames while attached (0 = never draw). Fewer draws = faster."""
        self.call(f"draw {n}")

    def set_budget_ms(self, ms: int):
        self.call(f"budget {ms}")

    def set_paced(self, on: bool):
        """Paced = one frame per window update: normal speed, every frame drawn. For watching."""
        self.call(f"pace {1 if on else 0}")

    def record(self, path: str | None):
        """Start writing raw gameplay frames (320x180 RGB) to `path`; None stops.
        Returns the number of frames written so far. Use with set_paced(True)."""
        return self.call(f"record {path or '-'}")["frames"]

    def save_state(self, slot: str = "rl") -> dict:
        """Speedrun Tool savestate into a named slot (kept in the game's memory)."""
        out = self.call(f"save {slot}")
        if not out.get("ok"):
            raise BridgeError(f"savestate '{slot}' was refused (player dead, transition or cutscene?)")
        return out

    def load_state(self, slot: str = "rl") -> dict:
        out = self.call(f"load {slot}")
        if not out.get("ok"):
            raise BridgeError(f"no savestate in slot '{slot}'")
        return out

    def clear_state(self, slot: str = "rl"):
        self.call(f"clear {slot}")

    def release(self):
        self.call("release")

    def close(self):
        try:
            self.sock.sendall(b"close\n")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
