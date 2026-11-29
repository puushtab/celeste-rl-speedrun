"""Original-art renderer for the simulator (PIL), plus mp4 writing.

The player is an original character: a small climber in an orange jacket with
a white helmet whose lamp glows yellow while a dash is available.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sim import (IF, MAX_ENT, ST_CLIMB, ST_DASH, T_CRUMBLE, T_EXIT, T_REFILL, T_SOLID, T_SPIKE_D, T_SPIKE_L,
                  T_SPIKE_R, T_SPIKE_U, T_SPRING, Batch, World)

BG_TOP = (24, 28, 54)
BG_BOT = (54, 40, 78)
ROCK = (92, 84, 110)
ROCK_EDGE = (150, 140, 170)
ROCK_DARK = (64, 58, 82)
SPIKE = (225, 225, 235)
ORB = (90, 230, 210)
ORB_RING = (200, 255, 245)
SPRING_C = (240, 150, 60)
CRUMBLE_C = (160, 120, 80)
EXIT_C = (255, 230, 120)

# 8x11 sprite, '.' transparent. H helmet, V visor, J jacket, L legs, B boots, K pack
SPRITE = [
    "..HHHH..",
    ".HHHHHH.",
    ".HVVVVH.",
    ".HVVVVH.",
    "..HHHH..",
    ".KJJJJ..",
    "KKJJJJJ.",
    "KKJJJJJ.",
    "..LLLL..",
    "..L..L..",
    ".BB..BB.",
]
DUCK_SPRITE = [
    "..HHHH..",
    ".HVVVVH.",
    "KKJJJJJ.",
    "KKJJJJJ.",
    "..LLLL..",
    ".BB..BB.",
]
PAL = {"H": (240, 240, 245), "V": (60, 200, 230), "J": (235, 120, 40), "L": (60, 60, 90), "B": (40, 30, 30),
       "K": (120, 90, 60)}


class Renderer:
    def __init__(self, world: World, scale: int = 3):
        self.world = world
        self.scale = scale
        self._static = {}
        self.trail = []
        try:
            self.font = ImageFont.truetype("DejaVuSansMono-Bold.ttf", 9 * scale)
            self.font_small = ImageFont.truetype("DejaVuSansMono.ttf", 6 * scale)
        except Exception:
            self.font = ImageFont.load_default()
            self.font_small = self.font

    def _static_room(self, ri: int) -> Image.Image:
        if ri in self._static:
            return self._static[ri]
        r = self.world.rooms[ri]
        W, H = r.w * 8, r.h * 8
        img = Image.new("RGB", (W, H))
        px = np.zeros((H, W, 3), np.uint8)
        t = np.linspace(0, 1, H)[:, None]
        for c in range(3):
            px[:, :, c] = (BG_TOP[c] * (1 - t) + BG_BOT[c] * t).astype(np.uint8)
        img = Image.fromarray(px)
        d = ImageDraw.Draw(img)
        # distant mountains (decor)
        rng = np.random.default_rng(ri + 7)
        for k in range(3):
            base = H * (0.55 + 0.12 * k)
            pts = [(0, H)]
            x = 0
            while x < W + 40:
                pts.append((x, base - rng.uniform(10, 40) * (1 - 0.25 * k)))
                x += rng.uniform(20, 50)
            pts.append((W, H))
            col = tuple(int(v) for v in (np.array(BG_TOP) * 0.6 + np.array(BG_BOT) * 0.4 + 10 * (k + 1)))
            d.polygon(pts, fill=col)
        tiles = r.tiles
        for ty in range(r.h):
            for tx in range(r.w):
                v = tiles[ty, tx]
                x0, y0 = tx * 8, ty * 8
                if v == T_SOLID:
                    d.rectangle([x0, y0, x0 + 7, y0 + 7], fill=ROCK)
                    if ty == 0 or tiles[ty - 1, tx] != T_SOLID:
                        d.line([x0, y0, x0 + 7, y0], fill=ROCK_EDGE)
                    if (tx * 7 + ty * 3) % 5 == 0:
                        d.point([(x0 + 2, y0 + 4), (x0 + 5, y0 + 2)], fill=ROCK_DARK)
                elif v == T_SPIKE_U:
                    for k in range(2):
                        d.polygon([(x0 + 4 * k, y0 + 7), (x0 + 4 * k + 2, y0 + 3), (x0 + 4 * k + 4, y0 + 7)], fill=SPIKE)
                elif v == T_SPIKE_D:
                    for k in range(2):
                        d.polygon([(x0 + 4 * k, y0), (x0 + 4 * k + 2, y0 + 4), (x0 + 4 * k + 4, y0)], fill=SPIKE)
                elif v == T_SPIKE_L:
                    for k in range(2):
                        d.polygon([(x0 + 7, y0 + 4 * k), (x0 + 3, y0 + 4 * k + 2), (x0 + 7, y0 + 4 * k + 4)], fill=SPIKE)
                elif v == T_SPIKE_R:
                    for k in range(2):
                        d.polygon([(x0, y0 + 4 * k), (x0 + 4, y0 + 4 * k + 2), (x0, y0 + 4 * k + 4)], fill=SPIKE)
                elif v == T_EXIT:
                    d.rectangle([x0, y0, x0 + 7, y0 + 7], fill=(70, 66, 70))
                    d.point([(x0 + 3, y0 + 3), (x0 + 4, y0 + 4)], fill=EXIT_C)
                elif v == T_SPRING:
                    d.rectangle([x0 - 2, y0 + 5, x0 + 9, y0 + 7], fill=(90, 90, 100))
                    d.rectangle([x0 - 2, y0 + 3, x0 + 9, y0 + 4], fill=SPRING_C)
        self._static[ri] = img
        return img

    def frame(self, batch: Batch, i: int = 0, hud: dict | None = None) -> np.ndarray:
        info = batch.info()[i]
        ents = batch.entities(i)
        ri = int(info[IF["room"]])
        r = self.world.rooms[ri]
        img = self._static_room(ri).copy()
        d = ImageDraw.Draw(img)
        # dynamic entities
        for k, e in enumerate(r.ents):
            typ, x0, y0, x1, y1, tx, ty = e
            if typ == T_REFILL:
                active = ents[k] <= 0
                cx, cy = tx * 8 + 4, ty * 8 + 4
                if active:
                    d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=ORB, outline=ORB_RING)
                else:
                    d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], outline=(80, 120, 120))
        for ty in range(r.h):
            for tx in range(r.w):
                if r.tiles[ty, tx] == T_CRUMBLE:
                    g = r.groups[ty, tx]
                    st = int(ents[MAX_ENT + g])
                    x0, y0 = tx * 8, ty * 8
                    if st == 2:
                        d.rectangle([x0, y0, x0 + 7, y0 + 7], outline=(90, 70, 60))
                    else:
                        jit = 1 if st == 1 and (batch.info()[i][IF["ep_frames"]] % 2) else 0
                        d.rectangle([x0 + jit, y0, x0 + 7 + jit, y0 + 7], fill=CRUMBLE_C)
                        d.line([x0 + 1 + jit, y0 + 2, x0 + 4 + jit, y0 + 5], fill=(110, 80, 50))
        # player
        x, y = int(info[IF["x"]]), int(info[IF["y"]])
        st = int(info[IF["state"]])
        fd = int(info[IF["facing_duck"]])
        facing = 1 if fd > 0 else -1
        duck = abs(fd) == 2
        dashes = int(info[IF["dashes"]])
        if st == ST_DASH:
            self.trail.append((x, y, facing, duck))
        else:
            self.trail = self.trail[-3:] if self.trail else []
            if self.trail:
                self.trail.pop(0)
        for k, (tx_, ty_, f_, du_) in enumerate(self.trail[-4:]):
            self._sprite(img, tx_, ty_, f_, du_, ghost=True)
        self._sprite(img, x, y, facing, duck, lamp=dashes > 0, climb=st == ST_CLIMB)
        big = img.resize((img.width * self.scale, img.height * self.scale), Image.NEAREST)
        if hud:
            dd = ImageDraw.Draw(big)
            txt = "  ".join(f"{k} {v}" for k, v in hud.items())
            dd.rectangle([0, 0, big.width, 12 * self.scale], fill=(0, 0, 0))
            dd.text((4 * self.scale, 1 * self.scale), txt, fill=(255, 255, 255), font=self.font)
        return np.asarray(big)

    def _sprite(self, img, x, y, facing, duck, lamp=True, climb=False, ghost=False):
        sp = DUCK_SPRITE if duck else SPRITE
        h = len(sp)
        px = img.load()
        for j, row in enumerate(sp):
            for i, ch in enumerate(row):
                if ch == ".":
                    continue
                ii = i if facing > 0 else 7 - i
                X, Y = x - 4 + ii, y - h + j
                if 0 <= X < img.width and 0 <= Y < img.height:
                    if ghost:
                        c = px[X, Y]
                        px[X, Y] = tuple(int(0.5 * c[k] + 0.5 * v) for k, v in enumerate((120, 200, 255)))
                    else:
                        px[X, Y] = PAL[ch]
        if not ghost:
            # helmet lamp: dash indicator
            lx = x + (2 if facing > 0 else -3)
            ly = y - h
            col = (255, 230, 80) if lamp else (90, 90, 100)
            for (dx, dy) in [(0, 0), (1, 0)]:
                X, Y = lx + dx, ly + dy
                if 0 <= X < img.width and 0 <= Y < img.height:
                    px[X, Y] = col


def write_mp4(frames, path, fps=60):
    import imageio.v2 as imageio
    H = max(f.shape[0] for f in frames)
    Wd = max(f.shape[1] for f in frames)
    H += H % 2
    Wd += Wd % 2
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=1,
                           ffmpeg_params=["-pix_fmt", "yuv420p"])
    for f in frames:
        if f.shape[0] != H or f.shape[1] != Wd:
            g = np.zeros((H, Wd, 3), np.uint8)
            g[: f.shape[0], : f.shape[1]] = f
            f = g
        w.append_data(f)
    w.close()
