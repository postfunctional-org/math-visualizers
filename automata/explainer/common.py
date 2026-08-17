"""Shared drawing helpers for the explainer: palette, fonts, cells, easing."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 60

# Palette lifted from the visualizer's own ramp so the explainer and the
# footage it ends on look like one piece.
BG = (8, 6, 16)
INK = (238, 236, 248)
DIM = (140, 132, 168)
CYAN = (24, 208, 214)
MAG = (236, 62, 158)
GOLD = (255, 206, 92)
VIOLET = (150, 96, 232)
CELL_ON = (240, 238, 250)
CELL_OFF = (30, 26, 46)

# The display faces are not redistributable, so they live outside the repo.
# Point MATHVIZ_FONTS at a directory holding them to match the rendered videos;
# without it every lookup lands on the fallback and the scenes still render.
_FDIR = Path(os.environ.get("MATHVIZ_FONTS",
                            "~/Music/_asv/Ronald/fonts")).expanduser()
_STYLED = _FDIR / "styled"
_MONO = Path("/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Semibold.otf")
_SANS = Path("/usr/share/fonts/noto/NotoSans-Regular.ttf")
_cache: dict = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _cache:
        path = {
            "title": _STYLED / "Anton-Regular.ttf",
            "head": _STYLED / "Montserrat-ExtraBold.ttf",
            "body": _STYLED / "Montserrat-SemiBold.ttf",
            "light": _FDIR / "Montserrat-Regular.ttf",
        }.get(kind)
        if kind == "mono":
            path = _MONO if _MONO.exists() else Path(
                "/usr/share/fonts/noto/NotoSansMono-Light.ttf")
        if path is None or not path.exists():
            path = _SANS
        _cache[key] = ImageFont.truetype(str(path), size)
    return _cache[key]


def new_frame() -> Image.Image:
    return Image.new("RGB", (W, H), BG)


def text(d: ImageDraw.ImageDraw, xy, s, kind="body", size=40, fill=INK,
         anchor="la", alpha=1.0, spacing=0):
    """Draw text, optionally faded toward the background."""
    if alpha <= 0.004:
        return
    col = tuple(int(BG[i] + (fill[i] - BG[i]) * alpha) for i in range(3))
    f = font(kind, size)
    if spacing:
        # manual letter-spacing for the bit strings
        x, y = xy
        widths = [d.textlength(c, font=f) for c in s]
        total = sum(widths) + spacing * (len(s) - 1)
        # honour the horizontal anchor: the spacing path used to ignore "r",
        # so right-anchored labels ran rightwards from their anchor instead of
        # ending at it, and collided with whatever was to their right
        if anchor[0] == "m":
            x -= total / 2
        elif anchor[0] == "r":
            x -= total
        for c, wdt in zip(s, widths):
            d.text((x, y), c, font=f, fill=col, anchor="l" + anchor[1])
            x += wdt + spacing
        return
    d.text(xy, s, font=f, fill=col, anchor=anchor)


def ease(t: float) -> float:
    """Smoothstep, clamped."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def fade_in(t, dur, up=0.4):
    return ease(t / up) if up > 0 else 1.0


def fade_edges(t, dur, up=0.4, down=0.4):
    return min(ease(t / up) if up else 1.0,
               ease((dur - t) / down) if down else 1.0)


# --------------------------------------------------------------- automaton


def rule_table(rule: int) -> np.ndarray:
    """lut[i] for neighbourhood i = 4*left + 2*self + right."""
    return np.array([(rule >> i) & 1 for i in range(8)], np.uint8)


def evolve(rule: int, width: int, gens: int, seed=None) -> np.ndarray:
    """Rows of an elementary CA, zero boundary. seed=None -> single centre cell."""
    lut = rule_table(rule)
    row = np.zeros(width, np.uint8)
    if seed is None:
        row[width // 2] = 1
    else:
        row[:] = seed
    out = np.empty((gens, width), np.uint8)
    out[0] = row
    for g in range(1, gens):
        left = np.roll(row, 1)
        right = np.roll(row, -1)
        left[0] = 0
        right[-1] = 0
        row = lut[(left << 2) | (row << 1) | right]
        out[g] = row
    return out


def cells_to_array(rows: np.ndarray, cell: int, on=CELL_ON, off=CELL_OFF):
    """Expand a cell grid straight to an RGB array (vectorised)."""
    col = np.where(rows[..., None] == 1, np.array(on, np.uint8),
                   np.array(off, np.uint8)).astype(np.uint8)
    return np.kron(col, np.ones((cell, cell, 1), np.uint8))


def paste_array(img: Image.Image, arr: np.ndarray, x0: int, y0: int, alpha=1.0):
    """Alpha-composite an RGB block onto the canvas.

    Blends against what is already there, not against the background: fading
    the source toward BG instead silently *erases* anything underneath, which
    is invisible until two layers overlap and then wipes one of them out.
    Image.blend keeps it at C speed and touches only the pasted region.
    """
    if alpha <= 0.004:
        return
    h, w = arr.shape[:2]
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + w, W), min(y0 + h, H)
    if x2 <= x1 or y2 <= y1:
        return
    sub = np.ascontiguousarray(arr[y1 - y0:y2 - y0, x1 - x0:x2 - x0])
    src = Image.fromarray(sub)
    box = (x1, y1, x2, y2)
    if alpha >= 0.999:
        img.paste(src, box)
    else:
        img.paste(Image.blend(img.crop(box), src, float(alpha)), box)


def glow_rect(d, box, colour, width=3, alpha=1.0):
    col = tuple(int(BG[i] + (colour[i] - BG[i]) * alpha) for i in range(3))
    d.rectangle(box, outline=col, width=width)


class Writer:
    """Pipe RGB frames to ffmpeg."""

    def __init__(self, path, fps=FPS, crf=16):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(fps), "-i", "pipe:0", "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def add(self, img):
        self.p.stdin.write(np.asarray(img, np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
