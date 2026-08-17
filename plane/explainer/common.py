"""Shared drawing helpers: palette, fonts, text, easing, compositing, Writer.

The palette is not chosen, it is computed. Every accent is `pg(c)` for some c
-- the exact color pretty_graph emits for that field value under the channel
formula the finale uses, (c, c+85, c+170) mod 255. So the explainer and the
footage it ends on are literally drawn from the same ramp.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30


def pg(c: int) -> tuple:
    """The color the renderer gives field value c under the finale's channels."""
    return tuple(int(v) % 255 for v in (c, c + 85, c + 170))


BLUE = pg(32)        # (32, 117, 202)
GREEN = pg(128)      # (128, 213, 43)
MAG = pg(192)        # (192, 22, 107)
LIME = pg(150)       # (150, 235, 65)
PINK = pg(224)       # (224, 54, 139)
# the calm act's rotated phase, sampled off the finished render at 84s
VIOLET = (168, 120, 216)

BG = (9, 8, 20)      # the blue family, taken down for text to sit on
INK = (238, 238, 248)
DIM = (146, 142, 174)

# Channels are states, so they always wear their own color; GOLD is reserved
# for annotation -- labels, arrows, highlights -- and never stands for a value.
CH = {"r": MAG, "g": GREEN, "b": BLUE}
GOLD = (255, 206, 92)

# See ../overlay.py: MATHVIZ_FONTS names the directory holding the display
# faces, which are not redistributable and so live outside the repo.
_FDIR = Path(os.environ.get("MATHVIZ_FONTS",
                            "~/Music/_asv/Ronald/fonts")).expanduser()
_STYLED = _FDIR / "styled"
_SANS = Path("/usr/share/fonts/noto/NotoSans-Regular.ttf")
_MONO = Path("/usr/share/fonts/noto/NotoSansMono-Regular.ttf")
_cache: dict = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _cache:
        path = {
            "title": _STYLED / "Anton-Regular.ttf",
            "head": _STYLED / "Montserrat-ExtraBold.ttf",
            "body": _STYLED / "Montserrat-SemiBold.ttf",
            "light": _FDIR / "Montserrat-Regular.ttf",
            "mono": _STYLED / "SourceCodePro-Bold.otf",
            "monolight": _STYLED / "SourceCodePro-Regular.otf",
        }[kind]
        if not path.exists():
            path = _MONO if kind.startswith("mono") else _SANS
        _cache[key] = ImageFont.truetype(str(path), size)
    return _cache[key]


def new_frame(color=BG) -> Image.Image:
    return Image.new("RGB", (W, H), color)


def text(d, xy, s, kind="body", size=40, fill=INK, anchor="la", alpha=1.0,
         spacing=0):
    """Draw text faded toward the background. Honors the horizontal anchor."""
    if alpha <= 0.004:
        return
    col = tuple(int(BG[i] + (fill[i] - BG[i]) * alpha) for i in range(3))
    f = font(kind, size)
    if not spacing:
        d.text(xy, s, font=f, fill=col, anchor=anchor)
        return
    x, y = xy
    widths = [d.textlength(ch, font=f) for ch in s]
    total = sum(widths) + spacing * (len(s) - 1)
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for ch, wd in zip(s, widths):
        d.text((x, y), ch, font=f, fill=col, anchor="l" + anchor[1])
        x += wd + spacing


def measure(s, kind="body", size=40, spacing=0) -> float:
    f = font(kind, size)
    img = Image.new("RGB", (8, 8))
    d = ImageDraw.Draw(img)
    if not spacing:
        return d.textlength(s, font=f)
    return sum(d.textlength(c, font=f) for c in s) + spacing * (len(s) - 1)


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def fade_edges(t, dur, up=0.4, down=0.4):
    return min(ease(t / up) if up else 1.0,
               ease((dur - t) / down) if down else 1.0)


def paste_array(img: Image.Image, arr: np.ndarray, x0: int, y0: int, alpha=1.0):
    """Alpha-composite an RGB block onto the canvas.

    Blends against what is already on the canvas, not toward BG: fading the
    source toward BG and pasting erases whatever is underneath, which stays
    invisible until two layers overlap and then wipes one out.
    """
    if alpha <= 0.004:
        return
    h, w = arr.shape[:2]
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + w, img.width), min(y0 + h, img.height)
    if x2 <= x1 or y2 <= y1:
        return
    sub = np.ascontiguousarray(arr[y1 - y0:y2 - y0, x1 - x0:x2 - x0])
    src = Image.fromarray(sub)
    box = (x1, y1, x2, y2)
    if alpha >= 0.999:
        img.paste(src, box)
    else:
        img.paste(Image.blend(img.crop(box), src, float(alpha)), box)


def frame_box(d, box, color=GOLD, width=3, alpha=1.0, radius=0):
    col = tuple(int(BG[i] + (color[i] - BG[i]) * alpha) for i in range(3))
    if radius:
        d.rounded_rectangle(box, radius=radius, outline=col, width=width)
    else:
        d.rectangle(box, outline=col, width=width)


def frames(dur, fps):
    return int(round(dur * fps))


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


def video_frames(path, start=0.0, duration=None, size=(W, H)):
    """Decode a clip to an iterator of RGB arrays."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"scale={size[0]}:{size[1]}", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-"]
    n = size[0] * size[1] * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            bufsize=n * 4)
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                return
            yield np.frombuffer(buf, np.uint8).reshape(size[1], size[0], 3)
    finally:
        proc.stdout.close()
        proc.wait()
