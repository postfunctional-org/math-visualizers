"""Lyrics from an SRT, rendered as shapes the field can be composited against.

Text is not fed through a distance transform. PIL already rasterises glyphs
with coverage antialiasing, and it can stroke an outline of an exact width,
which is precisely the two masks the subject compositor needs -- and both are
better than a distance field would give, since a real SDF of type has to be
sampled finely enough not to round off the corners.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# See overlay.py: MATHVIZ_FONTS names the directory holding the display faces.
_FDIR = Path(os.environ.get("MATHVIZ_FONTS",
                            "~/Music/_asv/Ronald/fonts")).expanduser()
_STYLED = _FDIR / "styled"
_FALLBACK = Path("/usr/share/fonts/noto/NotoSans-Regular.ttf")
DEFAULT_FONT = (_STYLED / "Montserrat-ExtraBold.ttf"
                if (_STYLED / "Montserrat-ExtraBold.ttf").exists() else _FALLBACK)

# Suno transcribes the bracketed section tags as if they were sung
_TAG = re.compile(r"^\s*\[.*\]\s*$")
_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def _secs(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path, fixes=None, min_hold=1.1, max_hold=4.5, gap=0.12):
    """Cues as (start, end, text), cleaned up for display rather than reading.

    Three things the file needs before it can drive a picture:

    * section tags come through as cues -- they are directions, not lyrics
    * the sung end time is often a few hundred ms after the downbeat, which
      flashes on screen, so each line is held until the next one needs the
      space (bounded, so a line before a long instrumental does not sit there)
    * transcription slips get corrected from `fixes`
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        m = _TIME.search(block)
        if not m:
            continue
        body = "\n".join(ln for ln in block.splitlines()
                         if ln.strip() and not _TIME.search(ln)
                         and not ln.strip().isdigit())
        body = body.strip()
        if not body or _TAG.match(body):
            continue
        for wrong, right in (fixes or {}).items():
            body = body.replace(wrong, right)
        cues.append([_secs(*m.groups()[:4]), _secs(*m.groups()[4:]), body])

    cues.sort(key=lambda c: c[0])
    for i, cue in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else cue[1] + max_hold
        cue[1] = min(max(cue[1], cue[0] + min_hold, nxt - gap),
                     cue[0] + max_hold, nxt - gap if nxt > cue[0] else cue[1])
    return [tuple(c) for c in cues]


class Lyrics:
    """Turns the cue list into per-frame glyph masks for `subject`.

    `mask` is the filled letterform, `edge` its outline; both are functions of
    the frame's own variables, so they drop straight into a subject dict and
    the compositor treats type exactly like any other shape.
    """

    def __init__(self, srt, *, fixes=None, font=DEFAULT_FONT, height=0.13,
                 stroke=0.09, y=0.0, fade=0.30, width=0.82, cache=4):
        self.cues = parse_srt(srt, fixes=fixes)
        self.font_path = str(font)
        self.height, self.stroke_frac, self.y = height, stroke, y
        self.fade, self.width_frac = fade, width
        self._cache: dict = {}
        self._cache_max = cache

    # -- cue lookup -----------------------------------------------------
    def at(self, secs):
        """(text, alpha) for this moment; alpha eases the line in and out."""
        for start, end, body in self.cues:
            if start - self.fade <= secs <= end + self.fade:
                a_in = (secs - start + self.fade) / self.fade
                a_out = (end + self.fade - secs) / self.fade
                a = min(max(min(a_in, a_out), 0.0), 1.0)
                return body, a * a * (3 - 2 * a)
        return None, 0.0

    # -- rasterising ----------------------------------------------------
    def _render(self, body, shape):
        h, w = shape
        size = max(8, int(self.height * h))
        stroke = max(1, int(size * self.stroke_frac))
        font = ImageFont.truetype(self.font_path, size)
        d0 = ImageDraw.Draw(Image.new("L", (8, 8)))
        # shrink to fit rather than wrap: a lyric line broken mid-phrase reads
        # worse than the same line a little smaller
        limit = self.width_frac * w
        wide = d0.textlength(body, font=font)
        if wide > limit:
            size = max(8, int(size * limit / wide))
            stroke = max(1, int(size * self.stroke_frac))
            font = ImageFont.truetype(self.font_path, size)

        fill = Image.new("L", (w, h), 0)
        edge = Image.new("L", (w, h), 0)
        cx, cy = w // 2, int(h * (0.5 + self.y))
        ImageDraw.Draw(fill).text((cx, cy), body, font=font, fill=255,
                                  anchor="mm")
        dr = ImageDraw.Draw(edge)
        dr.text((cx, cy), body, font=font, fill=255, anchor="mm",
                stroke_width=stroke, stroke_fill=255)
        f = np.asarray(fill, np.float32) / 255.0
        e = np.clip(np.asarray(edge, np.float32) / 255.0 - f, 0.0, 1.0)
        return f, e

    def _get(self, body, shape):
        key = (body, shape)
        if key not in self._cache:
            if len(self._cache) >= self._cache_max:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = self._render(body, shape)
        return self._cache[key]

    # -- what a subject dict wants ---------------------------------------
    def mask(self, x, secs):
        body, a = self.at(float(np.min(secs)))
        if not body or a <= 0.004:
            return np.zeros(x.shape, np.float32)
        return self._get(body, x.shape)[0] * a

    def edge(self, x, secs):
        body, a = self.at(float(np.min(secs)))
        if not body or a <= 0.004:
            return np.zeros(x.shape, np.float32)
        return self._get(body, x.shape)[1] * a

    def subject(self, **extra):
        """A ready subject dict: `render(..., subject=lyr.subject(fill=...))`."""
        return dict(mask=self.mask, edge=self.edge, **extra)
