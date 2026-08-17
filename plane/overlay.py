"""Title cards and a live equation/values overlay for rendered videos.

Everything here draws *over* footage that is already busy and fully saturated,
so the two rules it follows are: put a scrim behind anything that has to be
read, and keep the ink to white, dim white and one accent. Color would
compete with the field; it never wins.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The display faces are not redistributable, so they live outside the repo.
# Point MATHVIZ_FONTS at a directory holding them to match the rendered videos;
# without it every lookup lands on the fallback and the pictures still render.
_FDIR = Path(os.environ.get("MATHVIZ_FONTS",
                            "~/Music/_asv/Ronald/fonts")).expanduser()
_STYLED = _FDIR / "styled"
_FALLBACK = Path("/usr/share/fonts/noto/NotoSans-Regular.ttf")
_cache: dict = {}

INK = (242, 242, 248)
DIM = (168, 166, 186)
ACCENT = (255, 206, 92)


def font(kind: str, size: int):
    key = (kind, size)
    if key not in _cache:
        path = {
            "title": _STYLED / "Anton-Regular.ttf",
            "head": _STYLED / "Montserrat-ExtraBold.ttf",
            "body": _STYLED / "Montserrat-SemiBold.ttf",
            "mono": _STYLED / "SourceCodePro-Bold.otf",
            "monolight": _STYLED / "SourceCodePro-Regular.otf",
        }[kind]
        if not path.exists():
            path = _FALLBACK
        _cache[key] = ImageFont.truetype(str(path), size)
    return _cache[key]


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _text(d, xy, s, kind, size, fill, anchor, alpha, spacing=0):
    if alpha <= 0.004:
        return
    col = (*fill, int(255 * min(alpha, 1.0)))
    f = font(kind, size)
    if not spacing:
        d.text(xy, s, font=f, fill=col, anchor=anchor)
        return
    x, y = xy
    widths = [d.textlength(c, font=f) for c in s]
    total = sum(widths) + spacing * (len(s) - 1)
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for c, wd in zip(s, widths):
        d.text((x, y), c, font=f, fill=col, anchor="l" + anchor[1])
        x += wd + spacing


def _measure(s, kind, size, spacing=0):
    f = font(kind, size)
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    if not spacing:
        return d.textlength(s, font=f)
    return sum(d.textlength(c, font=f) for c in s) + spacing * (len(s) - 1)


class Overlay:
    """Draws the cards and the readout onto each frame.

    `lines` are the static equation rows. `values` is a callable given the
    frame's variables, returning (name, text) pairs -- have it call the same
    helper the field does, so the numbers on screen are the numbers that were
    used rather than a second implementation of them.
    """

    def __init__(self, title=None, subtitle=None, end_title=None,
                 end_subtitle=None, lines=(), values=None, credit=None,
                 title_in=1.2, title_hold=6.0, title_out=1.6,
                 end_len=7.0, end_dim=0.30, hud_from=None, hud_fade=1.5,
                 hud=True):
        self.title, self.subtitle = title, subtitle
        self.end_title, self.end_subtitle = end_title, end_subtitle
        self.lines, self.values, self.credit = list(lines), values, credit
        self.title_in, self.title_hold, self.title_out = title_in, title_hold, title_out
        self.end_len, self.end_dim = end_len, end_dim
        self.hud_fade, self.hud = hud_fade, hud
        # the readout waits for the title to clear unless told otherwise
        self.hud_from = (title_in + title_hold + title_out + 0.5
                         if hud_from is None else hud_from)

    # -- pieces ---------------------------------------------------------
    def _scrim(self, img, height, strength):
        """A soft gradient along the bottom, so the readout has something to
        sit on without boxing it in."""
        if strength <= 0.004:
            return
        w, h = img.size
        ramp = np.linspace(0.0, strength, height)[:, None] ** 1.4
        band = np.asarray(img.crop((0, h - height, w, h)), np.float32)
        band *= (1.0 - ramp)[..., None]
        img.paste(Image.fromarray(band.astype(np.uint8)), (0, h - height))

    def _band_scrim(self, img, mid, height, strength):
        """Darken a horizontal band with a smooth falloff, for type to sit on."""
        if strength <= 0.004:
            return
        w, h = img.size
        y0, y1 = max(0, mid - height // 2), min(h, mid + height // 2)
        if y1 <= y0:
            return
        u = np.linspace(-1.0, 1.0, y1 - y0)[:, None]
        fall = np.cos(np.clip(u, -1, 1) * np.pi / 2) ** 1.5
        band = np.asarray(img.crop((0, y0, w, y1)), np.float32)
        band *= (1.0 - strength * fall)[..., None]
        img.paste(Image.fromarray(band.astype(np.uint8)), (0, y0))

    def _cards(self, img, t, dur):
        """Returns (draw layer, end-card alpha); scrims go straight on img."""
        S = self._S
        a_in = ease((t - self.title_in) / 1.4)
        a_out = 1.0 - ease((t - self.title_in - self.title_hold) / self.title_out)
        a = min(a_in, a_out)
        w, h = img.size
        e = ease((t - (dur - self.end_len)) / (self.end_len * 0.45))
        # the scrim has to go on the image before the text layer is composited,
        # or it darkens the type along with the field
        if self.title and a > 0.004:
            self._band_scrim(img, h // 2, S(420), 0.55 * a)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        if self.title and a > 0.004:
            _text(d, (w // 2, h // 2 - S(40)), self.title, "title", S(132),
                  INK, "mm", a)
            if self.subtitle:
                _text(d, (w // 2, h // 2 + S(62)), self.subtitle, "body",
                      S(32), ACCENT, "mm",
                      min(a, ease((t - self.title_in - 0.7) / 1.2)),
                      spacing=S(6))

        # end card: the footage dims under it rather than cutting to black
        if e > 0.004:
            if self.end_title:
                _text(d, (w // 2, h // 2 - S(30)), self.end_title, "title",
                      S(116), INK, "mm", e)
            if self.end_subtitle:
                _text(d, (w // 2, h // 2 + S(58)), self.end_subtitle, "body",
                      S(30), ACCENT, "mm",
                      min(e, ease((t - (dur - self.end_len) - 0.8) / 1.2)),
                      spacing=S(5))
            if self.credit:
                _text(d, (w // 2, h - S(90)), self.credit, "monolight", S(24),
                      DIM, "mm", e * 0.9)
        return layer, d, e

    def _readout(self, img, d, tt, variables, alpha):
        """Bars for the spectrum, the equation, and where we are in the track."""
        if not self.hud or alpha <= 0.004:
            return
        S = self._S
        w, h = img.size
        bands = np.asarray(variables.get("bands", []), float)

        # ---- the spectrum, bottom left --------------------------------
        if len(bands) > 1:
            bw, gap, hmax = S(22), S(9), S(64)
            x0, base = S(84), h - S(96)
            for i, v in enumerate(bands[1:]):
                hgt = max(2, int(hmax * float(np.clip(v, 0, 1))))
                x = x0 + i * (bw + gap)
                d.rectangle([x, base - hgt, x + bw, base],
                            fill=(*INK, int(200 * alpha)))
                d.rectangle([x, base - hmax, x + bw, base],
                            outline=(*DIM, int(70 * alpha)), width=1)
            _text(d, (x0, base + S(26)), "SPECTRUM", "body", S(18), DIM, "la",
                  alpha * 0.8, spacing=S(4))
            _text(d, (x0 + (len(bands) - 1) * (bw + gap) - gap, base + S(26)),
                  f"{{0}} {float(bands[0]):.2f}", "monolight", S(18), ACCENT,
                  "ra", alpha * 0.9)

        # ---- the equation, bottom right -------------------------------
        y = h - S(96) - S(34) * (len(self.lines) - 1)
        for line in self.lines:
            _text(d, (w - S(84), y), line, "mono", S(26), INK, "ra", alpha * 0.95)
            y += S(34)
        if self.values:
            txt = "   ".join(f"{k} {v}" for k, v in self.values(variables))
            _text(d, (w - S(84), h - S(58)), txt, "monolight", S(24), ACCENT,
                  "ra", alpha * 0.95)

        # ---- where we are, as a hairline across the very bottom -------
        bar = max(2, S(4))
        d.rectangle([0, h - bar, w, h - 1], fill=(*DIM, int(50 * alpha)))
        d.rectangle([0, h - bar, int(w * tt), h - 1],
                    fill=(*ACCENT, int(210 * alpha)))

    # -- entry point ----------------------------------------------------
    def apply(self, arr: np.ndarray, t: float, dur: float, tt: float,
              variables: dict) -> np.ndarray:
        img = Image.fromarray(arr)
        # every size is authored against 1080p and scaled from there, so the
        # overlay is the same design at any output size instead of overflowing
        self._scale = img.width / 1920.0
        hud = min(ease((t - self.hud_from) / self.hud_fade),
                  1.0 - ease((t - (dur - self.end_len)) / (self.end_len * 0.35)))
        if self.hud:
            self._scrim(img, self._S(220), 0.66 * hud)

        if self.end_len > 0:  # dim the field so the end card owns the frame
            e0 = ease((t - (dur - self.end_len)) / (self.end_len * 0.45))
            if e0 > 0.004:
                img.paste(Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)),
                                      float(e0 * (1.0 - self.end_dim))))
        layer, d, _ = self._cards(img, t, dur)
        self._readout(img, d, tt, variables, hud)
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
        return np.asarray(img, np.uint8)

    def _S(self, v) -> int:
        return max(1, int(round(v * getattr(self, "_scale", 1.0))))
