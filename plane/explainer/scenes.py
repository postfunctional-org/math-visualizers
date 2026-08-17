"""The scenes, each built to the exact length of the line it illustrates.

Every field on screen comes out of pretty_graph.render itself, at the same
pixel coordinates the tool uses, so the explainer can only ever show states
the real thing can produce. The numbers quoted in the narration are read back
out of those renders rather than written by hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pretty_graph as pgraph  # noqa: E402

from common import (BG, BLUE, CH, DIM, GOLD, GREEN, H, INK, LIME, MAG, PINK,  # noqa: E402
                    VIOLET, W, ease, fade_edges, frames, frame_box, measure,
                    new_frame, paste_array, text, video_frames)

# The tool's headline channel formula, and the one every number in the
# mechanism scene is taken from.
PLAIN = ["c % 255", "2c % 255", "3c % 255"]
# The finale's channels, which the palette is derived from.
PHASED = ["c % 255", "(c + 85) % 255", "(c + 170) % 255"]

PIXEL = (100, 50)  # the pixel the mechanism follows


def field(expr, channels=PLAIN, w=W, h=H, domain=None, variables=None):
    return pgraph.render(exprs=expr, channels=channels, width=w, height=h,
                         domain=domain, variables=variables)


def dim(arr, k):
    return (arr.astype(np.float32) * k).astype(np.uint8)


def mono_row(d, x, y, s, size, fill=INK, alpha=1.0, anchor="lm"):
    text(d, (x, y), s, "mono", size, fill, anchor, alpha)


# --------------------------------------------------------------------- title


def title(wr, dur, fps):
    n = frames(dur, fps)
    bg = field("x + y")
    for i in range(n):
        t = i / fps
        img = new_frame()
        # the field itself, held right back so the type reads over it
        paste_array(img, dim(bg, 0.30), 0, 0, min(1.0, ease(t / 1.2)))
        d = ImageDraw.Draw(img)
        text(d, (W // 2, H // 2 - 48), "PRETTY GRAPH", "title", 148, INK, "mm",
             ease((t - 0.3) / 0.9))
        text(d, (W // 2, H // 2 + 66),
             "AN EQUATION, EVALUATED AT EVERY POINT", "body", 34, GOLD, "mm",
             ease((t - 1.0) / 0.9), spacing=6)
        text(d, (W // 2, H // 2 + 128), "AND FED BY THE MUSIC", "body", 34,
             DIM, "mm", ease((t - 1.6) / 0.9), spacing=6)
        wr.add(img)


# ---------------------------------------------------------------------- hook


def hook(wr, dur, fps):
    """One concrete image: c = x + y, arriving as a wipe across the plane."""
    n = frames(dur, fps)
    pic = field("x + y")
    for i in range(n):
        t = i / fps
        img = new_frame()
        # sweep in along x, which is the axis the equation reads first
        g = int(ease(min(1.0, (t - 0.6) / (dur * 0.55))) * W)
        if g > 0:
            paste_array(img, pic[:, :g], 0, 0)
        d = ImageDraw.Draw(img)
        if g > 4:
            d.line([(g, 0), (g, H)], fill=GOLD, width=3)
        a = min(ease((t - 0.2) / 0.6), ease((dur - 0.4 - t) / 0.6))
        # a plate behind the equation so it reads over the field
        if a > 0.01:
            box = (W // 2 - 250, H - 168, W // 2 + 250, H - 68)
            img.paste(Image.blend(img.crop(box), Image.new(
                "RGB", (500, 100), BG), 0.82 * a), box)
            frame_box(d, box, GOLD, 2, a * 0.7)
        mono_row(d, W // 2, H - 118, "c = x + y", 58, INK, a, "mm")
        wr.add(img)


# ----------------------------------------------------------------- mechanism


def mechanism(wr, dur, fps):
    """One pixel, its two numbers, the answer, and the answer as a color."""
    n = frames(dur, fps)
    px, py = PIXEL
    pic = field("x + y")
    # every number below is read back out of the render, not asserted
    rgb = tuple(int(v) for v in pic[py, px])
    c_val = px + py
    assert rgb == (c_val % 255, (2 * c_val) % 255, (3 * c_val) % 255), rgb

    # Phase boundaries as fractions of the scene, not absolute seconds: the
    # narration is regenerated from time to time and its length moves by a
    # couple of seconds, which walks fixed cues out from under the words.
    P1, P2, P3 = 0.253 * dur, 0.452 * dur, 0.723 * dur
    ZOOM = 24                      # magnification of the pixel neighborhood
    half = 9                       # cells either side of the chosen pixel
    crop = pic[py - half:py + half + 1, px - half:px + half + 1]
    big = np.kron(crop, np.ones((ZOOM, ZOOM, 1), np.uint8))
    bw = big.shape[1]
    bx, by = 150, 300

    lines = [("R", "c mod 255", rgb[0]),
             ("G", "2c mod 255", rgb[1]),
             ("B", "3c mod 255", rgb[2])]

    for i in range(n):
        t = i / fps
        img = new_frame()
        d = ImageDraw.Draw(img)

        # ---- the zoomed neighborhood, with the pixel picked out ----------
        # Neighboring pixels differ by (1, 2, 3) here, so the block is a
        # smooth gradient and the cell structure has to be ruled on, or the
        # magnification reads as one flat square instead of many pixels.
        a_grid = ease((t - 0.3) / 1.0)
        paste_array(img, big, bx, by, a_grid)
        if a_grid > 0.1:
            gcol = tuple(int(BG[q] + (14 - BG[q]) * 0 + BG[q] * 0 + v * a_grid)
                         for q, v in enumerate((10, 9, 18)))
            for k in range(2 * half + 2):
                d.line([(bx + k * ZOOM, by), (bx + k * ZOOM, by + big.shape[0])],
                       fill=gcol, width=1)
                d.line([(bx, by + k * ZOOM), (bx + bw, by + k * ZOOM)],
                       fill=gcol, width=1)
            cx0 = bx + half * ZOOM
            cy0 = by + half * ZOOM
            frame_box(d, (cx0 - 1, cy0 - 1, cx0 + ZOOM + 1, cy0 + ZOOM + 1),
                      GOLD, 4, a_grid)
            # a leader from the cell out to its two numbers
            a_lead = min(a_grid, ease((t - 1.4) / 0.8))
            if a_lead > 0.02:
                lc = tuple(int(BG[q] + (GOLD[q] - BG[q]) * a_lead * 0.8)
                           for q in range(3))
                d.line([(cx0 + ZOOM, cy0 + ZOOM // 2), (960, 400)],
                       fill=lc, width=2)
            text(d, (bx + bw // 2, by - 34), "ONE PIXEL, MAGNIFIED", "body",
                 26, DIM, "mm", a_grid, spacing=4)

        # ---- its two numbers ---------------------------------------------
        a1 = ease((t - 1.4) / 0.8)
        cxr = 1010
        mono_row(d, cxr, 360, "x = 100", 62, GOLD, a1)
        mono_row(d, cxr, 440, "y =  50", 62, GOLD, min(a1, ease((t - 2.2) / 0.8)))

        # ---- the equation and the answer ---------------------------------
        a2 = ease((t - P1 + 1.2) / 0.9)
        mono_row(d, cxr, 560, "c = x + y", 62, INK, a2)
        a3 = ease((t - P1 + 0.2) / 0.9)
        mono_row(d, cxr, 640, f"c = {c_val}", 62, INK, a3)

        # ---- the answer as a color --------------------------------------
        for k, (name, form, val) in enumerate(lines):
            ak = ease((t - P2 - 0.9 * k) / 0.8)
            if ak <= 0.01:
                continue
            y = 748 + k * 74
            col = CH[name.lower()]
            mono_row(d, cxr, y, f"{name} = {form:<10s} =", 40, col, ak)
            mono_row(d, cxr + 500, y, f"{val:3d}", 40, col, ak, "rm")
            # a bar of the channel's own color, length = its value
            wbar = int(180 * val / 255)
            if wbar > 2:
                bar = np.full((24, wbar, 3), col, np.uint8)
                paste_array(img, bar, cxr + 530, y - 12, ak)

        a4 = ease((t - P2 - 2.9) / 0.9)
        if a4 > 0.01:
            sx, sy = cxr + 750, 726
            sw = np.full((196, 130, 3), rgb, np.uint8)
            paste_array(img, sw, sx, sy, a4)
            frame_box(d, (sx, sy, sx + 130, sy + 196), GOLD, 2, a4)
            text(d, (sx + 65, sy + 232), f"({rgb[0]},{rgb[1]},{rgb[2]})",
                 "mono", 28, INK, "mm", a4)

        # ---- carry the hook's picture across the cut ----------------------
        if t < 0.75:
            paste_array(img, pic, 0, 0, 1.0 - ease(t / 0.75))

        # ---- and now every point ------------------------------------------
        a5 = ease((t - P3) / 1.6)
        if a5 > 0.01:
            paste_array(img, pic, 0, 0, a5)
            npx = W * H
            cap = f"1920 x 1080  =  {npx:,} POINTS".replace(",", " ")
            a6 = min(a5, ease((t - P3 - 1.2) / 0.9))
            if a6 > 0.01:
                cw = int(measure(cap, "mono", 44)) + 80
                cx = W // 2 - cw // 2
                box = (cx, H - 148, cx + cw, H - 60)
                img.paste(Image.blend(img.crop(box), Image.new(
                    "RGB", (cw, 88), BG), 0.82 * a6), box)
                frame_box(d, box, GOLD, 2, a6 * 0.6)
            text(d, (W // 2, H - 104), cap, "mono", 44, INK, "mm", a6)
        wr.add(img)


# ---------------------------------------------------------------- variations


def variations(wr, dur, fps):
    """Four equations, four pictures, crossfading."""
    n = frames(dur, fps)
    D = [-1.78, 1.78, -1.0, 1.0]
    panels = [
        ("c = x + y", field("x + y")),
        ("c = x y / 400", field("x y / 400")),
        ("c = 900 r", field("900 r", domain=D)),
        ("c = 500 r + 260 sin(3 theta + 11 r)",
         field("500 r + 260 sin(3theta + 11r)", domain=D)),
    ]
    seg = dur / len(panels)
    for i in range(n):
        t = i / fps
        img = new_frame()
        k = min(int(t / seg), len(panels) - 1)
        local = t - k * seg
        # crossfade the previous panel out over the first 0.9s of this one
        if k > 0 and local < 0.9:
            paste_array(img, panels[k - 1][1], 0, 0)
            paste_array(img, panels[k][1], 0, 0, ease(local / 0.9))
        else:
            paste_array(img, panels[k][1], 0, 0)
        d = ImageDraw.Draw(img)
        a = min(ease((local - 0.35) / 0.5), ease((seg - local) / 0.45))
        label = panels[k][0]
        wdt = int(measure(label, "mono", 52)) + 80
        lx = W // 2 - wdt // 2
        box = (lx, H - 172, lx + wdt, H - 76)
        if a > 0.01:
            img.paste(Image.blend(img.crop(box), Image.new(
                "RGB", (wdt, 96), BG), 0.82 * a), box)
            frame_box(d, box, GOLD, 2, a * 0.7)
        mono_row(d, W // 2, H - 124, label, 52, INK, a, "mm")
        # ease down to black at the end rather than cutting: the next scene
        # opens dark, and a bright frame followed by a dark one is a flash
        out = 1.0 - ease((t - (dur - 0.45)) / 0.45)
        if out < 0.999:
            img.paste(Image.blend(Image.new("RGB", (W, H), BG), img, out))
        wr.add(img)


# --------------------------------------------------------------------- sound


def _bars(d, img, vals, x0, y0, bw, gap, hmax, alpha, color=None, labels=True,
          show_vals=True):
    """A row of band bars in the channel palette, bass to treble."""
    ramp = [BLUE, BLUE, GREEN, GREEN, LIME, PINK, MAG, MAG]
    for i, v in enumerate(vals):
        col = color or ramp[i % len(ramp)]
        hgt = max(2, int(hmax * float(v)))
        x = x0 + i * (bw + gap)
        blk = np.full((hgt, bw, 3), col, np.uint8)
        paste_array(img, blk, x, y0 - hgt, alpha)
        if labels:
            text(d, (x + bw // 2, y0 + 30), "{%d}" % (i + 1), "mono", 28, DIM,
                 "mm", alpha)
        if show_vals:
            text(d, (x + bw // 2, y0 - hgt - 26), f"{float(v):.2f}", "mono",
                 26, INK, "mm", alpha)


def sound(wr, dur, fps, aud):
    """Waveform, then spectrum, then eight bands with their real values."""
    n = frames(dur, fps)
    P1, P2 = 4.6, 9.4
    wave = aud["wave"]
    spec = aud["spec"]
    bands = aud["bands"]
    nb = bands.shape[1]

    wx0, wx1, wy = 240, W - 240, 470
    pts = len(wave)
    sx0 = 300
    sbw = (W - 600) // spec.shape[1]

    bw, gap = 128, 30
    bx0 = (W - (nb * bw + (nb - 1) * gap)) // 2

    for i in range(n):
        t = i / fps
        img = new_frame()
        d = ImageDraw.Draw(img)

        a_w = min(ease(t / 0.7), 1 - ease((t - P1) / 0.8))
        if a_w > 0.01:
            g = ease(min(1.0, t / (P1 * 0.75)))
            m = max(2, int(g * pts))
            xs = np.linspace(wx0, wx1, pts)
            ys = wy - wave * 200
            col = tuple(int(BG[q] + (BLUE[q] - BG[q]) * a_w) for q in range(3))
            d.line(list(zip(xs[:m], ys[:m])), fill=col, width=3, joint="curve")
            text(d, (W // 2, 250), "A SLICE OF SOUND", "head", 46, INK, "mm",
                 a_w, spacing=4)

        # the spectrum is fully gone before the bands arrive: crossfading them
        # in the same screen position stacks two headings on one another
        a_s = min(ease((t - P1) / 0.7), 1 - ease((t - P2 + 0.75) / 0.75))
        if a_s > 0.01:
            fr = min(int((t - P1) * fps), spec.shape[0] - 1)
            col = spec[max(fr, 0)]
            for j, v in enumerate(col):
                hgt = max(2, int(300 * v))
                shade = [BLUE, GREEN, LIME, PINK, MAG][
                    int(j / spec.shape[1] * 5)]
                blk = np.full((hgt, sbw - 4, 3), shade, np.uint8)
                paste_array(img, blk, sx0 + j * sbw, 700 - hgt, a_s)
            text(d, (W // 2, 250), "HOW MUCH OF EACH FREQUENCY", "head", 46,
                 INK, "mm", a_s, spacing=4)
            text(d, (sx0, 760), "BASS", "body", 28, DIM, "lm", a_s, spacing=3)
            text(d, (W - sx0, 760), "TREBLE", "body", 28, DIM, "rm", a_s,
                 spacing=3)

        a_b = ease((t - P2 - 0.1) / 0.7)
        if a_b > 0.01:
            fr = min(int((t - P2) * fps), bands.shape[0] - 1)
            _bars(d, img, bands[fr], bx0, 760, bw, gap, 330, a_b)
            text(d, (W // 2, 250), "EIGHT BANDS", "head", 46, INK, "mm", a_b,
                 spacing=4)
            text(d, (W // 2, 330), "EACH ONE A NUMBER BETWEEN 0 AND 1",
                 "body", 30, GOLD, "mm", min(a_b, ease((t - P2 - 1.0) / 0.8)),
                 spacing=4)
            text(d, (W // 2, 880), "THIRTY TIMES A SECOND", "body", 28, DIM,
                 "mm", min(a_b, ease((t - P2 - 2.2) / 0.8)), spacing=4)
        wr.add(img)


# ---------------------------------------------------------------------- link


def link(wr, dur, fps, aud):
    """The payoff: the band numbers become coefficients in the equation."""
    n = frames(dur, fps)
    bands = aud["bands"]
    naive = aud["naive"]
    P1, P2, P3 = 5.0, 9.5, 17.2   # equation, picture, caveat

    nb = bands.shape[1]
    EXPR = "({1}+{2}+{3}+{4})x + ({5}+{6}+{7}+{8})y"
    pw, ph = 1180, 664
    px0, py0 = (W - pw) // 2, 186

    def lerp(a, b, k):
        return a + (b - a) * k

    for i in range(n):
        t = i / fps
        fr = min(i, bands.shape[0] - 1)
        b = bands[fr]
        lo, hi = float(b[:4].sum()), float(b[4:].sum())
        img = new_frame()
        d = ImageDraw.Draw(img)
        # k moves the whole layout from "bars fill the frame" to "bars are a
        # readout under the picture"; everything positional interpolates on it
        k = ease((t - P2) / 1.1)

        bw = int(lerp(104, 54, k))
        gap = int(lerp(24, 12, k))
        hmax = int(lerp(300, 104, k))
        by = int(lerp(700, 1012, k))
        row_w = nb * bw + (nb - 1) * gap
        bx0 = int(lerp((W - row_w) // 2, 132, k))

        # ---- the picture ---------------------------------------------------
        if k > 0.01:
            vars_ = {f"_band{j + 1}": float(b[j]) for j in range(nb)}
            arr = field(EXPR, PLAIN, pw, ph, variables=vars_)
            paste_array(img, arr, px0, py0, k)
            frame_box(d, (px0 - 2, py0 - 2, px0 + pw + 2, py0 + ph + 2),
                      GOLD, 2, k * 0.5)

        # ---- the bars ------------------------------------------------------
        a_bars = ease(t / 0.6)
        # once shrunk, the {n} labels and the section label share a row,
        # so the per-bar labels go and the section label stays
        _bars(d, img, b, bx0, by, bw, gap, hmax, a_bars,
              show_vals=k < 0.45, labels=k < 0.5)
        if k > 0.3:
            text(d, (bx0, by + 30), "GRADED AGAINST THE FRAME", "body", 22,
                 DIM, "la", k, spacing=3)

        # ---- the equation, with its live coefficients ----------------------
        a_eq = ease((t - P1) / 0.9)
        if a_eq > 0.01:
            ey = int(lerp(830, 74, k))
            text(d, (W // 2, ey), EXPR, "mono", 42, INK, "mm", a_eq)
            text(d, (W // 2, ey + 60),
                 f"c = {lo:.2f} x  +  {hi:.2f} y", "mono", 50, GOLD, "mm",
                 min(a_eq, ease((t - P1 - 1.2) / 0.8)))
            if k < 0.4:
                a_lbl = min(a_eq, 1 - k / 0.4)
                text(d, (W // 2 - 320, ey + 128), "LOW FOUR", "body", 26,
                     BLUE, "mm", a_lbl, spacing=3)
                text(d, (W // 2 + 320, ey + 128), "HIGH FOUR", "body", 26,
                     MAG, "mm", a_lbl, spacing=3)

        # ---- the caveat, alongside the real bars at the same scale ---------
        a_cv = ease((t - P3) / 0.8)
        if a_cv > 0.01:
            nx0 = W - 132 - row_w
            _bars(d, img, naive[fr], nx0, by, bw, gap, hmax, a_cv,
                  color=DIM, labels=False, show_vals=False)
            text(d, (nx0, by + 30), "GRADED AGAINST SILENCE", "body", 22,
                 GOLD, "la", a_cv, spacing=3)
            text(d, (W - 132, by - hmax - 34), "every band rises together",
                 "light", 26, GOLD, "ra",
                 min(a_cv, ease((t - P3 - 1.5) / 0.8)))
        wr.add(img)


# -------------------------------------------------------------------- result


RESULT_DISSOLVE = 3.4   # how long the explanation takes to become the artifact


def result(wr, dur, fps, aud, footage, foot_at):
    """t enters the equation, then the explanation dissolves into the artifact.

    `foot_at` is the finale's start minus RESULT_DISSOLVE, so the footage runs
    straight on into the finale instead of replaying the seconds it just used.
    """
    n = frames(dur, fps)
    bands = aud["bands"]
    nb = bands.shape[1]
    src = video_frames(footage, foot_at, RESULT_DISSOLVE + 1.0, (W, H))
    pw, ph = 1280, 720
    px0, py0 = (W - pw) // 2, 300

    # t crossfading two geometries, rather than sliding one along. Added as a
    # phase term (`+ 3000t`) it only shifts the pattern -- the slider moves and
    # the picture does not visibly change, which undersells the whole point.
    # Weighting one field against another is also what the tool actually does
    # with t, and A is exactly the picture the previous scene ended on, so this
    # one opens where that one stopped and develops out of it.
    A = "({1}+{2}+{3}+{4})x + ({5}+{6}+{7}+{8})y"
    B = "1.9 r + 260 smoothstep(r / 70) sin(3 theta + 0.045 r)"
    EXPR = f"(1 - t) ({A}) + t ({B})"
    HOLD = 1.5                    # sit at t=0 long enough to read it first

    for i in range(n):
        t = i / fps
        fr = min(i, bands.shape[0] - 1)
        b = bands[fr]
        img = new_frame()
        d = ImageDraw.Draw(img)
        span = max(0.1, dur - RESULT_DISSOLVE - HOLD)
        tt = min(1.0, max(0.0, (t - HOLD) / span))   # the t being explained

        vars_ = {f"_band{k + 1}": float(b[k]) for k in range(nb)}
        vars_["t"] = float(tt)
        arr = field(EXPR, PLAIN, pw, ph, variables=vars_)
        paste_array(img, arr, px0, py0, 1.0)

        a0 = ease(t / 0.6)
        text(d, (W // 2, 86), "c  =  (1-t) A   +   t B", "mono", 48, INK,
             "mm", a0)

        # the slider reads as a mix between two named things, so the number
        # has something to be a proportion *of*
        bx0, bx1, by = 430, W - 430, 178
        d.line([(bx0, by), (bx1, by)], fill=DIM, width=4)
        xt = bx0 + (bx1 - bx0) * tt
        d.ellipse([xt - 12, by - 12, xt + 12, by + 12], fill=GOLD)
        text(d, (bx0, by + 40), "A  STRIPES", "body", 26, INK, "la", a0,
             spacing=4)
        text(d, (bx1, by + 40), "B  SPIRAL", "body", 26, INK, "ra", a0,
             spacing=4)
        text(d, (bx0, by + 82), f"(1-t) = {1 - tt:.2f}", "mono", 32, GOLD,
             "la", a0)
        text(d, (bx1, by + 82), f"t = {tt:.2f}", "mono", 32, GOLD, "ra", a0)

        # dissolve into the real thing
        k = ease((t - (dur - RESULT_DISSOLVE)) / RESULT_DISSOLVE)
        if k > 0.001:
            nxt = next(src, None)
            if nxt is not None:
                paste_array(img, nxt, 0, 0, k)
        wr.add(img)


# -------------------------------------------------------------------- finale


FIN_LABELS = [
    "c = 700 max(|x|, |y|)",
    "c = a x + b y",
    "c = 520 (d1 + d2)",
    "c = 430 r + 250 sin(3 theta + 11 r)",
    "c = 660 r + 320 sin(9 theta + 15 r - 3 secs)",
]
FIN_NAMES = ["RECTANGLES", "STRIPES", "ELLIPSES", "SPIRAL", "VORTEX"]


def finale(wr, dur, fps, footage, foot_at, tail_fade, cut, tail):
    """The artifact, with whichever equations are in play named on screen.

    Weights are the preset's own crossfade weights, recomputed here from the
    same expression, so a label can only be up while that movement is actually
    contributing.
    """
    n = frames(dur, fps)
    src = video_frames(footage, foot_at, dur + 1.0, (W, H))
    for i in range(n):
        t = i / fps
        img = new_frame()
        arr = next(src, None)
        if arr is None:
            arr = np.zeros((H, W, 3), np.uint8)
        secs = foot_at + t
        q = (len(FIN_LABELS) - 1) * min(max((secs - cut) / tail, 0.0), 1.0)
        weights = [ease(1 - abs(q - k)) for k in range(len(FIN_LABELS))]

        # fade the whole frame out under the end card
        vis = 1.0 - ease((t - (dur - tail_fade)) / tail_fade)
        paste_array(img, arr, 0, 0, vis)
        d = ImageDraw.Draw(img)

        opening = ease(t / 1.0)
        y = H - 236
        for k, wgt in enumerate(weights):
            if wgt <= 0.02:
                continue
            # the label fades on the movement's own crossfade weight, but
            # gamma-lifted: at the midpoint both sit at 0.5 and neither is
            # readable against the footage
            a = (wgt ** 0.6) * vis * opening
            eq_w = int(measure(FIN_LABELS[k], "mono", 38))
            nm_w = int(measure(FIN_NAMES[k], "body", 24, spacing=3))
            # the name lives inside the plate too, or it sits unreadable on
            # whatever the footage happens to be doing behind it
            plate_w = eq_w + nm_w + 96
            box = (70, y, 70 + plate_w, y + 70)
            img.paste(Image.blend(img.crop(box), Image.new(
                "RGB", (plate_w, 70), BG), 0.82 * a), box)
            text(d, (98, y + 35), FIN_LABELS[k], "mono", 38, INK, "lm", a)
            text(d, (98 + eq_w + 40, y + 35), FIN_NAMES[k], "body", 24, GOLD,
                 "lm", a * 0.9, spacing=3)
            y += 84
        wr.add(img)


# ------------------------------------------------------------------ end card


def endcard(wr, dur, fps):
    n = frames(dur, fps)
    bg = field("500 r + 260 sin(3theta + 11r)", PHASED,
               domain=[-1.78, 1.78, -1.0, 1.0])
    for i in range(n):
        t = i / fps
        img = new_frame()
        paste_array(img, dim(bg, 0.26), 0, 0)
        d = ImageDraw.Draw(img)
        a = fade_edges(t, dur, 0.8, 1.0)
        text(d, (W // 2, H // 2 - 96), "ONE EQUATION", "title", 116, INK,
             "mm", a)
        text(d, (W // 2, H // 2 + 4), "EVALUATED AT EVERY POINT", "body", 40,
             GOLD, "mm", a, spacing=5)
        text(d, (W // 2, H // 2 + 92),
             "WITH THE MUSIC AMONG ITS VARIABLES", "body", 34, DIM, "mm",
             min(a, ease((t - 0.8) / 0.9)), spacing=5)
        wr.add(img)
