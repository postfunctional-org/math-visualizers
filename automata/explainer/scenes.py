"""The scenes, each built to the exact length of the line it illustrates."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from common import (BG, CELL_OFF, CELL_ON, CYAN, DIM, GOLD, H, INK, MAG, VIOLET,
                    W, cells_to_array, ease, evolve, fade_edges, font,
                    new_frame, paste_array, rule_table, text)

# neighbourhoods in the conventional display order, 111 first
ORDER = [7, 6, 5, 4, 3, 2, 1, 0]


def _nbhd_cells(i):
    return np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1]], np.uint8)


def _blend(c, a):
    return tuple(int(BG[q] + (c[q] - BG[q]) * a) for q in range(3))


def draw_triple(d, x, y, code, cell, gap=5, alpha=1.0, outline=(70, 64, 96)):
    """Three separated cells, so the arrangement is legible at a glance."""
    for k in range(3):
        on = (code >> (2 - k)) & 1
        x0 = x + k * (cell + gap)
        d.rectangle([x0, y, x0 + cell, y + cell],
                    fill=_blend(CELL_ON if on else CELL_OFF, alpha),
                    outline=_blend(outline, alpha), width=2)


def draw_cell(d, x, y, on, cell, alpha=1.0, colour=None):
    d.rectangle([x, y, x + cell, y + cell],
                fill=_blend(colour or (CELL_ON if on else CELL_OFF), alpha),
                outline=_blend((70, 64, 96), alpha), width=2)


def frames(dur, fps):
    return int(round(dur * fps))


# ------------------------------------------------------------------- title


def title(wr, dur, fps):
    n = frames(dur, fps)
    rows = evolve(30, 481, 260)
    block = cells_to_array(rows, 4, on=(56, 44, 92), off=BG)
    for i in range(n):
        t = i / fps
        img = new_frame()
        grow = int(ease(t / (dur * 0.85)) * rows.shape[0]) * 4
        if grow > 0:
            paste_array(img, block[:grow], (W - block.shape[1]) // 2, 120, 0.9)
        d = ImageDraw.Draw(img)
        a = ease((t - 0.3) / 0.9)
        text(d, (W // 2, H // 2 - 40), "WOLFRAM AUTOMATA", "title", 132,
             INK, "mm", a)
        text(d, (W // 2, H // 2 + 62), "SIMPLE RULES · COMPLEX BEHAVIOUR · "
             "AND A WAY TO HEAR THEM", "body", 30, DIM, "mm",
             ease((t - 1.1) / 0.9), spacing=3)
        wr.add(img)


# -------------------------------------------------------------------- hook


def hook(wr, dur, fps):
    """A single cell, then rule 30 filling the screen."""
    n = frames(dur, fps)
    gens, wid, cell = 330, 641, 3
    rows = evolve(30, wid, gens)
    block = cells_to_array(rows, cell, on=CELL_ON, off=BG)
    x0 = (W - wid * cell) // 2
    y0 = 120
    caps = [(0.5, "ONE CELL"), (2.6, "ONE RULE"), (4.8, "APPLIED OVER AND OVER")]
    for i in range(n):
        t = i / fps
        img = new_frame()
        # ease so the first few rows are readable, then accelerate away
        g = int(ease(min(1.0, t / (dur * 0.80)) ** 0.9) * gens)
        g = max(g, 1)
        paste_array(img, block[:g * cell], x0, y0)
        d = ImageDraw.Draw(img)
        cur = [c for c in caps if t >= c[0]]
        if cur:
            tc, sctxt = cur[-1]
            a = min(ease((t - tc) / 0.45), ease((dur - 0.25 - t) / 0.5))
            text(d, (W // 2, H - 90), sctxt, "head", 52, GOLD, "mm", a, spacing=6)
        wr.add(img)


# -------------------------------------------------------------------- rule


def rule_scene(wr, dur, fps, rule=30, cues=None):
    """The mechanism: window of three, eight arrangements, eight bits.

    `cues` are the seconds at which the picture moves on, measured off the
    narration itself (see narration.py). The defaults are what the first
    narrator's timings worked out to, and are what you get if the alignment
    files are missing.
    """
    n = frames(dur, fps)
    lut = rule_table(rule)
    bits = "".join(str(lut[i]) for i in ORDER)
    P1, P2, P3 = cues or (6.0, 14.0, 18.5)
    P4 = dur

    # a short, varied row so the sliding window produces visibly different
    # answers rather than a run of identical ones
    rng = np.random.default_rng(5)
    wid, cell, gap = 21, 58, 6
    top = (rng.random(wid) < 0.45).astype(np.uint8)
    lft = np.roll(top, 1); lft[0] = 0
    rgt = np.roll(top, -1); rgt[-1] = 0
    bot = lut[(lft << 2) | (top << 1) | rgt]
    step = cell + gap
    rx0 = (W - wid * step) // 2
    ry0, ry1 = 400, 400 + 3 * cell

    cw = 224
    tx0 = (W - 8 * cw) // 2
    dcell = 52

    run = evolve(rule, 641, 320)
    run_block = cells_to_array(run, 3, on=CELL_ON, off=BG)

    for i in range(n):
        t = i / fps
        img = new_frame()
        d = ImageDraw.Draw(img)

        if t < P1:
            a = fade_edges(t, P1, 0.4, 0.5)
            text(d, (W // 2, 130), "THE RULE LOOKS AT THREE CELLS",
                 "head", 46, INK, "mm", a)
            k = int(min(1.0, max(0.0, (t - 0.9) / (P1 - 2.0)) ) * (wid - 3))
            for j in range(wid):
                draw_cell(d, rx0 + j * step, ry0, top[j], cell, a)
            for j in range(k + 1):
                if t > 0.9:
                    draw_cell(d, rx0 + (j + 1) * step, ry1, bot[j + 1], cell, a)
            if t > 0.9:
                bx = rx0 + k * step
                d.rectangle([bx - 7, ry0 - 7, bx + 3 * step - gap + 7, ry0 + cell + 7],
                            outline=_blend(GOLD, a), width=4)
                mx = bx + (3 * step - gap) // 2
                d.line([mx, ry0 + cell + 16, mx, ry1 - 14], fill=_blend(GOLD, a), width=4)
                d.polygon([(mx - 10, ry1 - 22), (mx + 10, ry1 - 22), (mx, ry1 - 6)],
                          fill=_blend(GOLD, a))
            text(d, (W // 2, 720), "a cell and its two neighbours decide the cell below",
                 "body", 34, DIM, "mm", a)

        elif t < P2:
            u = t - P1
            a = fade_edges(u, P2 - P1, 0.4, 0.5)
            text(d, (W // 2, 130), "EIGHT POSSIBLE ARRANGEMENTS",
                 "head", 46, INK, "mm", a)
            for j, code in enumerate(ORDER):
                aj = min(a, ease((u - 0.5 - j * 0.72) / 0.4))
                if aj <= 0.01:
                    continue
                cx = tx0 + j * cw
                tw = 3 * dcell + 2 * 5
                draw_triple(d, cx + (cw - tw) // 2, 420, code, dcell, 5, aj)
                mx = cx + cw // 2
                d.line([mx, 484, mx, 536], fill=_blend(DIM, aj), width=3)
                d.polygon([(mx - 8, 528), (mx + 8, 528), (mx, 542)],
                          fill=_blend(DIM, aj))
                draw_cell(d, mx - dcell // 2, 552, lut[code], dcell, aj)
            text(d, (W // 2, 720), "for each one the rule answers: black, or white?",
                 "body", 34, DIM, "mm", min(a, ease((u - 1.0) / 0.6)))

        elif t < P3:
            u = t - P2
            a = fade_edges(u, P3 - P2, 0.35, 0.45)
            text(d, (W // 2, 130), "EIGHT ANSWERS — EIGHT BITS",
                 "head", 46, INK, "mm", a)
            for j, code in enumerate(ORDER):
                cx = tx0 + j * cw
                tw = 3 * dcell + 2 * 5
                draw_triple(d, cx + (cw - tw) // 2, 300, code, dcell, 5, a)
                mx = cx + cw // 2
                draw_cell(d, mx - dcell // 2, 400, lut[code], dcell, a)
                aj = min(a, ease((u - 0.4 - j * 0.15) / 0.3))
                text(d, (mx, 486), bits[j], "mono", 74, CYAN, "ma", aj)
            ab = ease((u - 2.1) / 0.7)
            text(d, (W // 2, 640), bits, "mono", 104, CYAN, "ma", min(a, ab),
                 spacing=16)
            text(d, (W // 2, 800), "read as a number", "body", 34, DIM, "mm",
                 min(a, ease((u - 2.8) / 0.5)))

        else:
            u = t - P3
            a = ease(u / 0.4)
            text(d, (W // 2, 70), bits, "mono", 60, CYAN, "ma", a, spacing=12)
            text(d, (W // 2, 158), f"RULE {rule}", "title", 96, GOLD, "ma", a)
            span = max(P4 - P3 - 1.0, 0.5)
            g = int(min(1.0, max(0.0, (u - 0.7) / span) ** 1.2) * run.shape[0])
            if g:
                paste_array(img, run_block[:g * 3], (W - 641 * 3) // 2, 300, a)
        wr.add(img)


# --------------------------------------------------------------------- zoo


def zoo(wr, dur, fps):
    """Three rules, three characters."""
    picks = [(90, "SIERPINSKI TRIANGLE", None),
             (184, "TRAFFIC FLOW", "random"),
             (110, "TURING COMPLETE", "random")]
    each = dur / len(picks)
    rng = np.random.default_rng(7)
    wid, cell, gens = 641, 3, 300
    for rule, label, seed in picks:
        s = None if seed is None else (rng.random(wid) < 0.42).astype(np.uint8)
        rows = evolve(rule, wid, gens, seed=s)
        block = cells_to_array(rows, cell, on=CELL_ON, off=BG)
        n = frames(each, fps)
        for i in range(n):
            t = i / fps
            a = fade_edges(t, each, 0.45, 0.45)
            img = new_frame()
            g = int(min(1.0, (t / (each * 0.8)) ** 1.25) * gens)
            if g:
                paste_array(img, block[:g * cell], (W - wid * cell) // 2, 250, a)
            d = ImageDraw.Draw(img)
            text(d, (W // 2, 100), f"RULE {rule}", "title", 88, GOLD, "mm", a)
            text(d, (W // 2, 178), label, "body", 34, CYAN, "mm", a, spacing=5)
            wr.add(img)


# --------------------------------------------------------------------- fft


def _spectrum(mag, nb):
    """Collapse an FFT magnitude column into nb log-spaced bands, 0..1."""
    idx = np.geomspace(2, len(mag) - 1, nb + 1).astype(int)
    out = np.array([mag[idx[i]:max(idx[i + 1], idx[i] + 1)].mean()
                    for i in range(nb)])
    return out


def fft_scene(wr, dur, fps, aud, cues=None):
    """Waveform -> sum of tones -> spectrum."""
    n = frames(dur, fps)
    P1, P2 = cues or (4.6, 9.4)
    y_mid = 470
    wave = aud["wave"]
    spec = aud["spec"]
    nb = spec.shape[1]

    for i in range(n):
        t = i / fps
        img = new_frame()
        d = ImageDraw.Draw(img)

        if t < P1:
            a = fade_edges(t, P1, 0.4, 0.4)
            text(d, (W // 2, 120), "SOUND IS A WAVE", "head", 44, INK, "mm", a)
            k = int(t / P1 * (len(wave) - 1400))
            seg = wave[k:k + 1400]
            xs = np.linspace(260, W - 260, len(seg))
            ys = y_mid - seg * 260
            d.line(list(zip(xs.tolist(), ys.tolist())), fill=CYAN, width=3,
                   joint="curve")
            text(d, (W // 2, 760), "pressure over time", "body", 32, DIM, "mm", a)

        elif t < P2:
            u = t - P1
            a = fade_edges(u, P2 - P1, 0.4, 0.4)
            text(d, (W // 2, 120), "ANY WAVE IS A SUM OF PURE TONES",
                 "head", 44, INK, "mm", a)
            xs = np.linspace(300, W - 300, 900)
            ph = t * 2.2
            comps = [(1.0, 0.34, CYAN), (2.0, 0.20, MAG), (3.5, 0.12, GOLD)]
            tot = np.zeros_like(xs)
            for j, (f, amp, col) in enumerate(comps):
                aj = min(a, ease((u - 0.3 - j * 0.6) / 0.4))
                y = np.sin(np.linspace(0, f * 6.283, len(xs)) + ph) * amp
                tot += y
                yy = 300 + j * 105 - y * 150
                if aj > 0.01:
                    c = tuple(int(BG[q] + (col[q] - BG[q]) * aj) for q in range(3))
                    d.line(list(zip(xs.tolist(), yy.tolist())), fill=c, width=3,
                           joint="curve")
            asum = min(a, ease((u - 2.2) / 0.5))
            if asum > 0.01:
                c = tuple(int(BG[q] + (INK[q] - BG[q]) * asum) for q in range(3))
                d.line(list(zip(xs.tolist(), (700 - tot * 150).tolist())),
                       fill=c, width=4, joint="curve")
                text(d, (W // 2, 830), "add them up", "body", 32, DIM, "mm", asum)

        else:
            u = t - P2
            a = fade_edges(u, dur - P2, 0.4, 0.35)
            text(d, (W // 2, 120), "THE FOURIER TRANSFORM SPLITS IT BACK APART",
                 "head", 42, INK, "mm", a)
            k = min(int(t * fps), spec.shape[0] - 1)
            col = spec[k]
            bw = (W - 520) / nb
            for j in range(nb):
                v = float(col[j])
                hgt = 18 + v * 430
                x = 260 + j * bw
                frac = j / max(nb - 1, 1)
                cc = tuple(int(CYAN[q] + (MAG[q] - CYAN[q]) * frac) for q in range(3))
                cc = tuple(int(BG[q] + (cc[q] - BG[q]) * a) for q in range(3))
                d.rectangle([x + 4, 700 - hgt, x + bw - 6, 700], fill=cc)
            text(d, (330, 750), "BASS", "body", 30, DIM, "la", a, spacing=4)
            text(d, (W - 330, 750), "TREBLE", "body", 30, DIM, "ra", a, spacing=4)
            text(d, (W // 2, 840), "how much of each frequency, right now",
                 "body", 32, DIM, "mm", a)
        wr.add(img)


# -------------------------------------------------------------------- link


def link_scene(wr, dur, fps, aud, cues=None):
    """Six bands -> six free bits -> the rule number, driving a live automaton.

    A rule has eight bits, but two are pinned: bit 0 (000 -> 0) keeps vacuum
    empty and bit 7 (111 -> 0) stops solid blocks growing. Only the middle six
    are free, which is why six bands and not eight. The assembled number is
    shown with the fixed ends dimmed so the arithmetic is visible.
    """
    n = frames(dur, fps)
    P1, P2 = cues or (6.4, 11.6)
    bands = aud["bands"]
    nb = bands.shape[1]
    thr = 0.5

    wid, cell = 601, 3
    hist = np.zeros((250, wid), np.uint8)
    row = np.zeros(wid, np.uint8)
    row[wid // 2] = 1
    rng = np.random.default_rng(3)

    for i in range(n):
        t = i / fps
        img = new_frame()
        d = ImageDraw.Draw(img)
        k = min(i, bands.shape[0] - 1)
        col = bands[k]
        bits = (col > thr).astype(int)
        # band j drives bit j+1, exactly as wolfram_vis.py does
        rule = int(sum(int(b) << (j + 1) for j, b in enumerate(bits)))

        lut = rule_table(rule)
        left = np.roll(row, 1); left[0] = 0
        right = np.roll(row, -1); right[-1] = 0
        row = lut[(left << 2) | (row << 1) | right]
        if not row.any() or rng.random() < 0.02:
            row[wid // 2] = 1
        hist = np.roll(hist, -1, axis=0)
        hist[-1] = row

        head_a = fade_edges(t, dur, 0.4, 0.3)
        if t < P1:
            text(d, (W // 2, 100), "TWO BITS ARE FIXED — SIX ARE FREE",
                 "head", 44, INK, "mm", head_a)
        elif t < P2:
            text(d, (W // 2, 100), "ASK EACH BAND: ARE YOU LOUD?",
                 "head", 44, INK, "mm", head_a)
        else:
            text(d, (W // 2, 100), "THE BITS ARE THE RULE NUMBER",
                 "head", 44, INK, "mm", head_a)

        bw = 168
        bx0 = (W - nb * bw) // 2
        base = 470
        for j in range(nb):
            v = float(col[j])
            hgt = 12 + v * 250
            x = bx0 + j * bw
            hot = v > thr
            cc = _blend(GOLD if hot else VIOLET, head_a)
            d.rectangle([x + 20, base - hgt, x + bw - 30, base], fill=cc)
            if t > P1 - 0.6:
                ab = min(head_a, ease((t - (P1 - 0.6) - j * 0.10) / 0.35))
                text(d, (x + bw // 2 - 5, base + 24), str(bits[j]), "mono", 54,
                     GOLD if hot else DIM, "ma", ab)
        ty = base - (12 + thr * 250)
        for xx in range(bx0 - 190, bx0 + nb * bw - 24, 26):
            d.line([xx, ty, xx + 13, ty], fill=(90, 84, 120), width=2)
        text(d, (bx0 - 214, ty), "LOUD", "body", 26, DIM, "rm", head_a, spacing=3)
        text(d, (W // 2, base + 108), "BASS", "body", 24, DIM, "mm", 0)
        text(d, (bx0 + 34, base + 96), "BASS", "body", 24, DIM, "la", head_a,
             spacing=2)
        text(d, (bx0 + nb * bw - 44, base + 96), "TREBLE", "body", 24, DIM, "ra",
             head_a, spacing=2)

        if t >= P2:
            a2 = ease((t - P2) / 0.5)
            # the full eight-bit rule, fixed ends dimmed
            full = "0" + "".join(str(bits[j]) for j in range(nb - 1, -1, -1)) + "0"
            fsz, sp = 62, 16
            fnt = font("mono", fsz)
            wdt = [d.textlength(c, font=fnt) for c in full]
            total = sum(wdt) + sp * (len(full) - 1)
            x = W // 2 - 250 - total / 2
            for idx, c in enumerate(full):
                fixed = idx in (0, len(full) - 1)
                d.text((x, 626), c, font=fnt, anchor="la",
                       fill=_blend((92, 86, 118) if fixed else CYAN, a2))
                x += wdt[idx] + sp
            text(d, (W // 2 - 250, 700), "the two ends never change",
                 "body", 24, DIM, "ma", a2, spacing=2)
            text(d, (W // 2 + 300, 640), f"RULE {rule:3d}", "title", 78, GOLD,
                 "ma", a2)
            g = min(hist.shape[0], int((t - P2) / max(dur - P2, 0.5)
                                       * hist.shape[0]) + 1)
            blk = cells_to_array(hist[-g:], cell, on=CELL_ON, off=BG)
            paste_array(img, blk, (W - wid * cell) // 2, 770, a2)
        wr.add(img)


# ------------------------------------------------------------------ result


def result_scene(wr, dur, fps, aud):
    """Unroll the line of cells into the mandala the visualizer actually draws."""
    n = frames(dur, fps)
    R = 165          # rings; chunky enough that a ring reads *as* a ring
    L = R + 1
    RING = 6         # pixels per ring
    # Rule 110 propagates *leftward*, so seeded at cell 0 against the
    # reflecting boundary it can never spread and the mandala collapses to its
    # axes. Rule 22 spreads and sits near 35% density, which shows structure.
    rule = 22
    lut = rule_table(rule)
    rng = np.random.default_rng(11)

    hist = np.zeros((R + 1, L), np.uint8)
    row = np.zeros(L, np.uint8)
    row[0] = 1

    def step(row):
        left = np.empty_like(row); left[0] = row[1]; left[1:] = row[:-1]
        right = np.empty_like(row); right[:-1] = row[1:]; right[-1] = 0
        out = lut[(left << 2) | (row << 1) | right]
        # seed the centre only sometimes: a cell that is always alive paints a
        # permanent hard crosshair down the axes of the mandala
        if rng.random() < 0.30:
            out[0] = 1
        if not out.any():
            out[0] = 1
        return out

    # pre-run so the strip is already full when the scene opens
    for _ in range(R + 1):
        row = step(row)
        hist = np.roll(hist, 1, axis=0)
        hist[0] = row

    cy, cx = H // 2, W // 2
    dy = np.arange(H - cy)[:, None]
    dx = np.arange(W - cx)[None, :]
    r_map = np.minimum(np.maximum(dy, dx) // RING, R)
    o_map = np.minimum(np.minimum(dy, dx) // RING, R)
    # bright core falling away outward, so the newest rings read as the source
    fall = (0.22 + 0.78 * np.exp(-2.6 * r_map / R))[..., None]
    ramp_t = (r_map / R)[..., None]
    tint = (np.array(GOLD) * (1 - ramp_t) + np.array(VIOLET) * ramp_t)

    strip_cell = 3
    for i in range(n):
        t = i / fps
        row = step(row)
        hist = np.roll(hist, 1, axis=0)
        hist[0] = row

        img = new_frame()
        blend = ease((t - 2.0) / 3.2)

        if blend < 0.999:
            strip = hist[:200]
            blk = cells_to_array(strip, strip_cell, on=CELL_ON, off=BG)
            paste_array(img, blk, (W - L * strip_cell) // 2, 300, 1 - blend)

        if blend > 0.001:
            quad = hist[r_map, o_map][..., None]
            q = np.clip(np.array(BG) + (tint * fall - np.array(BG)) * quad,
                        0, 255).astype(np.uint8)
            full = np.empty((H, W, 3), np.uint8)
            full[cy:, cx:] = q
            full[cy:, :cx] = q[:, ::-1]
            full[:cy] = full[cy:][::-1]
            paste_array(img, full, 0, 0, blend)

        d = ImageDraw.Draw(img)
        a = fade_edges(t, dur, 0.4, 0.6)
        text(d, (W // 2, 80), "EACH GENERATION IS A RING", "head", 46, INK,
             "mm", min(a, ease((t - 0.3) / 0.6)))
        text(d, (W // 2, H - 90), "mirrored eight ways · one ring per moment "
             "of the song", "body", 34, DIM, "mm", min(a, ease((t - 5.2) / 0.8)))
        wr.add(img)


# ---------------------------------------------------------------- end card


def endcard(wr, dur, fps):
    n = frames(dur, fps)
    rows = evolve(110, 481, 240)
    block = cells_to_array(rows, 4, on=(56, 44, 92), off=BG)
    for i in range(n):
        t = i / fps
        img = new_frame()
        paste_array(img, block, (W - block.shape[1]) // 2, 120, 0.75)
        d = ImageDraw.Draw(img)
        a = fade_edges(t, dur, 0.9, 1.0)
        text(d, (W // 2, H // 2 - 30), "ONE LINE OF CELLS", "title", 104, INK,
             "mm", a)
        text(d, (W // 2, H // 2 + 60), "FOLLOWING A NUMBER THE MUSIC IS WRITING",
             "body", 32, GOLD, "mm", a, spacing=4)
        wr.add(img)
