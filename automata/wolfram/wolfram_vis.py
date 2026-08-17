"""Wolfram-automaton music visualizer.

An elementary cellular automaton is driven by the audio: seven log-spaced FFT
bands each own one bit of the 8-bit Wolfram rule number, so the rule the
automaton is running *is* the spectrum of the moment.

Geometry: pixel (dy, dx) is mapped to ring r = max(|dy|,|dx|) and cell
o = |min-axis|. Each video frame the automaton takes one step, the new
generation is drawn at r = 0 and every older generation moves one ring
outward. That gives four sectors radiating from the centre (plus the diagonal
mirror -> an 8-fold mandala), and the automaton's own light cone expands at
exactly the same rate as the rings, so the pattern fills the frame perfectly.

Each generation also remembers the colour and brightness of the audio frame
that produced it, so the image is a literal timeline of the song radiating
outward from the centre.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import librosa
import numpy as np

# ---------------------------------------------------------------------------
# audio analysis
# ---------------------------------------------------------------------------

# Bands 0..5 drive rule bits 1..6. The two outer bits are pinned to 0:
#   bit 0 (000 -> 0) keeps vacuum empty, else the whole plane strobes;
#   bit 7 (111 -> 0) keeps solid blocks from growing, which is what separates
#   the interesting class-3/4 rules (18 22 30 54 60 90 102 110 122 126 ...)
#   from the ones that just flood the frame with a solid diamond.
N_BANDS = 6
BAND_LO, BAND_HI = 40.0, 16000.0
N_FFT = 2048


@dataclass
class Analysis:
    fps: int
    n_frames: int
    bands: np.ndarray  # (N_BANDS, T) normalised 0..1
    rms: np.ndarray  # (T,) normalised 0..1
    centroid: np.ndarray  # (T,) normalised 0..1
    flux: np.ndarray  # (T,) normalised 0..1  (onset strength)
    beats: np.ndarray  # bool (T,)
    onsets: np.ndarray  # bool (T,)
    drops: np.ndarray  # bool (T,)
    tempo: float


def _norm(x: np.ndarray, lo_pct=8.0, hi_pct=97.0) -> np.ndarray:
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def analyze(path: str, fps: int, offset: float, duration: float | None) -> Analysis:
    sr = 48000  # divides evenly by common fps, so hop == exactly one video frame
    if sr % fps:
        raise SystemExit(f"fps {fps} does not divide {sr}; use 20/24/25/30/48/50/60")
    hop = sr // fps

    y, _ = librosa.load(path, sr=sr, mono=True, offset=offset, duration=duration)
    n_frames = int(len(y) // hop)

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=hop, center=True))[:, :n_frames]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    edges = np.geomspace(BAND_LO, BAND_HI, N_BANDS + 1)
    raw = np.empty((N_BANDS, n_frames), dtype=np.float32)
    for i in range(N_BANDS):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not m.any():  # degenerate band -> nearest bin
            m = np.zeros_like(freqs, bool)
            m[np.argmin(np.abs(freqs - edges[i]))] = True
        raw[i] = librosa.amplitude_to_db(S[m].mean(axis=0), ref=np.max)

    # Absolute band levels are all dominated by overall loudness, so every bit
    # would flip together and the rule would just track the volume envelope.
    # Grading each band against the frame's own mean turns the bits into
    # spectral *shape*, which is what actually varies from moment to moment.
    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack(
        [_norm(0.78 * shape[i] + 0.22 * loud) for i in range(N_BANDS)]
    ).astype(np.float32)

    rms = _norm(librosa.amplitude_to_db(S.mean(axis=0), ref=np.max), 5, 99)
    centroid = _norm(
        np.log2(np.maximum(librosa.feature.spectral_centroid(S=S, sr=sr)[0], 20.0))
    )

    # percussive component gives much cleaner transients than the full mix
    y_perc = librosa.effects.percussive(y, margin=3.0)
    oenv = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)[:n_frames]
    flux = _norm(oenv, 20, 98)

    tempo, beat_f = librosa.beat.beat_track(
        onset_envelope=oenv, sr=sr, hop_length=hop, units="frames", trim=False
    )
    onset_f = librosa.onset.onset_detect(
        onset_envelope=oenv, sr=sr, hop_length=hop, units="frames", backtrack=False
    )
    beats = np.zeros(n_frames, bool)
    onsets = np.zeros(n_frames, bool)
    beats[beat_f[beat_f < n_frames]] = True
    onsets[onset_f[onset_f < n_frames]] = True

    # drops: bass energy jumping well above its recent local average
    bass = bands[:2].mean(axis=0)
    short = _movavg(bass, int(0.25 * fps))
    long = _movavg(bass, int(2.5 * fps))
    jump = short - long
    drops = np.zeros(n_frames, bool)
    thr = max(0.12, float(np.percentile(jump, 97)))
    cool = int(1.6 * fps)
    last = -10**9
    for t in np.flatnonzero(jump > thr):
        if t - last >= cool:
            drops[t] = True
            last = t

    return Analysis(
        fps=fps,
        n_frames=n_frames,
        bands=bands,
        rms=rms.astype(np.float32),
        centroid=centroid.astype(np.float32),
        flux=flux.astype(np.float32),
        beats=beats,
        onsets=onsets,
        drops=drops,
        tempo=float(np.atleast_1d(tempo)[0]),
    )


def _movavg(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, n)
    k = np.ones(n, np.float32) / n
    return np.convolve(x, k, mode="same")


# ---------------------------------------------------------------------------
# colour
# ---------------------------------------------------------------------------

RAMP_POINTS = [  # (position, R, G, B) -- teal -> indigo -> violet -> magenta -> gold
    (0.00, 12, 60, 92),
    (0.14, 20, 130, 150),
    (0.28, 40, 60, 190),
    (0.44, 110, 34, 205),
    (0.60, 190, 40, 200),
    (0.74, 244, 54, 120),
    (0.86, 255, 130, 50),
    (0.94, 255, 214, 96),
    (1.00, 255, 252, 236),
]


def build_ramp(n=256) -> np.ndarray:
    pos = np.array([p[0] for p in RAMP_POINTS])
    cols = np.array([p[1:] for p in RAMP_POINTS], np.float32) / 255.0
    x = np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, cols[:, c]) for c in range(3)], axis=1).astype(
        np.float32
    )


# ---------------------------------------------------------------------------
# automaton
# ---------------------------------------------------------------------------

# Fallbacks used only when the audio-derived rule is degenerate (dies out or
# floods). Classic class-3/4 rules that stay interesting indefinitely.
FALLBACK_RULES = [30, 90, 110, 54, 22, 60, 102, 62, 26, 122, 126, 18]


def rule_lut(rule: int) -> np.ndarray:
    return np.array([(rule >> i) & 1 for i in range(8)], np.uint8)


def step(row: np.ndarray, lut: np.ndarray, reflect_right: bool = False) -> np.ndarray:
    """One CA step on a half-line with a reflecting boundary at cell 0.

    The reflection matches the visual mirror of the mandala, so the automaton's
    dynamics are consistent with what the geometry shows.
    """
    left = np.empty_like(row)
    left[0] = row[1]  # reflect
    left[1:] = row[:-1]
    right = np.empty_like(row)
    right[:-1] = row[1:]
    # In flythrough mode the last cell sits on the frame diagonal, which is
    # also a mirror line, so it reflects too; in mandala mode the row just runs
    # off the corner of the screen.
    right[-1] = row[-2] if reflect_right else 0
    return lut[(left << 2) | (row << 1) | right]


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


@dataclass
class Geometry:
    age_map: np.ndarray  # (h/2, w/2) int32 -- generation age shown at this pixel
    cell_map: np.ndarray  # (h/2, w/2) int32 -- which automaton cell
    fall: np.ndarray  # (h/2, w/2, 1) float32 -- static brightness by depth
    n_ages: int  # oldest age still on screen
    n_cells: int  # cells per generation
    cy: int
    cx: int
    reflect_right: bool
    spectral_seed: bool  # may the spectrum be planted across the whole row?


def build_maps(w: int, h: int, args) -> Geometry:
    """Index maps for the bottom-right quadrant; the rest is mirrored.

    The full frame has both a horizontal and a vertical mirror by construction,
    so only (h/2 x w/2) pixels ever need to be gathered. Both modes hand the
    renderer the same two lookups -- which generation, and which cell -- so
    everything downstream is mode-agnostic.
    """
    cy, cx = h // 2, w // 2
    dy = np.arange(h - cy, dtype=np.int32)[:, None]
    dx = np.arange(w - cx, dtype=np.int32)[None, :]
    far = np.maximum(dy, dx)  # Chebyshev radius: which square ring
    near = np.minimum(dy, dx)  # position along that ring

    if not args.tunnel:
        # Flat mandala: one ring per generation, so a cell is only visible once
        # the rings have carried it out that far.
        age = far // args.scale
        cell = near // args.scale
        A = int(age.max())
        rr = (age / max(A, 1)).astype(np.float32)
        fall = (0.52 + 0.48 * np.exp(-1.9 * rr)) * (1.0 - 0.36 * rr**2.0)
        return Geometry(age.astype(np.int32), cell.astype(np.int32),
                        fall[..., None].astype(np.float32), A, A + 1, cy, cx,
                        False, False)

    # Flythrough: age is mapped to screen radius by r/R = (age/A)**power, so
    # generations creep out of the vanishing point and then rush past the edge.
    # Inverting it gives age from radius. Because every generation is now drawn
    # across the *whole* ring rather than being cropped to a light cone, the
    # cell axis is a normalised position from the axes (cell 0) to the diagonal
    # (last cell) -- all cells are visible at every depth, at every age.
    A = max(8, int(args.tunnel_depth * args.fps))
    L = args.tunnel_cells
    R = float(far.max())
    rr = (far / R).astype(np.float32)
    age = np.rint(np.clip(rr ** (1.0 / args.tunnel_power), 0, 1) * A)
    cell = np.rint(near / np.maximum(far, 1) * (L - 1))
    # depth fog: far end of the corridor sits back, the near walls read bright
    fall = (0.16 + 0.84 * rr**0.6) * (1.0 - 0.22 * rr**4)
    return Geometry(age.astype(np.int32), cell.astype(np.int32),
                    fall[..., None].astype(np.float32), A, L, cy, cx, True, True)


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def render(a: Analysis, args) -> None:
    w, h, fps = args.width, args.height, a.fps
    geo = build_maps(w, h, args)
    r_map, o_map, cy, cx = geo.age_map, geo.cell_map, geo.cy, geo.cx
    A = geo.n_ages  # oldest generation still on screen
    L = geo.n_cells  # cells per generation
    N = A + 1  # generations kept alive
    DEAD = N  # extra all-zero slot for ages older than the video

    hist = np.zeros((N + 1, L), np.uint8)
    tint = np.zeros((N + 1, 3), np.float32)
    ramp = build_ramp()

    fall_map = geo.fall
    # faint cold floor so the evacuated wedges read as depth rather than as a
    # dead panel; too low to register as light, enough to hold the shape
    floor = args.floor * fall_map * ramp[28]

    radii = np.arange(A + 1, dtype=np.int64)
    # one seeding site per band, spread from the axes out to the diagonal
    band_pos = np.rint(
        (np.arange(N_BANDS) + 0.5) / N_BANDS * (L - 1)
    ).astype(np.int64)

    rng = np.random.default_rng(0xB3115)
    row = np.zeros(L, np.uint8)
    row[0] = 1
    if args.prefill:
        row = (rng.random(L) < 0.25).astype(np.uint8)
    rule = 90
    lut = rule_lut(rule)
    last_change = -10**9
    fallback_i = 0
    min_hold = int(args.min_hold * fps)
    max_hold = int(args.max_hold * fps)
    pop_hist: list[int] = []

    frame = np.empty((h, w, 3), np.float32)
    n = a.n_frames
    bloom_size = (max(1, w // 4), max(1, h // 4))

    # Outro: stop feeding the automaton so the pattern drains outward and the
    # centre empties, then fade down and hold an end card. `-shortest` would
    # truncate the card, so the audio is padded with silence and the output
    # length is set explicitly instead.
    clear_f = int(args.outro_clear * fps)
    fade_f = int(args.outro_fade * fps)
    outro_f = int(args.outro * fps)
    if outro_f and outro_f < clear_f + fade_f:
        outro_f = clear_f + fade_f
    total_secs = (n + outro_f) / fps

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-ss", str(args.start), *(["-t", str(args.duration)] if args.duration else []),
        "-i", args.audio,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-af", "apad",
        "-t", f"{total_secs:.3f}",
        args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    t0 = time.time()
    rules_used: list[int] = []
    # `g` counts automaton generations (== rings), `t` indexes the audio. With
    # --prefill the automaton runs N generations on the first audio frame so the
    # mandala is already full when the video starts, instead of growing in.
    warm = N if args.prefill else 0
    for g in range(warm + n + outro_f):
        outro_i = g - warm - n  # >= 0 once the audio has run out
        t = min(max(0, g - warm), n - 1)
        b = a.bands[:, t]

        # ---- rule from the spectrum -----------------------------------
        bits = b > args.band_thresh
        candidate = int(sum(int(v) << (i + 1) for i, v in enumerate(bits)))

        held = g - last_change
        commit = False
        if outro_i >= 0:
            commit = False  # freeze the rule; nothing is being fed any more
        elif g < warm:
            # the warm-up sees one frozen audio frame, so cycle rules by hand
            if g % 45 == 0:
                candidate = FALLBACK_RULES[(g // 45) % len(FALLBACK_RULES)]
                commit = True
        elif held >= min_hold and (a.beats[t] or a.drops[t]) and candidate != rule:
            commit = True
        elif held >= max_hold:
            commit = True

        # degenerate? (died out, or flooded the plane)
        pop = int(row.sum())
        pop_hist.append(pop)
        if len(pop_hist) > 16:
            pop_hist.pop(0)
        if outro_i < 0 and len(pop_hist) == 16 and held > fps // 2:
            mp = float(np.mean(pop_hist))
            if mp < 1.5 or mp > 0.93 * L:
                candidate = FALLBACK_RULES[fallback_i % len(FALLBACK_RULES)]
                fallback_i += 1
                commit = True
                pop_hist.clear()

        if commit and candidate != rule:
            rule, lut, last_change = candidate, rule_lut(candidate), g
        if warm <= g and outro_i < 0:
            rules_used.append(rule)

        # ---- step + seed ------------------------------------------------
        # Cell j of a generation only becomes visible once the rings have
        # carried it out to radius j, so seeding far from the centre would show
        # up j frames late. All injection therefore happens in the innermost
        # cells and the automaton itself carries it outward.
        row = step(row, lut, geo.reflect_right)
        if outro_i >= 0:
            # nothing seeded from here on: every new generation is empty, so
            # the surviving pattern rides the rings outward and the centre
            # opens up into black
            row[:] = 0
        elif g < warm:
            if rng.random() < 0.5:  # keep the warm-up from settling into a fixed point
                row[: max(4, L // 40)] |= (rng.random(max(4, L // 40)) < 0.4)
        else:
            # Many rules (112, 108, ...) march everything outward and would
            # empty the centre. A stochastic core keeps it fed; making it
            # probabilistic rather than constant also stops the centre cell
            # from painting a permanent hard crosshair down the axes.
            core = max(3, L // 120)
            p = 0.10 + 0.55 * a.rms[t]
            row[:core] |= (rng.random(core) < p).astype(np.uint8)
            if geo.spectral_seed:
                # No light-cone crop in the corridor -- every cell shows at
                # every depth -- so each band can be planted at its own spot on
                # the wall: bass by the axes, treble out at the diagonals.
                row[band_pos[bits]] = 1
            if a.onsets[t] or a.drops[t] or a.flux[t] > 0.72:
                row[0] = 1
                row[:N_BANDS] |= bits.astype(np.uint8)  # seed *is* the spectrum
        if a.drops[t] and outro_i < 0:
            k = max(6, L // 24)
            row[:k] |= (rng.random(k) < 0.55).astype(np.uint8)
        if not row.any() and outro_i < 0:
            row[0] = 1

        # ---- colour of this generation ----------------------------------
        # slow drift across the ramp over the whole track so the piece travels
        # through the palette instead of sitting in one hue the whole time
        c = 0.05 + 0.90 * (0.72 * a.centroid[t] + 0.28 * a.flux[t])
        c += 0.22 * (t / max(n - 1, 1)) - 0.11
        if a.drops[t]:
            c = min(1.0, c + 0.30)
        col = ramp[int(np.clip(c, 0, 1) * 255)]
        # weight rms hard so quiet passages actually read as quiet and the
        # loud ones lift, instead of the whole track sitting at one level
        bright = 0.22 + 1.30 * a.rms[t] + 0.55 * a.flux[t]
        if a.beats[t]:
            bright *= 1.18
        if a.drops[t]:
            bright *= 1.5

        slot = g % N
        hist[slot] = row
        tint[slot] = 0.0 if outro_i >= 0 else col * bright

        if g < warm:
            continue

        # ---- gather + mirror --------------------------------------------
        rowlut = np.where(radii <= g, (g - radii) % N, DEAD)
        rows = rowlut[r_map]
        quad = hist[rows, o_map][..., None] * tint[rows]
        quad *= fall_map
        quad += floor

        frame[cy:, cx:] = quad
        frame[cy:, :cx] = quad[:, ::-1]
        frame[:cy] = frame[cy:][::-1]

        # ---- bloom + tonemap ---------------------------------------------
        if args.bloom > 0:
            small = cv2.resize(frame, bloom_size, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), args.bloom_sigma)
            frame += args.bloom * cv2.resize(
                small, (w, h), interpolation=cv2.INTER_LINEAR
            )

        out = 1.0 - np.exp(-args.gain * frame)  # soft shoulder, no hard clipping
        img = (out * 255.0).astype(np.uint8)

        if args.hud:
            # ease the readout off rather than cutting it the instant the
            # audio stops
            draw_hud(img, rule, b,
                     1.0 if outro_i < 0 else max(0.0, 1.0 - outro_i / (0.6 * fps)))
        if args.title and outro_i < 0 and t < int(args.title_secs * fps):
            draw_title(img, args.title, t / (args.title_secs * fps))

        if outro_i >= 0:
            # drain, then dip the picture out and bring the card up
            f = np.clip((outro_i - clear_f) / max(fade_f, 1), 0.0, 1.0)
            if f > 0:
                img = (img * (1.0 - f)).astype(np.uint8)
            draw_endcard(img, args.title, sorted(set(rules_used)), a.tempo, f)

        proc.stdin.write(img.tobytes())

        if outro_i < 0 and (t % (fps * 5) == 0 or t == n - 1):
            el = time.time() - t0
            eta = el / max(t + 1, 1) * (n - t - 1)
            print(
                f"\r{t + 1}/{n} frames  {(t + 1) / el:5.1f} fps  eta {eta:5.1f}s"
                f"  rule {rule:3d}",
                end="",
                file=sys.stderr,
                flush=True,
            )

    proc.stdin.close()
    proc.wait()
    print(file=sys.stderr)
    uniq = sorted(set(rules_used))
    print(f"tempo {a.tempo:.1f} bpm | {len(uniq)} distinct rules | drops {int(a.drops.sum())}")
    print("rules:", " ".join(map(str, uniq)))
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited {proc.returncode}")
    print(f"wrote {args.out}")


def _center(img: np.ndarray, text: str, y: int, scale: float, thick: int,
            col: tuple[int, int, int], alpha: float) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    c = tuple(int(v * alpha) for v in col)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, c, thick, cv2.LINE_AA)


def draw_endcard(img: np.ndarray, title: str, rules: list[int], tempo: float,
                 alpha: float) -> None:
    """Mirror of the opening title, plus what the automaton actually did."""
    if alpha <= 0.01:
        return
    h, w = img.shape[:2]
    mid = h // 2
    _center(img, (title or "WOLFRAM").upper(), mid - 58, 1.5, 2, (245, 240, 255), alpha)

    lw = 460
    x0, yl = (w - lw) // 2, mid - 22
    cv2.line(img, (x0, yl), (x0 + lw, yl),
             tuple(int(v * alpha) for v in (110, 84, 160)), 1, cv2.LINE_AA)

    _center(img, f"{len(rules)} WOLFRAM RULES  /  {tempo:.0f} BPM", mid + 18,
            0.62, 1, (180, 160, 215), alpha)

    per_line = 18
    y = mid + 64
    for i in range(0, len(rules), per_line):
        _center(img, "   ".join(str(r) for r in rules[i:i + per_line]), y,
                0.5, 1, (132, 112, 172), alpha)
        y += 28


def draw_title(img: np.ndarray, title: str, p: float):
    """Fade a title in over the first fifth and out over the last third."""
    alpha = min(1.0, p / 0.2, max(0.0, (1.0 - p) / 0.33))
    if alpha <= 0.01:
        return
    lines = [(title.upper(), 1.5, 2, (245, 240, 255)),
             ("ELEMENTARY CELLULAR AUTOMATON  /  RULE DRIVEN BY FFT BANDS",
              0.62, 1, (170, 150, 205))]
    y = 96
    for text, sc, th, col in lines:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, th)
        c = tuple(int(v * alpha) for v in col)
        cv2.putText(img, text, ((img.shape[1] - tw) // 2, y),
                    cv2.FONT_HERSHEY_DUPLEX, sc, c, th, cv2.LINE_AA)
        y += 44


def draw_hud(img: np.ndarray, rule: int, bands: np.ndarray, alpha: float = 1.0):
    if alpha <= 0.01:
        return
    A = lambda c: tuple(int(v * alpha) for v in c)  # noqa: E731
    h, w = img.shape[:2]
    x0, y0 = 40, h - 40
    cv2.putText(img, f"RULE {rule:03d}", (x0, y0 - 34), cv2.FONT_HERSHEY_DUPLEX,
                0.8, A((210, 200, 230)), 1, cv2.LINE_AA)
    bw, bh, gap = 26, 10, 6
    for i in range(N_BANDS):
        x = x0 + i * (bw + gap)
        lit = bands[i] > 0.5
        cv2.rectangle(img, (x, y0 - bh), (x + bw, y0), A((90, 80, 110)), 1, cv2.LINE_AA)
        fillw = int(bw * float(np.clip(bands[i], 0, 1)))
        col = A((255, 220, 120)) if lit else A((120, 70, 160))
        if fillw > 0:
            cv2.rectangle(img, (x, y0 - bh), (x + fillw, y0), col, -1)
    bits = "0" + "".join("1" if bands[i] > 0.5 else "0" for i in reversed(range(N_BANDS)))
    cv2.putText(img, bits + "0", (x0 + N_BANDS * (bw + gap) + 14, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, A((170, 160, 200)), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("audio", nargs="?", default="Bells in the Void.mp3")
    p.add_argument("-o", "--out", default="out.mp4")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--scale", type=int, default=2, help="pixels per automaton cell")
    p.add_argument("--tunnel", action="store_true",
                   help="flythrough: map age to screen radius in perspective so "
                        "generations rush outward like a corridor, instead of "
                        "the flat one-ring-per-generation mandala")
    p.add_argument("--tunnel-depth", type=float, default=8.0,
                   help="seconds of history held in the corridor")
    p.add_argument("--tunnel-cells", type=int, default=256,
                   help="automaton cells across one octant of the tunnel wall")
    p.add_argument("--tunnel-power", type=float, default=1.8,
                   help="perspective curve; higher rushes the near wall past faster")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--band-thresh", type=float, default=0.5,
                   help="normalised band energy above which a rule bit is set")
    p.add_argument("--min-hold", type=float, default=0.35,
                   help="seconds a rule must survive before a beat may change it")
    p.add_argument("--max-hold", type=float, default=4.0,
                   help="seconds after which a rule change is forced")
    p.add_argument("--gain", type=float, default=1.9,
                   help="exposure fed to the soft-shoulder tonemap")
    p.add_argument("--floor", type=float, default=0.030,
                   help="brightness of the empty background")
    p.add_argument("--title", default=None,
                   help="title card text (default: the audio file name)")
    p.add_argument("--no-title", dest="title", action="store_const", const="")
    p.add_argument("--title-secs", type=float, default=7.0)
    p.add_argument("--outro", type=float, default=7.0,
                   help="seconds after the audio ends; 0 disables the outro")
    p.add_argument("--outro-clear", type=float, default=3.0,
                   help="seconds the drained pattern holds before the fade")
    p.add_argument("--outro-fade", type=float, default=1.6)
    p.add_argument("--bloom", type=float, default=0.85)
    p.add_argument("--bloom-sigma", type=float, default=6.0)
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--hud", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefill", action="store_true",
                   help="start with the mandala already full instead of growing "
                        "it out from the centre over the first few seconds")
    args = p.parse_args()
    if args.title is None:
        args.title = Path(args.audio).stem

    print("analysing audio...", file=sys.stderr)
    a = analyze(args.audio, args.fps, args.start, args.duration)
    print(f"{a.n_frames} frames @ {a.fps}fps, tempo {a.tempo:.1f}", file=sys.stderr)
    render(a, args)


if __name__ == "__main__":
    main()
