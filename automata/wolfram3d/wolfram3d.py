"""Wolfram automaton music visualizer, in 3D.

The 1D elementary automaton becomes a 2D outer-totalistic ("Life-like") one:
a cell is born if its live-neighbour count is in set B, survives if in S. Seven
log-spaced FFT bands drive the birth counts 2..8 directly, so the rule the
automaton is running is still a live readout of the spectrum -- now written
B3/S23 rather than as a rule number.

Geometry is the 3D analogue of the 2D version's rings. There, generation age
mapped to a square ring r = max(|dy|,|dx|); here it maps to a cubic *shell*
r = max(|x|,|y|,|z|). A Moore neighbourhood spreads exactly one cell per
generation in the Chebyshev metric and a cubic shell grows one cell per frame,
so the automaton's light cone still matches the geometry exactly -- one
dimension up. Each shell is a hollow surface showing one generation, so the
object is a set of nested cubes and you see the recent past through the gaps in
the present.

Rendering never builds a voxel volume. Because the shells are concentric
axis-aligned cubes, a ray crosses shell r exactly twice at points that solve in
closed form, so the shader samples 2 points per shell instead of marching
blindly -- exact, and ~2 orders of magnitude cheaper. Emission is accumulated
front-to-back with light extinction, on the GPU via headless EGL.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from math import comb
from pathlib import Path

import cv2
import librosa
import numpy as np

# ---------------------------------------------------------------------------
# audio analysis
# ---------------------------------------------------------------------------

# Bands drive birth counts 2..8. Counts 0 and 1 are pinned off: B0 would make
# vacuum ignite everywhere, and B1 makes every lone cell spawn eight more, which
# floods the grid within a few generations no matter what the survival set says.
N_BANDS = 7
BIRTH_OFFSET = 2
BAND_LO, BAND_HI = 40.0, 16000.0
N_FFT = 2048


@dataclass
class Analysis:
    fps: int
    n_frames: int
    bands: np.ndarray
    rms: np.ndarray
    centroid: np.ndarray
    flux: np.ndarray
    beats: np.ndarray
    onsets: np.ndarray
    drops: np.ndarray
    tempo: float


def _norm(x: np.ndarray, lo_pct=8.0, hi_pct=97.0) -> np.ndarray:
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _movavg(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, n)
    return np.convolve(x, np.ones(n, np.float32) / n, mode="same")


def analyze(path: str, fps: int, offset: float, duration: float | None) -> Analysis:
    sr = 48000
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
        if not m.any():
            m = np.zeros_like(freqs, bool)
            m[np.argmin(np.abs(freqs - edges[i]))] = True
        raw[i] = librosa.amplitude_to_db(S[m].mean(axis=0), ref=np.max)

    # grade each band against the frame's own mean, so the bits track spectral
    # shape rather than all flipping together with the volume envelope
    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack(
        [_norm(0.78 * shape[i] + 0.22 * loud) for i in range(N_BANDS)]
    ).astype(np.float32)

    rms = _norm(librosa.amplitude_to_db(S.mean(axis=0), ref=np.max), 5, 99)
    centroid = _norm(
        np.log2(np.maximum(librosa.feature.spectral_centroid(S=S, sr=sr)[0], 20.0))
    )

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

    bass = bands[:2].mean(axis=0)
    jump = _movavg(bass, int(0.25 * fps)) - _movavg(bass, int(2.5 * fps))
    drops = np.zeros(n_frames, bool)
    thr = max(0.12, float(np.percentile(jump, 97)))
    last, cool = -10**9, int(1.6 * fps)
    for t in np.flatnonzero(jump > thr):
        if t - last >= cool:
            drops[t] = True
            last = t

    return Analysis(fps, n_frames, bands, rms.astype(np.float32),
                    centroid.astype(np.float32), flux.astype(np.float32),
                    beats, onsets, drops, float(np.atleast_1d(tempo)[0]))


# ---------------------------------------------------------------------------
# colour
# ---------------------------------------------------------------------------

RAMP_POINTS = [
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
# the automaton
# ---------------------------------------------------------------------------

# Used only when the audio-derived rule collapses. Standard Life-like rules
# that stay structured indefinitely, as (B set, S set).
FALLBACK_RULES = [
    (frozenset({3}), frozenset({2, 3})),           # Life
    (frozenset({3}), frozenset({1, 2, 3, 4})),     # Mazectric
    (frozenset({3}), frozenset({1, 2, 3, 4, 5})),  # Maze
    (frozenset({3, 6}), frozenset({2, 3})),        # HighLife
    (frozenset({3, 4}), frozenset({3, 4})),        # 34 Life
    (frozenset({3, 6}), frozenset({1, 2, 5})),     # 2x2
    (frozenset({3, 5, 7}), frozenset({1, 3, 5, 8})),
    (frozenset({3, 4, 5}), frozenset({5})),        # Long Life
]


# Neighbourhood weights: how many of the 256 possible neighbourhoods have
# exactly k live cells. Langton's lambda for an outer-totalistic rule is the
# fraction of the 512-entry rule table (256 birth + 256 survival) that maps to
# the live state, so these are what a rule's lambda is built from.
NB_WEIGHT = [comb(8, k) for k in range(9)]
LAMBDA_TOTAL = 512.0
BIRTH_COUNTS = tuple(range(BIRTH_OFFSET, 9))  # 2..8
SURV_COUNTS = tuple(range(1, 8))  # 1..7


def rule_lambda(birth, surv) -> float:
    """Fraction of the rule table mapping to 'alive'. Life (B3/S23) is 0.273."""
    return (sum(NB_WEIGHT[k] for k in birth)
            + sum(NB_WEIGHT[k] for k in surv)) / LAMBDA_TOTAL


class Automaton2D:
    """Outer-totalistic 2D CA on a bounded grid, steered by effective lambda.

    Most Life-like rules either die within a few generations or saturate, and
    unlike the 1D case there is no bit to pin that carves out a well-behaved
    family. The regulator is lambda -- the fraction of the rule table mapping
    to the live state -- because that is a property of the rule itself rather
    than of the pattern it produces, so it steers rather than chases.

    But Langton's lambda weights each neighbour count k by C(8,k), which is the
    right weighting only for maximum-entropy configurations. These patterns are
    sparse: cells almost never have 6-8 live neighbours, so the classical
    lambda is dominated by table entries the pattern never exercises. Measured
    directly, B2/S67 scores lambda 0.125 while sitting at 21% density -- low by
    the classical measure, explosive in fact.

    So lambda is weighted by the neighbourhood distribution the pattern
    actually exhibits. Count the dead cells with k live neighbours (D_k) and
    the live ones (L_k); then

        lambda_eff = sum(D_k for k in B) + sum(L_k for k in S)

    which is exactly the live fraction the rule will produce on the next step.
    It reduces to Langton's lambda when D and L are binomial, i.e. at maximum
    entropy, and it makes the control feedforward: the rule is chosen knowing
    what it will do, rather than corrected afterwards from what it did.
    """

    def __init__(self, size: int, rng: np.random.Generator, args):
        self.n = size
        self.grid = np.zeros((size, size), np.uint8)
        self.rng = rng
        self.args = args
        self.b_set: frozenset[int] = frozenset({3})
        self.s_set: frozenset[int] = frozenset({2, 3})
        self.forced = 0
        self.fallback_i = 0
        self.density = 0.0
        self.lam_now = 0.273       # lambda_eff of the current rule
        self.lam_target = 0.04
        self.lam_class = 0.273     # classical Langton lambda, reported only
        self.held_bands = np.zeros(N_BANDS, np.float32)
        self.emergency = False
        self.last_change = -10**9
        self.last_rescue = -10**9
        self.rescue_cooldown = max(1, int(0.50 * args.fps))
        self.min_hold = int(args.min_hold * args.fps)
        self.max_hold = int(args.max_hold * args.fps)
        self.cnt = np.zeros((size, size), np.uint8)
        self.dead_hist = np.zeros(9)
        self.live_hist = np.zeros(9)

    # -- neighbourhood statistics -------------------------------------------

    def prepare(self, gen: int) -> None:
        """Neighbour counts plus the histograms lambda_eff is weighted by.

        Both are measured inside the light cone: content can only have reached
        radius `gen`, and including the unreachable remainder would swamp the
        histogram with dead cells that have no neighbours.
        """
        g = self.grid
        p = np.zeros((self.n + 2, self.n + 2), np.uint8)
        p[1:-1, 1:-1] = g
        self.cnt = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
                    p[1:-1, :-2] + p[1:-1, 2:] +
                    p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])
        c = self.n // 2
        # a floor on the radius: at gen 1 the cone is 3x3 and its statistics
        # are meaningless (a single seed reads as 67% dense)
        rr = int(min(max(gen + 1, 10), c))
        sl = (slice(c - rr, c + rr + 1), slice(c - rr, c + rr + 1))
        sub_cnt, sub_g = self.cnt[sl], g[sl]
        total = max(sub_cnt.size, 1)
        alive = sub_g.astype(bool)
        self.dead_hist = np.bincount(sub_cnt[~alive].ravel(), minlength=9) / total
        self.live_hist = np.bincount(sub_cnt[alive].ravel(), minlength=9) / total
        self.density = float(alive.mean())

    def lam_eff(self, birth, surv) -> float:
        return (sum(self.dead_hist[k] for k in birth)
                + sum(self.live_hist[k] for k in surv))

    # -- rule selection ------------------------------------------------------

    def set_lambda_target(self, drive: float) -> None:
        """Audio sets the setpoint; the slew limit keeps it from flashing.

        lambda_eff is a one-step prediction, so asking a 20%-dense grid to land
        at 3% next frame is a request for a single-frame collapse. Bounding the
        step converges over several frames instead.
        """
        a = self.args
        want = a.dens_target * (1.0 + a.dens_swing * (2.0 * drive - 1.0))
        lo = max(a.dens_target * 0.25, self.density * 0.62)
        hi = max(a.dens_target * 0.5, self.density * 1.55)
        self.lam_target = float(np.clip(want, min(lo, hi), max(lo, hi)))

    def rule_from_bands(self, b: np.ndarray) -> tuple[frozenset[int], frozenset[int]]:
        a = self.args
        hi, lo = a.band_thresh, a.band_thresh - a.survive_slack
        birth = {k for k in BIRTH_COUNTS if b[k - BIRTH_OFFSET] > hi}
        surv = {k for k in SURV_COUNTS if b[k - 1] > lo}

        # Expansion guarantee: shell r only shows cells within radius r, so a
        # rule that cannot push the pattern outward at about one cell per
        # generation leaves every large shell dark. Birth on 2 or 3 propagates;
        # 2 is far more explosive, so it is kept for a nearly dead pattern.
        if not (birth & {2, 3}):
            birth.add(2 if self.density < a.dens_target * 0.25 else 3)
        if not surv:
            surv.add(int(np.argmax(b)) + 1)

        # How certain the audio was about each bit. Flipping the least certain
        # first enforces lambda without destroying the spectral character.
        conf = {("B", k): abs(float(b[k - BIRTH_OFFSET]) - hi) for k in BIRTH_COUNTS}
        conf.update({("S", k): abs(float(b[k - 1]) - lo) for k in SURV_COUNTS})
        return self._project(birth, surv, conf, self.lam_target)

    def _project(self, birth: set[int], surv: set[int], conf: dict,
                 target: float) -> tuple[frozenset[int], frozenset[int]]:
        """Flip the least-confident bits until lambda_eff lands near target."""
        order = sorted(conf, key=lambda kk: conf[kk])
        tol = self.args.lambda_tol * max(target, 1e-4)
        for _ in range(3):
            if abs(self.lam_eff(birth, surv) - target) <= tol:
                break
            for kind, k in order:
                cur = self.lam_eff(birth, surv)
                err = abs(cur - target)
                if err <= tol:
                    break
                grp = birth if kind == "B" else surv
                inside = k in grp
                if inside and cur <= target:
                    continue
                if not inside and cur >= target:
                    continue
                if inside:
                    if (self.density < self.args.dens_target and kind == "B"
                            and k in (2, 3) and len(birth & {2, 3}) == 1):
                        continue
                    if kind == "S" and len(surv) == 1:
                        continue
                w = self.dead_hist[k] if kind == "B" else self.live_hist[k]
                new = cur - w if inside else cur + w
                if abs(new - target) >= err:
                    continue
                grp.discard(k) if inside else grp.add(k)
        self.lam_now = self.lam_eff(birth, surv)
        self.lam_class = rule_lambda(birth, surv)
        return frozenset(birth), frozenset(surv)

    def hold_bands(self, b: np.ndarray, gen: int, beat: bool) -> bool:
        """Latch a spectral snapshot; returns True if the rule may change."""
        held = gen - self.last_change
        if (beat and held >= self.min_hold) or held >= self.max_hold:
            if not np.array_equal(b, self.held_bands):
                self.held_bands = b.copy()
            self.last_change = gen
            return True
        return False

    def refresh(self, commit: bool, gen: int) -> None:
        """Re-project on a commit, or when the prediction has drifted.

        Holding between commits is what makes --min-hold mean anything. Because
        lambda_eff is recomputed against the current histograms, a rule that
        was on target a second ago can drift as the pattern changes underneath
        it; that is what the drift case catches, rate-limited so it cannot
        re-pick faster than the pattern responds.
        """
        if self.forced > 0:
            self.forced -= 1
            return
        if not commit and not self.emergency:
            return
        if not commit:
            if gen - self.last_rescue < self.rescue_cooldown:
                return
            self.last_rescue = gen
        self.b_set, self.s_set = self.rule_from_bands(self.held_bands)

    def safety_trim(self) -> None:
        """Minimal per-frame edit keeping the predicted density in bounds.

        Re-deriving the whole rule every frame is what churned it; holding it
        untouched lets an explosive rule run free for a whole rescue cooldown,
        which is ample to go from 4% to 40%. So the two jobs are split: the
        audio picks the rule and holds it, while this makes the smallest edit
        that keeps lambda_eff inside the guard band. One toggled count leaves
        the rule's character intact where a fresh derivation would not.
        """
        a = self.args
        ceiling = a.dens_target * a.dens_ceiling
        floor = a.dens_target * a.dens_floor
        lam0 = self.lam_eff(self.b_set, self.s_set)
        if floor <= lam0 <= ceiling:
            self.lam_now, self.lam_class = lam0, rule_lambda(self.b_set, self.s_set)
            return
        # Hysteresis: act only outside the guard band, but then restore all the
        # way to the target. Stopping at the boundary leaves the rule one step
        # from tripping again, so it re-trims every frame and the rule churns
        # even though each edit is tiny.
        inner_hi = a.dens_target * (1.0 + (a.dens_ceiling - 1.0) * 0.35)
        inner_lo = a.dens_target * (1.0 - (1.0 - a.dens_floor) * 0.35)
        ceiling, floor = inner_hi, inner_lo
        b, s = set(self.b_set), set(self.s_set)
        for _ in range(12):
            lam = self.lam_eff(b, s)
            if lam > ceiling:
                # The expansion guarantee is only needed while the pattern
                # still has to grow. Held unconditionally it puts a hard floor
                # under the achievable density -- at 17% live, D_3 alone
                # exceeds the ceiling -- so above target it is released.
                keep_grow = self.density < a.dens_target
                cand = [(self.dead_hist[k], "B", k) for k in b
                        if not (keep_grow and k in (2, 3)
                                and len(b & {2, 3}) == 1)]
                cand += [(self.live_hist[k], "S", k) for k in s if len(s) > 1]
                cand = [c for c in cand if c[0] > 1e-9]
                if not cand:
                    break
                w, kind, k = min(cand, key=lambda c: abs(lam - c[0] - a.dens_target))
                (b if kind == "B" else s).discard(k)
            elif lam < floor:
                cand = [(self.dead_hist[k], "B", k) for k in BIRTH_COUNTS if k not in b]
                cand += [(self.live_hist[k], "S", k) for k in SURV_COUNTS if k not in s]
                cand = [c for c in cand if c[0] > 1e-9]
                if not cand:
                    break
                w, kind, k = min(cand, key=lambda c: abs(lam + c[0] - a.dens_target))
                (b if kind == "B" else s).add(k)
            else:
                break
        self.b_set, self.s_set = frozenset(b), frozenset(s)
        self.lam_now = self.lam_eff(b, s)
        self.lam_class = rule_lambda(b, s)

    def _luts(self) -> tuple[np.ndarray, np.ndarray]:
        bl = np.zeros(9, bool)
        sl = np.zeros(9, bool)
        for k in self.b_set:
            bl[k] = True
        for k in self.s_set:
            sl[k] = True
        return bl, sl

    def step(self) -> None:
        """Apply the rule using the counts prepare() already computed."""
        bl, sl = self._luts()
        alive = self.grid.astype(bool)
        self.grid = np.where(alive, sl[self.cnt], bl[self.cnt]).astype(np.uint8)

    def check_collapse(self, gen: int) -> None:
        d = self.density
        a = self.args
        self.emergency = d > a.dens_target * 4.0 or d < a.dens_target * 0.08
        # Below this the rule has no lever left: birth needs 2+ live
        # neighbours and a dust of isolated cells offers none, so no projection
        # can revive it. Re-seed rather than wait for the hard-zero case.
        if 2e-4 <= d < a.dens_target * 0.15 and gen % max(1, a.fps // 4) == 0:
            self.seed_block(4, 0.40, symmetric=not a.asymmetric)
        if d < 2e-4:
            self.b_set, self.s_set = FALLBACK_RULES[
                self.fallback_i % len(FALLBACK_RULES)]
            self.fallback_i += 1
            self.forced = a.fps
            self.seed_block(6, 0.45, symmetric=not a.asymmetric)

    def seed_block(self, half: int, p: float, symmetric: bool) -> None:
        """Plant a random block at the centre.

        Outer-totalistic rules are isotropic, so a mirror-symmetric seed stays
        mirror-symmetric forever -- which is what makes the object read as a
        designed mandala rather than as noise.
        """
        c, h = self.n // 2, half
        blk = (self.rng.random((2 * h + 1, 2 * h + 1)) < p)
        if symmetric:
            # odd symmetry about the centre cell, which is where the shells are
            # centred; an even-symmetric block would sit half a cell off
            blk = blk | blk[::-1]
            blk = blk | blk[:, ::-1]
        self.grid[c - h:c + h + 1, c - h:c + h + 1] |= blk.astype(np.uint8)

    def rule_str(self) -> str:
        b = "".join(str(k) for k in sorted(self.b_set))
        s = "".join(str(k) for k in sorted(self.s_set))
        return f"B{b}/S{s}"


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

RAYMARCH_FS = """
#version 430
out vec4 fragColor;

uniform int   uShells;      // number of cubic shells == generations kept
uniform int   uGen;         // current generation counter
uniform int   uHalf;        // grid half-width (grid is 2*uHalf+1 across)
uniform vec2  uRes;
uniform vec3  uCamPos, uCamRight, uCamUp, uCamFwd;
uniform float uTanHalfFov, uAspect;
uniform float uEmission, uExtinct, uFogK;
uniform int   uInward;      // 1: newest generation is the outermost shell

uniform usampler3D uHist;   // (2H+1, 2H+1, shells) one generation per slice
uniform sampler2D  uTint;   // (shells, 1) rgb per generation

void main() {
    vec2 uv = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
    vec3 dir = normalize(uCamFwd
                       + uv.x * uTanHalfFov * uAspect * uCamRight
                       + uv.y * uTanHalfFov * uCamUp);
    vec3 o = uCamPos;
    // guard against exact zeros so the slab test stays finite
    vec3 sd = vec3(dir.x == 0.0 ? 1e-8 : dir.x,
                   dir.y == 0.0 ? 1e-8 : dir.y,
                   dir.z == 0.0 ? 1e-8 : dir.z);
    vec3 invd = 1.0 / sd;

    vec3 col = vec3(0.0);
    float T = 1.0;

    // Front to back: the near faces of the shells run outermost-inward, then
    // the far faces run innermost-outward. Walking them in that order gives
    // correctly ordered compositing without any sorting.
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < uShells; ++k) {
            int r = (pass == 0) ? (uShells - k) : (k + 1);
            // Which generation this shell shows. Outward puts the newest at the
            // centre (it expands, matching the light cone); inward puts it on
            // the outer surface, so the first thing a ray hits is the current
            // moment rather than one shell-depth of audio ago.
            int age = (uInward == 1) ? (uShells - r) : r;
            int g = uGen - age;
            if (g < 0) continue;

            float s = float(r) + 0.5;
            vec3 t1 = (vec3(-s) - o) * invd;
            vec3 t2 = (vec3( s) - o) * invd;
            vec3 tlo = min(t1, t2), thi = max(t1, t2);
            float tn = max(max(tlo.x, tlo.y), tlo.z);
            float tf = min(min(thi.x, thi.y), thi.z);
            if (tn > tf) continue;               // ray misses this shell

            float tt = (pass == 0) ? tn : tf;
            if (tt < 0.0) continue;              // shell is behind the camera

            vec3 p = o + dir * tt;
            // the face we landed on is the axis at its extreme; the other two
            // coordinates are the automaton's cell
            vec3 ap = abs(p);
            vec2 ab;
            if (ap.x >= ap.y && ap.x >= ap.z)      ab = p.yz;
            else if (ap.y >= ap.z)                 ab = p.xz;
            else                                   ab = p.xy;

            ivec2 c = ivec2(round(ab)) + ivec2(uHalf);
            if (c.x < 0 || c.y < 0 || c.x > 2 * uHalf || c.y > 2 * uHalf) continue;

            int slot = g % uShells;
            if (texelFetch(uHist, ivec3(c, slot), 0).r == 0u) continue;

            vec3 tint = texelFetch(uTint, ivec2(slot, 0), 0).rgb;
            float fog = exp(-uFogK * float(age) / float(uShells));
            col += T * tint * uEmission * fog;
            T *= (1.0 - uExtinct);
            if (T < 0.004) { pass = 2; break; }
        }
    }
    fragColor = vec4(col, 1.0);
}
"""

RESOLVE_FS = """
#version 430
out vec4 fragColor;
uniform sampler2D uSrc;
uniform int uSS;
void main() {
    ivec2 base = ivec2(gl_FragCoord.xy) * uSS;
    vec3 acc = vec3(0.0);
    for (int y = 0; y < uSS; ++y)
        for (int x = 0; x < uSS; ++x)
            acc += texelFetch(uSrc, base + ivec2(x, y), 0).rgb;
    fragColor = vec4(acc / float(uSS * uSS), 1.0);
}
"""

VERT = """
#version 430
void main() {
    // full-screen triangle from gl_VertexID, no vertex buffer needed
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""


class GPU:
    def __init__(self, w: int, h: int, shells: int, half: int, ss: int):
        # EGL needs the X/Wayland display out of the way or moderngl takes the
        # GLX path and lands on the display GPU (or fails outright)
        os.environ.pop("DISPLAY", None)
        os.environ.pop("WAYLAND_DISPLAY", None)
        import moderngl

        self.mgl = moderngl
        self.ctx = moderngl.create_context(standalone=True, backend="egl", require=430)
        self.w, self.h, self.ss = w, h, ss
        self.shells, self.half = shells, half

        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=RAYMARCH_FS)
        self.resolve = self.ctx.program(vertex_shader=VERT, fragment_shader=RESOLVE_FS)
        self.vao = self.ctx.vertex_array(self.prog, [])
        self.vao_r = self.ctx.vertex_array(self.resolve, [])

        n = 2 * half + 1
        self.hist = self.ctx.texture3d((n, n, shells), 1, dtype="u1")
        self.hist.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.tint = self.ctx.texture((shells, 1), 4, dtype="f4")
        self.tint.filter = (moderngl.NEAREST, moderngl.NEAREST)

        self.tex_hi = self.ctx.texture((w * ss, h * ss), 4, dtype="f2")
        self.fbo_hi = self.ctx.framebuffer([self.tex_hi])
        self.tex_lo = self.ctx.texture((w, h), 4, dtype="f2")
        self.fbo_lo = self.ctx.framebuffer([self.tex_lo])

        self.prog["uShells"] = shells
        self.prog["uHalf"] = half
        self.prog["uRes"] = (w * ss, h * ss)
        self.prog["uAspect"] = w / h
        self.resolve["uSS"] = ss

    def info(self) -> str:
        return f"{self.ctx.info['GL_RENDERER']} | GL {self.ctx.info['GL_VERSION']}"

    def upload_generation(self, slot: int, grid: np.ndarray) -> None:
        n = 2 * self.half + 1
        self.hist.write(np.ascontiguousarray(grid), viewport=(0, 0, slot, n, n, 1))

    def upload_tints(self, tints: np.ndarray) -> None:
        self.tint.write(np.ascontiguousarray(tints.astype(np.float32)))

    def draw(self, gen: int, cam, emission: float, extinct: float, fog: float,
             inward: bool):
        p = self.prog
        p["uGen"] = gen
        p["uInward"] = 1 if inward else 0
        p["uCamPos"] = tuple(cam.pos)
        p["uCamRight"] = tuple(cam.right)
        p["uCamUp"] = tuple(cam.up)
        p["uCamFwd"] = tuple(cam.fwd)
        p["uTanHalfFov"] = cam.tan_half_fov
        p["uEmission"] = emission
        p["uExtinct"] = extinct
        p["uFogK"] = fog

        self.hist.use(0)
        self.tint.use(1)
        p["uHist"] = 0
        p["uTint"] = 1

        self.fbo_hi.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.vao.render(self.mgl.TRIANGLES, vertices=3)

        self.tex_hi.use(0)
        self.resolve["uSrc"] = 0
        self.fbo_lo.use()
        self.vao_r.render(self.mgl.TRIANGLES, vertices=3)

        buf = self.fbo_lo.read(components=4, dtype="f2")
        img = np.frombuffer(buf, np.float16).reshape(self.h, self.w, 4)
        return np.flipud(img[:, :, :3]).astype(np.float32)


# ---------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------


class Camera:
    def __init__(self, fov_deg: float):
        self.tan_half_fov = float(np.tan(np.radians(fov_deg) * 0.5))
        self.pos = np.array([0, 0, 1], np.float32)
        self.fwd = np.array([0, 0, -1], np.float32)
        self.right = np.array([1, 0, 0], np.float32)
        self.up = np.array([0, 1, 0], np.float32)

    def orbit(self, theta: float, phi: float, dist: float) -> None:
        self.pos = dist * np.array(
            [np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)],
            np.float32,
        )
        f = -self.pos / (np.linalg.norm(self.pos) + 1e-9)
        world_up = np.array([0, 1, 0], np.float32)
        if abs(f[1]) > 0.98:
            world_up = np.array([1, 0, 0], np.float32)
        r = np.cross(f, world_up)
        r /= np.linalg.norm(r) + 1e-9
        self.fwd, self.right = f.astype(np.float32), r.astype(np.float32)
        self.up = np.cross(r, f).astype(np.float32)


# ---------------------------------------------------------------------------
# overlays
# ---------------------------------------------------------------------------


def _center(img, text, y, scale, thick, col, alpha):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    c = tuple(int(v * alpha) for v in col)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, c, thick, cv2.LINE_AA)


def draw_title(img, title, p):
    alpha = min(1.0, p / 0.2, max(0.0, (1.0 - p) / 0.33))
    if alpha <= 0.01:
        return
    _center(img, title.upper(), 96, 1.5, 2, (245, 240, 255), alpha)
    _center(img, "2D LIFE-LIKE AUTOMATON  /  NESTED SHELLS  /  RULE FROM FFT BANDS",
            140, 0.62, 1, (170, 150, 205), alpha)


def draw_endcard(img, title, rules, tempo, alpha):
    if alpha <= 0.01:
        return
    h, w = img.shape[:2]
    mid = h // 2
    _center(img, (title or "WOLFRAM 3D").upper(), mid - 58, 1.5, 2, (245, 240, 255), alpha)
    lw = 460
    cv2.line(img, ((w - lw) // 2, mid - 22), ((w + lw) // 2, mid - 22),
             tuple(int(v * alpha) for v in (110, 84, 160)), 1, cv2.LINE_AA)
    _center(img, f"{len(rules)} LIFE-LIKE RULES  /  {tempo:.0f} BPM", mid + 18,
            0.62, 1, (180, 160, 215), alpha)
    y = mid + 64
    for i in range(0, len(rules), 6):
        _center(img, "   ".join(rules[i:i + 6]), y, 0.5, 1, (132, 112, 172), alpha)
        y += 28
        if y > mid + 210:
            break


def draw_hud(img, rule: str, dens: float, lam: float, bands: np.ndarray, alpha=1.0):
    if alpha <= 0.01:
        return
    A = lambda c: tuple(int(v * alpha) for v in c)  # noqa: E731
    h = img.shape[0]
    x0, y0 = 40, h - 40
    cv2.putText(img, rule, (x0, y0 - 34), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                A((210, 200, 230)), 1, cv2.LINE_AA)
    bw, bh, gap = 26, 10, 6
    for i in range(N_BANDS):
        x = x0 + i * (bw + gap)
        cv2.rectangle(img, (x, y0 - bh), (x + bw, y0), A((90, 80, 110)), 1, cv2.LINE_AA)
        fw = int(bw * float(np.clip(bands[i], 0, 1)))
        if fw > 0:
            col = A((255, 220, 120)) if bands[i] > 0.5 else A((120, 70, 160))
            cv2.rectangle(img, (x, y0 - bh), (x + fw, y0), col, -1)
    cv2.putText(img, f"density {dens * 100:4.1f}%   lambda {lam:.3f}",
                (x0 + N_BANDS * (bw + gap) + 14, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, A((170, 160, 200)), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def render(a: Analysis, args) -> None:
    w, h, fps = args.width, args.height, a.fps
    shells = args.shells
    half = shells  # grid spans [-shells, shells] so every shell has cells
    n_grid = 2 * half + 1

    rng = np.random.default_rng(0xB3115)
    ca = Automaton2D(n_grid, rng, args)
    ca.seed_block(5, 0.5, symmetric=not args.asymmetric)

    gpu = GPU(w, h, shells, half, args.ssaa)
    print(f"gpu: {gpu.info()}", file=sys.stderr)

    ramp = build_ramp()
    tints = np.zeros((shells, 4), np.float32)
    cam = Camera(args.fov)

    clear_f = int(args.outro_clear * fps)
    fade_f = int(args.outro_fade * fps)
    outro_f = int(args.outro * fps)
    if outro_f and outro_f < clear_f + fade_f:
        outro_f = clear_f + fade_f
    n = a.n_frames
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

    bloom_size = (max(1, w // 4), max(1, h // 4))
    beat_no = np.cumsum(a.beats) - 1  # which beat each frame belongs to
    rules_seen: list[str] = []
    t0 = time.time()

    for g in range(n + outro_f):
        outro_i = g - n
        t = min(max(0, g), n - 1)
        b = a.bands[:, t]

        if outro_i < 0:
            # only every Nth beat is a candidate, so rules change on bar-ish
            # boundaries; drops always qualify
            gate = bool(a.drops[t] or (a.beats[t] and
                                       beat_no[t] % args.hold_beats == 0))
            # feedforward: measure the neighbourhood histograms, choose a rule
            # knowing the density it will produce, then apply it
            ca.prepare(g)
            ca.check_collapse(g)
            ca.set_lambda_target(0.55 * a.rms[t] + 0.45 * a.flux[t])
            commit = ca.hold_bands(b, g, gate)
            ca.refresh(commit, g)
            ca.safety_trim()
            ca.step()

            # seeding: a stochastic core keeps the centre fed, onsets plant the
            # spectrum, drops throw a wide burst
            if a.rms[t] > 0.10 and rng.random() < 0.25 + 0.5 * a.rms[t]:
                ca.seed_block(2, 0.35, symmetric=not args.asymmetric)
            if a.onsets[t] or a.flux[t] > 0.72:
                ca.seed_block(4, 0.30 + 0.3 * a.flux[t], symmetric=not args.asymmetric)
            if a.drops[t]:
                ca.seed_block(9, 0.42, symmetric=not args.asymmetric)
            rules_seen.append(ca.rule_str())
        else:
            # drain: nothing seeded, nothing born, so the shells empty outward
            ca.b_set = frozenset()
            ca.prepare(g)
            ca.step()

        slot = g % shells
        gpu.upload_generation(slot, ca.grid)

        c = 0.05 + 0.90 * (0.72 * a.centroid[t] + 0.28 * a.flux[t])
        c += 0.22 * (t / max(n - 1, 1)) - 0.11
        if a.drops[t]:
            c = min(1.0, c + 0.30)
        bright = 0.30 + 1.15 * a.rms[t] + 0.55 * a.flux[t]
        if a.beats[t]:
            bright *= 1.18
        if a.drops[t]:
            bright *= 1.5
        if outro_i >= 0:
            bright = 0.0
        tints[slot, :3] = ramp[int(np.clip(c, 0, 1) * 255)] * bright
        gpu.upload_tints(tints)

        theta = args.orbit * g / fps + 0.6
        phi = np.radians(args.elev) * np.sin(g / fps * args.elev_rate)
        dist = shells * args.distance * (1.0 - 0.10 * a.rms[t])
        cam.orbit(theta, phi, dist)

        frame = gpu.draw(g, cam, args.emission, args.extinct, args.fog,
                         not args.outward)

        if args.bloom > 0:
            small = cv2.resize(frame, bloom_size, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), args.bloom_sigma)
            frame += args.bloom * cv2.resize(small, (w, h),
                                             interpolation=cv2.INTER_LINEAR)
        img = ((1.0 - np.exp(-args.gain * np.maximum(frame, 0.0))) * 255).astype(np.uint8)
        img = np.ascontiguousarray(img)

        if args.hud:
            draw_hud(img, ca.rule_str(), ca.density, ca.lam_now, b,
                     1.0 if outro_i < 0 else max(0.0, 1.0 - outro_i / (0.6 * fps)))
        if args.title and outro_i < 0 and t < int(args.title_secs * fps):
            draw_title(img, args.title, t / (args.title_secs * fps))
        if outro_i >= 0:
            f = np.clip((outro_i - clear_f) / max(fade_f, 1), 0.0, 1.0)
            if f > 0:
                img = (img * (1.0 - f)).astype(np.uint8)
            uniq = sorted(set(rules_seen), key=lambda s: (len(s), s))
            draw_endcard(img, args.title, uniq, a.tempo, f)

        proc.stdin.write(img.tobytes())

        if outro_i < 0 and (g % (fps * 5) == 0 or g == n - 1):
            el = time.time() - t0
            print(f"\r{g + 1}/{n}  {(g + 1) / el:5.1f} fps  "
                  f"eta {el / (g + 1) * (n - g - 1):5.1f}s  "
                  f"{ca.rule_str():<18} dens {ca.density * 100:4.1f}%  lam {ca.lam_now:.3f}",
                  end="", file=sys.stderr, flush=True)

    proc.stdin.close()
    proc.wait()
    print(file=sys.stderr)
    uniq = sorted(set(rules_seen), key=lambda s: (len(s), s))
    print(f"tempo {a.tempo:.1f} bpm | {len(uniq)} distinct rules | "
          f"drops {int(a.drops.sum())}")
    print("rules:", " ".join(uniq[:40]))
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited {proc.returncode}")
    print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("audio", nargs="?", default="Bells in the Void.mp3")
    p.add_argument("-o", "--out", default="out.mp4")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--shells", type=int, default=112,
                   help="cubic shells == generations of history on screen; also "
                        "sets how many pixels each shell gets on screen")
    # How long a rule lives. Every Nth beat is a candidate boundary, a commit
    # additionally needs --min-hold seconds elapsed, and --max-hold forces one.
    # Raise hold-beats/min-hold to let each rule show its character; drop them
    # towards 1/0.35 for the old restless behaviour.
    p.add_argument("--hold-beats", type=int, default=4,
                   help="only every Nth beat may change the rule (4 = once a bar)")
    p.add_argument("--min-hold", type=float, default=2.0,
                   help="seconds a rule must survive before a beat may change it")
    p.add_argument("--max-hold", type=float, default=12.0,
                   help="seconds after which a rule change is forced")
    p.add_argument("--ssaa", type=int, default=2, help="supersampling factor")

    p.add_argument("--band-thresh", type=float, default=0.55)
    p.add_argument("--survive-slack", type=float, default=0.18,
                   help="how much lower the survival bar sits than the birth bar")
    p.add_argument("--dens-target", type=float, default=0.045,
                   help="live fraction the rule is projected to produce next "
                        "step (this is lambda weighted by the neighbourhood "
                        "distribution the pattern actually shows)")
    p.add_argument("--dens-swing", type=float, default=0.55,
                   help="how far the audio may move that target, as a fraction")
    p.add_argument("--dens-ceiling", type=float, default=1.3,
                   help="predicted density above this (x target) gets trimmed back")
    p.add_argument("--dens-floor", type=float, default=0.5,
                   help="predicted density below this (x target) gets topped up")
    p.add_argument("--lambda-tol", type=float, default=0.12,
                   help="relative precision the projection must hit")
    p.add_argument("--asymmetric", action="store_true",
                   help="seed without mirror symmetry (organic, less mandala)")

    p.add_argument("--fov", type=float, default=52.0)
    p.add_argument("--distance", type=float, default=3.05,
                   help="camera distance in units of the shell radius")
    p.add_argument("--orbit", type=float, default=0.16, help="radians/sec")
    p.add_argument("--elev", type=float, default=22.0, help="degrees of bob")
    p.add_argument("--elev-rate", type=float, default=0.11)

    p.add_argument("--outward", action="store_true",
                   help="newest generation at the centre, expanding outward "
                        "(matches the 2D version, but the visible surface then "
                        "lags the audio by one shell depth)")
    p.add_argument("--emission", type=float, default=0.46)
    p.add_argument("--extinct", type=float, default=0.35,
                   help="opacity per live cell; high makes it read as a surface, "
                        "low as an additive cloud")
    p.add_argument("--fog", type=float, default=1.7)
    p.add_argument("--gain", type=float, default=1.5)
    p.add_argument("--bloom", type=float, default=0.85)
    p.add_argument("--bloom-sigma", type=float, default=6.0)

    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--hud", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--title", default=None)
    p.add_argument("--no-title", dest="title", action="store_const", const="")
    p.add_argument("--title-secs", type=float, default=7.0)
    p.add_argument("--outro", type=float, default=7.0)
    p.add_argument("--outro-clear", type=float, default=3.0)
    p.add_argument("--outro-fade", type=float, default=1.6)
    args = p.parse_args()
    if args.title is None:
        args.title = Path(args.audio).stem

    print("analysing audio...", file=sys.stderr)
    a = analyze(args.audio, args.fps, args.start, args.duration)
    args.fps = a.fps
    print(f"{a.n_frames} frames @ {a.fps}fps, tempo {a.tempo:.1f}", file=sys.stderr)
    render(a, args)


if __name__ == "__main__":
    main()
