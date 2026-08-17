"""A genuinely three-dimensional Wolfram automaton, driven by music.

The sibling project `wolfram3d` stacks a *2D* automaton's history into cubic
shells -- 3D geometry over 2D dynamics. This one is a real 3D cellular
automaton: a cube of cells, each with 26 neighbours, stepping in place. Time is
animation rather than depth, so what you are looking at is one living object
rather than a record of its past.

Rule family. With 27 possible neighbour counts an arbitrary outer-totalistic
rule is one of 2^54, and essentially all of them are dead or solid. The
tractable family, and the one 3D-life rules are conventionally written in, is
*range* rules: survive on Sl..Su live neighbours, born on Bl..Bu. Four small
integers instead of 54 bits.

Control. The regulator from the 2D project carries over. Langton's lambda
weights each neighbour count by how many neighbourhoods produce it, which is
right only for maximum-entropy configurations; these patterns are sparse. So
lambda is weighted by the neighbourhood histogram the automaton actually
exhibits, measured on the GPU each step, which makes it exactly the live
fraction the rule will produce next step. Because the whole (Bl,Bu,Sl,Su)
family is small, the rule is not projected toward a target -- it is *searched*:
every candidate range rule is scored against the target density and the range
the audio asked for, and the best is taken.

Everything runs on the GPU through headless EGL: a compute pass counts
neighbours and builds the histogram, a second applies the rule, and the volume
is drawn by DDA voxel traversal, which gives exact cube-face normals for free.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import librosa
import numpy as np

N_BANDS = 7
BAND_LO, BAND_HI = 40.0, 16000.0
N_FFT = 2048
MAX_N = 26  # neighbours in a 3D Moore neighbourhood


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------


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


def _norm(x, lo_pct=8.0, hi_pct=97.0):
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _movavg(x, n):
    n = max(1, n)
    return np.convolve(x, np.ones(n, np.float32) / n, mode="same")


def analyze(path: str, fps: int, offset: float, duration: float | None) -> Analysis:
    sr = 48000
    if sr % fps:
        raise SystemExit(f"fps {fps} does not divide {sr}")
    hop = sr // fps
    y, _ = librosa.load(path, sr=sr, mono=True, offset=offset, duration=duration)
    n_frames = int(len(y) // hop)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=hop, center=True))[:, :n_frames]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    edges = np.geomspace(BAND_LO, BAND_HI, N_BANDS + 1)
    raw = np.empty((N_BANDS, n_frames), np.float32)
    for i in range(N_BANDS):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not m.any():
            m = np.zeros_like(freqs, bool)
            m[np.argmin(np.abs(freqs - edges[i]))] = True
        raw[i] = librosa.amplitude_to_db(S[m].mean(axis=0), ref=np.max)
    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack([_norm(0.78 * shape[i] + 0.22 * loud)
                      for i in range(N_BANDS)]).astype(np.float32)

    rms = _norm(librosa.amplitude_to_db(S.mean(axis=0), ref=np.max), 5, 99)
    centroid = _norm(np.log2(np.maximum(
        librosa.feature.spectral_centroid(S=S, sr=sr)[0], 20.0)))
    y_perc = librosa.effects.percussive(y, margin=3.0)
    oenv = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)[:n_frames]
    flux = _norm(oenv, 20, 98)
    tempo, beat_f = librosa.beat.beat_track(onset_envelope=oenv, sr=sr,
                                            hop_length=hop, units="frames", trim=False)
    onset_f = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop,
                                         units="frames", backtrack=False)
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


RAMP_POINTS = [
    (0.00, 12, 60, 92), (0.14, 20, 130, 150), (0.28, 40, 60, 190),
    (0.44, 110, 34, 205), (0.60, 190, 40, 200), (0.74, 244, 54, 120),
    (0.86, 255, 130, 50), (0.94, 255, 214, 96), (1.00, 255, 252, 236),
]


def build_ramp(n=256) -> np.ndarray:
    pos = np.array([p[0] for p in RAMP_POINTS])
    cols = np.array([p[1:] for p in RAMP_POINTS], np.float32) / 255.0
    x = np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, cols[:, c]) for c in range(3)],
                    axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# rule selection
# ---------------------------------------------------------------------------

# Known-good 3D range rules, as (Sl, Su, Bl, Bu). Used when the search has
# nothing to work with (a dead volume gives an empty histogram).
FALLBACK_RULES = [(5, 7, 6, 6), (4, 5, 5, 5), (5, 6, 5, 5), (4, 5, 4, 4),
                  (6, 7, 6, 6), (5, 7, 5, 6)]


class RuleChooser:
    """Search the range-rule family for the rule with the wanted density.

    lambda_eff(rule) = sum of dead-cell histogram over the birth range plus the
    live-cell histogram over the survival range, which is exactly the live
    fraction the rule produces on the next step. The family is small enough
    (a few thousand candidates) to evaluate all of them every frame with two
    cumulative sums, so there is no projection or servo -- just a search.
    """

    def __init__(self, args):
        self.args = args
        # candidate ranges: birth never includes 0 (vacuum must stay empty)
        # Narrow ranges only. Density alone does not select for structure, and
        # a wide survival range (S9-11/B4 and friends) produces a featureless
        # blob at any density; the conventional 3D-life rules are all tight.
        bl, bu = np.meshgrid(np.arange(1, 16), np.arange(1, 16), indexing="ij")
        keep = (bu >= bl) & (bu - bl <= args.max_birth_width)
        self.bl, self.bu = bl[keep], bu[keep]
        sl, su = np.meshgrid(np.arange(0, 16), np.arange(0, 16), indexing="ij")
        keep = (su >= sl) & (su - sl <= args.max_surv_width)
        self.sl, self.su = sl[keep], su[keep]
        # every (birth range, survival range) pairing
        self.BL = np.repeat(self.bl, len(self.sl))
        self.BU = np.repeat(self.bu, len(self.sl))
        self.SL = np.tile(self.sl, len(self.bl))
        self.SU = np.tile(self.su, len(self.bl))
        self.rule = FALLBACK_RULES[0]
        self.lam_now = 0.0
        self.held = np.zeros(N_BANDS, np.float32)
        self.last_change = -10**9
        self.min_hold = int(args.min_hold * args.fps)
        self.max_hold = int(args.max_hold * args.fps)

    def hold_bands(self, b, gen, beat) -> bool:
        held = gen - self.last_change
        if (beat and held >= self.min_hold) or held >= self.max_hold:
            if not np.array_equal(b, self.held):
                self.held = b.copy()
            self.last_change = gen
            return True
        return False

    def preferred(self, b) -> tuple[int, int, int, int]:
        """Where the spectrum would like the ranges to sit."""
        sl = 2.0 + 5.0 * float(b[0])
        su = sl + 1.0 + 5.0 * float(b[2])
        bl = 3.0 + 5.0 * float(b[4])
        bu = bl + 0.5 + 3.5 * float(b[6])
        return sl, su, bl, bu

    def choose(self, dead_h, live_h, target, b) -> tuple[int, int, int, int]:
        total = dead_h.sum() + live_h.sum()
        if total <= 0:
            return self.rule
        cd = np.concatenate([[0.0], np.cumsum(dead_h)]) / total
        cl = np.concatenate([[0.0], np.cumsum(live_h)]) / total
        lam = (cd[self.BU + 1] - cd[self.BL]) + (cl[self.SU + 1] - cl[self.SL])
        psl, psu, pbl, pbu = self.preferred(b)
        # distance from what the audio asked for, in neighbour-count units
        pref = (np.abs(self.SL - psl) + np.abs(self.SU - psu)
                + np.abs(self.BL - pbl) + np.abs(self.BU - pbu))
        score = np.abs(lam - target) / max(target, 1e-5) + self.args.pref_weight * pref
        i = int(np.argmin(score))
        self.lam_now = float(lam[i])
        return int(self.SL[i]), int(self.SU[i]), int(self.BL[i]), int(self.BU[i])

    def lam_of(self, dead_h, live_h, rule) -> float:
        """Live fraction the given rule would produce on the next step."""
        total = dead_h.sum() + live_h.sum()
        if total <= 0:
            return 0.0
        sl, su, bl, bu = rule
        return float((dead_h[bl:bu + 1].sum() + live_h[sl:su + 1].sum()) / total)

    def rule_str(self) -> str:
        sl, su, bl, bu = self.rule
        s = f"{sl}" if sl == su else f"{sl}-{su}"
        bb = f"{bl}" if bl == bu else f"{bl}-{bu}"
        return f"S{s}/B{bb}"


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

COUNT_CS = """
#version 430
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
layout(r8ui, binding = 0) uniform readonly uimage3D uState;
layout(r8ui, binding = 1) uniform writeonly uimage3D uCount;
layout(std430, binding = 2) buffer Hist { uint hist[]; };
uniform int uN;

void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(p, ivec3(uN)))) return;
    uint self = imageLoad(uState, p).r;
    int n = 0;
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            ivec3 q = p + ivec3(dx, dy, dz);
            if (any(lessThan(q, ivec3(0))) || any(greaterThanEqual(q, ivec3(uN))))
                continue;
            n += int(imageLoad(uState, q).r);
        }
    imageStore(uCount, p, uvec4(uint(n)));
    // histogram of encountered neighbourhoods, split by whether the cell is
    // live: this is what lambda_eff is weighted by
    atomicAdd(hist[(self != 0u ? 27 : 0) + n], 1u);
}
"""

APPLY_CS = """
#version 430
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
layout(r8ui, binding = 0) uniform readonly uimage3D uState;
layout(r8ui, binding = 1) uniform readonly uimage3D uCount;
layout(r8ui, binding = 2) uniform readonly uimage3D uBirthIn;
layout(r8ui, binding = 3) uniform writeonly uimage3D uStateOut;
layout(r8ui, binding = 4) uniform writeonly uimage3D uBirthOut;
uniform int uN;
uniform int uSl, uSu, uBl, uBu;

void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(p, ivec3(uN)))) return;
    bool alive = imageLoad(uState, p).r != 0u;
    int n = int(imageLoad(uCount, p).r);
    bool next = alive ? (n >= uSl && n <= uSu) : (n >= uBl && n <= uBu);
    imageStore(uStateOut, p, uvec4(next ? 1u : 0u));
    // Age, not birth colour. Colouring by birth time makes every frame
    // monochrome: turnover is fast, so nearly every live cell was born within
    // the last few steps. Age separates the stable structures from the
    // churning surface, which is the thing worth seeing.
    uint age = imageLoad(uBirthIn, p).r;
    uint nage = next ? (alive ? min(age + 1u, 255u) : 1u) : 0u;
    imageStore(uBirthOut, p, uvec4(nage));
}
"""

VERT = """
#version 430
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

RAYMARCH_FS = """
#version 430
out vec4 fragColor;
uniform usampler3D uState;
uniform usampler3D uBirth;
uniform usampler3D uCount;
uniform sampler2D uRamp;
uniform int uN;
uniform vec2 uRes;
uniform vec3 uCamPos, uCamRight, uCamUp, uCamFwd;
uniform float uTanHalfFov, uAspect;
uniform float uAlpha, uAmbient, uFogK;
uniform float uAO, uAORef;
uniform int uTintBase;
uniform float uAgeShift;
uniform float uGlow;
uniform int uMaxHits;
uniform int uMaxSteps;

void main() {
    vec2 uv = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
    vec3 dir = normalize(uCamFwd + uv.x * uTanHalfFov * uAspect * uCamRight
                                 + uv.y * uTanHalfFov * uCamUp);
    vec3 o = uCamPos + vec3(float(uN) * 0.5);   // volume spans [0,N]

    vec3 sd = vec3(dir.x == 0.0 ? 1e-8 : dir.x,
                   dir.y == 0.0 ? 1e-8 : dir.y,
                   dir.z == 0.0 ? 1e-8 : dir.z);
    vec3 invd = 1.0 / sd;
    vec3 t1 = (vec3(0.0) - o) * invd, t2 = (vec3(float(uN)) - o) * invd;
    vec3 tlo = min(t1, t2), thi = max(t1, t2);
    float tn = max(max(tlo.x, tlo.y), tlo.z);
    float tf = min(min(thi.x, thi.y), thi.z);
    if (tn > tf || tf < 0.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    tn = max(tn, 0.0);

    // Amanatides-Woo voxel traversal: steps exactly one cell at a time and
    // hands back which face was crossed, so normals are exact and free
    vec3 pos = o + dir * (tn + 1e-4);
    ivec3 v = clamp(ivec3(floor(pos)), ivec3(0), ivec3(uN - 1));
    ivec3 stp = ivec3(sign(sd));
    vec3 tdelta = abs(invd);
    vec3 nextb = vec3(v) + max(vec3(stp), vec3(0.0));
    vec3 tmax = (nextb - o) * invd;

    vec3 light = normalize(vec3(0.45, 0.8, 0.35));
    vec3 col = vec3(0.0);
    float T = 1.0;
    int axis = 0;
    int hits = 0;

    for (int i = 0; i < uMaxSteps; ++i) {
        if (any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, ivec3(uN)))) break;
        if (texelFetch(uState, v, 0).r != 0u) {
            vec3 nrm = vec3(0.0);
            nrm[axis] = float(-stp[axis]);
            float lam = uAmbient + (1.0 - uAmbient) * max(dot(nrm, light), 0.0);
            uint ag = texelFetch(uBirth, v, 0).r;
            // ages cluster at 1-4 under fast turnover, so a linear shift is
            // invisible; log spreads the young end where the cells actually are
            int idx = clamp(uTintBase + int(uAgeShift * log2(1.0 + float(ag))), 0, 255);
            vec3 c = texelFetch(uRamp, ivec2(idx, 0), 0).rgb;

            // Depth measured from the camera, along the ray. Measuring it from
            // the volume's centre instead makes a radial vignette: the near and
            // far faces shade identically and the strongest depth cue is lost.
            float dinto = max(length(vec3(v) + 0.5 - o) - tn, 0.0) / float(uN);
            float fog = exp(-uFogK * dinto);

            // Ambient occlusion, free: the step already counted every cell's
            // live neighbours. A cell buried in a dense pocket is occluded; one
            // on an exposed spur is not. Without this the only shading is one
            // Lambert term over six cube faces, which in a cloud of small
            // voxels reads as noise rather than as form.
            float occ = clamp(float(texelFetch(uCount, v, 0).r) / uAORef, 0.0, 1.0);
            float ao = 1.0 - uAO * occ;

            col += T * c * lam * ao * uAlpha * fog * uGlow;
            T *= (1.0 - uAlpha);
            if (++hits >= uMaxHits || T < 0.02) break;
        }
        if (tmax.x < tmax.y && tmax.x < tmax.z)      { axis = 0; v.x += stp.x; tmax.x += tdelta.x; }
        else if (tmax.y < tmax.z)                    { axis = 1; v.y += stp.y; tmax.y += tdelta.y; }
        else                                         { axis = 2; v.z += stp.z; tmax.z += tdelta.z; }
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


class GPU:
    def __init__(self, w, h, n, ss):
        os.environ.pop("DISPLAY", None)
        os.environ.pop("WAYLAND_DISPLAY", None)
        import moderngl
        self.mgl = moderngl
        self.ctx = moderngl.create_context(standalone=True, backend="egl", require=430)
        self.w, self.h, self.n, self.ss = w, h, n, ss

        mk = lambda: self.ctx.texture3d((n, n, n), 1, dtype="u1")  # noqa: E731
        self.state = [mk(), mk()]
        self.birth = [mk(), mk()]
        self.count = mk()
        for t in self.state + self.birth + [self.count]:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.cur = 0

        self.hist_buf = self.ctx.buffer(reserve=54 * 4)
        self.count_cs = self.ctx.compute_shader(COUNT_CS)
        self.apply_cs = self.ctx.compute_shader(APPLY_CS)

        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=RAYMARCH_FS)
        self.resolve = self.ctx.program(vertex_shader=VERT, fragment_shader=RESOLVE_FS)
        self.vao = self.ctx.vertex_array(self.prog, [])
        self.vao_r = self.ctx.vertex_array(self.resolve, [])

        self.ramp_tex = self.ctx.texture((256, 1), 4, dtype="f4")
        self.ramp_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        ramp = np.zeros((256, 4), np.float32)
        ramp[:, :3] = build_ramp()
        self.ramp_tex.write(np.ascontiguousarray(ramp))

        self.tex_hi = self.ctx.texture((w * ss, h * ss), 4, dtype="f2")
        self.fbo_hi = self.ctx.framebuffer([self.tex_hi])
        self.tex_lo = self.ctx.texture((w, h), 4, dtype="f2")
        self.fbo_lo = self.ctx.framebuffer([self.tex_lo])

        for p in (self.count_cs, self.apply_cs, self.prog):
            if "uN" in p:
                p["uN"] = n
        self.prog["uRes"] = (w * ss, h * ss)
        self.prog["uAspect"] = w / h
        self.resolve["uSS"] = ss
        self.groups = ((n + 7) // 8, (n + 7) // 8, (n + 3) // 4)

    def info(self):
        return f"{self.ctx.info['GL_RENDERER']} | GL {self.ctx.info['GL_VERSION']}"

    def seed(self, arr: np.ndarray, tint: int = 1):
        """Upload a state volume; freshly seeded cells start at age 1."""
        self.state[self.cur].write(np.ascontiguousarray(arr))
        self.birth[self.cur].write(np.ascontiguousarray(arr.astype(np.uint8)))

    def read_state(self) -> np.ndarray:
        n = self.n
        return np.frombuffer(self.state[self.cur].read(), np.uint8).reshape(n, n, n)

    def read_age(self) -> np.ndarray:
        n = self.n
        return np.frombuffer(self.birth[self.cur].read(), np.uint8).reshape(n, n, n)

    def seed_merge(self, blob: np.ndarray) -> None:
        """Add cells without disturbing the ages of those already alive.

        Writing the age texture wholesale resets every cell to age 1, which
        silently flattens the age field to a constant -- and since colour comes
        from age, that turns every frame monochrome.
        """
        cur, age = self.read_state(), self.read_age()
        new = np.maximum(cur, blob)
        new_age = np.where(cur > 0, age, (blob > 0).astype(np.uint8)).astype(np.uint8)
        self.state[self.cur].write(np.ascontiguousarray(new))
        self.birth[self.cur].write(np.ascontiguousarray(new_age))

    def counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Run the counting pass; returns (dead histogram, live histogram)."""
        self.hist_buf.write(np.zeros(54, np.uint32).tobytes())
        self.state[self.cur].bind_to_image(0, read=True, write=False)
        self.count.bind_to_image(1, read=False, write=True)
        self.hist_buf.bind_to_storage_buffer(2)
        self.count_cs.run(*self.groups)
        self.ctx.finish()
        h = np.frombuffer(self.hist_buf.read(), np.uint32).astype(np.float64)
        return h[:27], h[27:]

    def refresh_counts(self) -> None:
        """Recount without the histogram readback.

        `counts()` has to run *before* the step, since the rule is chosen from
        those histograms. That leaves the count texture one step behind the
        state by the time it is drawn, so occlusion would lag the geometry.
        Re-running the pass afterwards costs one dispatch and no GPU sync.
        """
        self.state[self.cur].bind_to_image(0, read=True, write=False)
        self.count.bind_to_image(1, read=False, write=True)
        self.hist_buf.bind_to_storage_buffer(2)
        self.count_cs.run(*self.groups)

    def apply(self, rule):
        sl, su, bl, bu = rule
        nxt = 1 - self.cur
        p = self.apply_cs
        p["uSl"], p["uSu"], p["uBl"], p["uBu"] = sl, su, bl, bu
        self.state[self.cur].bind_to_image(0, read=True, write=False)
        self.count.bind_to_image(1, read=True, write=False)
        self.birth[self.cur].bind_to_image(2, read=True, write=False)
        self.state[nxt].bind_to_image(3, read=False, write=True)
        self.birth[nxt].bind_to_image(4, read=False, write=True)
        p.run(*self.groups)
        self.cur = nxt

    def draw(self, cam, args, tint: int, glow: float):
        p = self.prog
        p["uCamPos"] = tuple(cam.pos)
        p["uCamRight"] = tuple(cam.right)
        p["uCamUp"] = tuple(cam.up)
        p["uCamFwd"] = tuple(cam.fwd)
        p["uTanHalfFov"] = cam.tan_half_fov
        p["uAlpha"] = args.alpha
        p["uAmbient"] = args.ambient
        p["uFogK"] = args.fog
        p["uMaxHits"] = args.max_hits
        p["uMaxSteps"] = 3 * self.n + 8
        p["uAO"] = args.ao
        p["uAORef"] = max(args.ao_ref, 1e-3)
        p["uTintBase"] = int(max(0, tint - args.age_spread))
        p["uAgeShift"] = args.age_shift
        p["uGlow"] = glow
        self.state[self.cur].use(0)
        self.birth[self.cur].use(1)
        self.ramp_tex.use(2)
        self.count.use(3)
        p["uState"], p["uBirth"], p["uRamp"], p["uCount"] = 0, 1, 2, 3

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


class Camera:
    def __init__(self, fov_deg):
        self.tan_half_fov = float(np.tan(np.radians(fov_deg) * 0.5))
        self.pos = np.array([0, 0, 1], np.float32)
        self.fwd = np.array([0, 0, -1], np.float32)
        self.right = np.array([1, 0, 0], np.float32)
        self.up = np.array([0, 1, 0], np.float32)

    def look_around(self, theta, phi, offset):
        """Sit near the centre and look outward, rather than in at the object."""
        d = np.array([np.cos(phi) * np.cos(theta), np.sin(phi),
                      np.cos(phi) * np.sin(theta)], np.float32)
        self.pos = (offset * -d).astype(np.float32)
        wu = np.array([0, 1, 0], np.float32)
        if abs(d[1]) > 0.98:
            wu = np.array([1, 0, 0], np.float32)
        r = np.cross(d, wu)
        r /= np.linalg.norm(r) + 1e-9
        self.fwd, self.right = d.astype(np.float32), r.astype(np.float32)
        self.up = np.cross(r, d).astype(np.float32)

    def orbit(self, theta, phi, dist):
        self.pos = dist * np.array(
            [np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)],
            np.float32)
        f = -self.pos / (np.linalg.norm(self.pos) + 1e-9)
        wu = np.array([0, 1, 0], np.float32)
        if abs(f[1]) > 0.98:
            wu = np.array([1, 0, 0], np.float32)
        r = np.cross(f, wu)
        r /= np.linalg.norm(r) + 1e-9
        self.fwd, self.right = f.astype(np.float32), r.astype(np.float32)
        self.up = np.cross(r, f).astype(np.float32)


# ---------------------------------------------------------------------------
# overlays
# ---------------------------------------------------------------------------


def _center(img, text, y, scale, thick, col, alpha):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, tuple(int(v * alpha) for v in col), thick, cv2.LINE_AA)


def draw_title(img, title, p):
    alpha = min(1.0, p / 0.2, max(0.0, (1.0 - p) / 0.33))
    if alpha <= 0.01:
        return
    _center(img, title.upper(), 96, 1.5, 2, (245, 240, 255), alpha)
    _center(img, "3D CELLULAR AUTOMATON  /  26 NEIGHBOURS  /  RULE FROM FFT BANDS",
            140, 0.62, 1, (170, 150, 205), alpha)


def draw_endcard(img, title, rules, tempo, alpha):
    if alpha <= 0.01:
        return
    h, w = img.shape[:2]
    mid = h // 2
    _center(img, (title or "WOLFRAM VOX").upper(), mid - 58, 1.5, 2,
            (245, 240, 255), alpha)
    cv2.line(img, ((w - 460) // 2, mid - 22), ((w + 460) // 2, mid - 22),
             tuple(int(v * alpha) for v in (110, 84, 160)), 1, cv2.LINE_AA)
    _center(img, f"{len(rules)} 3D RULES  /  {tempo:.0f} BPM", mid + 18, 0.62, 1,
            (180, 160, 215), alpha)
    y = mid + 64
    for i in range(0, len(rules), 7):
        _center(img, "   ".join(rules[i:i + 7]), y, 0.5, 1, (132, 112, 172), alpha)
        y += 28
        if y > mid + 200:
            break


def draw_hud(img, rule, dens, lam, bands, alpha=1.0):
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
            cv2.rectangle(img, (x, y0 - bh), (x + fw, y0),
                          A((255, 220, 120)) if bands[i] > 0.5 else A((120, 70, 160)), -1)
    cv2.putText(img, f"density {dens * 100:5.2f}%   next {lam * 100:5.2f}%",
                (x0 + N_BANDS * (bw + gap) + 14, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                A((170, 160, 200)), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def noise_volume(n, p, rng, symmetric=True, radius=None):
    """Sparse random fill of the whole volume, optionally mirror-symmetric.

    Seeding a blob at the centre can only ever grow a ball -- the rule is
    isotropic, so the result is a fuzzy sphere no matter which rule runs.
    Filling the volume lets structure form everywhere at once, which is what a
    3D automaton actually looks like.
    """
    h = (n + 1) // 2
    q = (rng.random((h, h, h)) < p)
    if symmetric:
        # build one octant and mirror it, so the object reads as designed
        q = np.concatenate([q[::-1], q], axis=0)[:n]
        q = np.concatenate([q[:, ::-1], q], axis=1)[:, :n]
        q = np.concatenate([q[:, :, ::-1], q], axis=2)[:, :, :n]
        vol = q.astype(np.uint8)
    else:
        vol = (rng.random((n, n, n)) < p).astype(np.uint8)
    if radius is not None:
        c = n // 2
        ax = np.arange(n) - c
        d = np.maximum.reduce(np.abs(np.meshgrid(ax, ax, ax, indexing="ij")))
        vol = np.where(d <= radius, vol, 0).astype(np.uint8)
    return vol


def render(a: Analysis, args):
    w, h, fps, n = args.width, args.height, a.fps, args.grid
    rng = np.random.default_rng(0xB3115)
    gpu = GPU(w, h, n, args.ssaa)
    print(f"gpu: {gpu.info()}", file=sys.stderr)
    chooser = RuleChooser(args)
    ramp_n = 255
    cam = Camera(args.fov)

    gpu.seed(noise_volume(n, args.seed_density, rng, not args.asymmetric,
                          radius=int(n * 0.42)), 200)

    clear_f, fade_f = int(args.outro_clear * fps), int(args.outro_fade * fps)
    outro_f = int(args.outro * fps)
    if outro_f and outro_f < clear_f + fade_f:
        outro_f = clear_f + fade_f
    n_frames = a.n_frames
    total_secs = (n_frames + outro_f) / fps

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "pipe:0",
           "-ss", str(args.start), *(["-t", str(args.duration)] if args.duration else []),
           "-i", args.audio, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "192k", "-af", "apad",
           "-t", f"{total_secs:.3f}", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    beat_no = np.cumsum(a.beats) - 1
    dive_gain = 1.0
    glow_prev = args.glow * 0.6
    prev_frame = None
    bloom_size = (max(1, w // 4), max(1, h // 4))
    rules_seen: list[str] = []
    density = 0.0
    t0 = time.time()

    for g in range(n_frames + outro_f):
        outro_i = g - n_frames
        t = min(max(0, g), n_frames - 1)
        b = a.bands[:, t]

        dead_h, live_h = gpu.counts()
        total = dead_h.sum() + live_h.sum()
        density = float(live_h.sum() / max(total, 1))

        if outro_i < 0:
            drive = 0.55 * a.rms[t] + 0.45 * a.flux[t]
            want = args.dens_target * (1.0 + args.dens_swing * (2.0 * drive - 1.0))
            # Slew only limits how fast we *ask* for change -- lambda_eff is a
            # one-step prediction, so demanding a 10x drop in one frame is a
            # request for a single-frame collapse. The guard band below stays
            # pinned to the absolute target: deriving it from the slewed value
            # lets the band chase a runaway upward and it never trips.
            target = float(np.clip(want, density * 0.55, max(density * 1.7, 1e-4)))
            gate = bool(a.drops[t] or (a.beats[t] and beat_no[t] % args.hold_beats == 0))
            commit = chooser.hold_bands(b, g, gate)
            # The rule holds between commits. lambda_eff drifts anyway because
            # the histogram moves under it, so re-choose when the prediction
            # leaves the guard band -- the same split as the 2D project, where
            # holding a rule untouched let an explosive one run free.
            lam = chooser.lam_of(dead_h, live_h, chooser.rule)
            out = not (want * args.dens_floor <= lam <= want * args.dens_ceiling)
            if commit or out:
                chooser.rule = chooser.choose(dead_h, live_h, target, chooser.held)
            else:
                chooser.lam_now = lam
            rules_seen.append(chooser.rule_str())
        else:
            chooser.rule = (chooser.rule[0], chooser.rule[1], 30, 30)  # no births

        c = 0.05 + 0.90 * (0.72 * a.centroid[t] + 0.28 * a.flux[t])
        c += 0.22 * (t / max(n_frames - 1, 1)) - 0.11
        if a.drops[t]:
            c = min(1.0, c + 0.30)
        tint = int(np.clip(c, 0, 1) * ramp_n)
        gpu.apply(chooser.rule)
        gpu.refresh_counts()

        # re-seed on transients, and rescue a dying volume
        if outro_i < 0:
            if a.drops[t] or density < args.dens_target * 0.15:
                blob = noise_volume(n, args.seed_density * 0.8, rng,
                                    not args.asymmetric, radius=int(n * 0.42))
                gpu.seed_merge(blob)

        theta = args.orbit * g / fps + 0.6
        phi = np.radians(args.elev) * np.sin(g / fps * args.elev_rate)
        if args.camera == "inside":
            cam.look_around(theta, phi, n * args.dive_min)
        elif args.camera == "dive":
            # Sweep from outside to inside and back. A fixed interior position
            # mostly stares down a void -- at this density the mean free path is
            # ~70 voxels against a 144 grid -- whereas passing through sweeps
            # structure past the camera at every scale.
            u = 0.5 - 0.5 * np.cos(2 * np.pi * g / (fps * args.dive_period))
            # a raised cosine lingers at both extremes; the far end is the least
            # interesting place to dwell, so bias the curve inward
            u = u ** args.dive_bias
            u = float(np.clip(u + args.dive_audio * (a.rms[t] - 0.5), 0.0, 1.0))
            dist = n * (args.distance + (args.dive_min - args.distance) * u)
            cam.orbit(theta, phi, dist)
            # Exposure is set for viewing from outside. Close in, far more
            # material fills the frame at fog~1, so the same emission blows out
            # -- and as voxels sweep past the camera that becomes a genuine
            # strobe (measured at 28 flashes/sec against a limit of 3). Stop it
            # down with depth.
            dive_gain = 1.0 / (1.0 + args.dive_exposure * u)
        else:
            far = args.close_distance if args.camera == "close" else args.distance
            cam.orbit(theta, phi, n * far * (1.0 - 0.08 * a.rms[t]))

        # Audio-driven brightness. Colour alone carried the music before, which
        # left the whole track sitting at one luminance -- a 16-39 range where
        # the sibling projects span 16-115.
        glow = args.glow * dive_gain * (0.45 + 0.95 * a.rms[t] + 0.55 * a.flux[t])
        if a.beats[t]:
            glow *= 1.15
        if a.drops[t]:
            glow *= 1.45
        if outro_i >= 0:
            glow *= max(0.0, 1.0 - outro_i / max(clear_f, 1)) ** 2
        # Slew-limit the exposure. `flux` is a per-frame onset spike, so this
        # term alone produces single-frame brightness jumps. From a distance
        # that is harmless -- the black background dilutes it -- but once the
        # object fills the frame those jumps *are* full-frame flashes, and the
        # close end of a dive measured 20+ per second against a limit of 3.
        lo, hi = glow_prev * (1.0 - args.glow_slew), glow_prev * (1.0 + args.glow_slew)
        glow = float(np.clip(glow, min(lo, hi), max(lo, hi)))
        glow_prev = glow
        frame = gpu.draw(cam, args, tint, glow)
        # Persistence. Slew-limiting exposure cannot touch brightness changes
        # that come from the geometry itself -- voxels appearing and vanishing
        # at 60fps -- and close in, that churn is a full-frame flash. Blending
        # with the previous frame damps it at the source and reads as natural
        # persistence on a fast automaton.
        if args.persist > 0:
            if prev_frame is None:
                prev_frame = frame.copy()
            frame = args.persist * prev_frame + (1.0 - args.persist) * frame
            prev_frame = frame.copy()
        if args.bloom > 0:
            small = cv2.resize(frame, bloom_size, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), args.bloom_sigma)
            frame += args.bloom * cv2.resize(small, (w, h),
                                             interpolation=cv2.INTER_LINEAR)
        img = ((1.0 - np.exp(-args.gain * np.maximum(frame, 0.0))) * 255).astype(np.uint8)
        img = np.ascontiguousarray(img)

        if args.hud:
            draw_hud(img, chooser.rule_str(), density, chooser.lam_now, b,
                     1.0 if outro_i < 0 else max(0.0, 1.0 - outro_i / (0.6 * fps)))
        if args.title and outro_i < 0 and t < int(args.title_secs * fps):
            draw_title(img, args.title, t / (args.title_secs * fps))
        if outro_i >= 0:
            f = np.clip((outro_i - clear_f) / max(fade_f, 1), 0.0, 1.0)
            if f > 0:
                img = (img * (1.0 - f)).astype(np.uint8)
            draw_endcard(img, args.title, sorted(set(rules_seen)), a.tempo, f)

        proc.stdin.write(img.tobytes())

        if outro_i < 0 and (g % (fps * 5) == 0 or g == n_frames - 1):
            el = time.time() - t0
            print(f"\r{g + 1}/{n_frames}  {(g + 1) / el:5.1f} fps  "
                  f"eta {el / (g + 1) * (n_frames - g - 1):5.1f}s  "
                  f"{chooser.rule_str():<12} dens {density * 100:5.2f}%",
                  end="", file=sys.stderr, flush=True)

    proc.stdin.close()
    proc.wait()
    print(file=sys.stderr)
    uniq = sorted(set(rules_seen))
    print(f"tempo {a.tempo:.1f} bpm | {len(uniq)} distinct rules | "
          f"drops {int(a.drops.sum())}")
    print("rules:", " ".join(uniq[:40]))
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited {proc.returncode}")
    print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("audio", nargs="?", default="Neon Cathedral.mp3")
    p.add_argument("-o", "--out", default="out.mp4")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--grid", type=int, default=144, help="cells along each axis")
    p.add_argument("--ssaa", type=int, default=2)

    p.add_argument("--dens-target", type=float, default=0.014,
                   help="live fraction the chosen rule will produce next step")
    p.add_argument("--dens-swing", type=float, default=0.5)
    p.add_argument("--pref-weight", type=float, default=0.010,
                   help="how strongly the audio's preferred ranges pull the search")
    p.add_argument("--hold-beats", type=int, default=4)
    p.add_argument("--min-hold", type=float, default=2.0)
    p.add_argument("--max-hold", type=float, default=12.0)
    p.add_argument("--seed-density", type=float, default=0.06,
                   help="fraction of the volume filled when seeding")
    p.add_argument("--max-birth-width", type=int, default=2)
    p.add_argument("--max-surv-width", type=int, default=3)
    p.add_argument("--asymmetric", action="store_true")

    p.add_argument("--fov", type=float, default=50.0)
    p.add_argument("--distance", type=float, default=1.9)
    p.add_argument("--camera", default="dive",
                   choices=["orbit", "close", "inside", "dive"])
    p.add_argument("--close-distance", type=float, default=1.05)
    p.add_argument("--dive-min", type=float, default=0.80,
                   help="closest approach, in units of the grid size. Keep it "
                        "outside the material (~0.5): crossing the surface "
                        "sweeps voxels past the near plane and strobes badly")
    p.add_argument("--dive-period", type=float, default=44.0, help="seconds per cycle")
    p.add_argument("--dive-exposure", type=float, default=1.0,
                   help="how hard exposure stops down at closest approach")
    p.add_argument("--dive-bias", type=float, default=0.7,
                   help="<1 biases the sweep toward the close end")
    p.add_argument("--dive-audio", type=float, default=0.35,
                   help="how much loudness pulls the dive inward")
    p.add_argument("--orbit", type=float, default=0.17)
    p.add_argument("--elev", type=float, default=24.0)
    p.add_argument("--elev-rate", type=float, default=0.11)

    p.add_argument("--alpha", type=float, default=0.42,
                   help="opacity per voxel hit; low lets you see inside")
    p.add_argument("--ambient", type=float, default=0.22)
    p.add_argument("--age-shift", type=float, default=34.0,
                   help="how far up the ramp a long-lived cell moves")
    p.add_argument("--age-spread", type=int, default=48)
    p.add_argument("--max-hits", type=int, default=13)
    p.add_argument("--dens-ceiling", type=float, default=3.0)
    p.add_argument("--dens-floor", type=float, default=0.33)
    p.add_argument("--fog", type=float, default=1.15,
                   help="depth falloff along the ray, from the camera")
    p.add_argument("--ao", type=float, default=0.68,
                   help="occlusion strength from the live-neighbour count")
    p.add_argument("--ao-ref", type=float, default=10.0,
                   help="neighbour count treated as fully occluded")
    p.add_argument("--gain", type=float, default=2.1)
    p.add_argument("--glow", type=float, default=2.25,
                   help="base emission, modulated by rms/flux/beats")
    p.add_argument("--glow-slew", type=float, default=0.025,
                   help="max fractional exposure change per frame")
    p.add_argument("--persist", type=float, default=0.38,
                   help="blend with the previous frame; damps flashing "
                        "from the automaton's own churn")
    p.add_argument("--bloom", type=float, default=0.25)
    p.add_argument("--bloom-sigma", type=float, default=5.0)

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
