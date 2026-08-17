"""Turn a music file into per-frame FFT band levels in [0, 1].

One STFT frame per video frame, so band values line up with the picture
exactly. Decoding goes through ffmpeg, so anything ffmpeg reads works and
the only Python dependency is numpy.

The normalization follows automata_visualizer/wolfram: absolute band energy
is dominated by overall loudness, so every band would rise and fall together
and the picture would just track the volume envelope. Grading each band
against the frame's own mean turns the numbers into spectral *shape*, which
is what actually varies from moment to moment. A little loudness is mixed
back in so quiet passages still read as quiet.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

SR = 48000  # divides evenly by the common frame rates, so hop == one frame
N_FFT = 2048
BAND_LO, BAND_HI = 40.0, 16000.0
TOP_DB = 80.0


@dataclass
class Analysis:
    fps: int
    n_frames: int
    bands: np.ndarray  # (n_bands, T) in 0..1, band 1 is the lowest
    level: np.ndarray  # (T,) overall loudness in 0..1, referenced as {0}
    offset: float = 0.0  # where in the source track frame 0 sits

    @property
    def n_bands(self) -> int:
        return self.bands.shape[0]

    @property
    def seconds(self) -> float:
        return self.n_frames / self.fps

    def frame(self, t: int) -> dict:
        """The `{n}` values at frame t, as `_band<n>` names for the evaluator."""
        t = int(np.clip(t, 0, self.n_frames - 1))
        vars_ = {f"_band{i + 1}": float(self.bands[i, t]) for i in range(self.n_bands)}
        vars_["_band0"] = float(self.level[t])
        return vars_


def decode(path, sr: int = SR, offset: float = 0.0, duration: float | None = None):
    """Decode any audio file to mono float32 samples via ffmpeg."""
    # -ss after -i is the accurate seek: seeking on the input side lands on a
    # frame boundary and hands back a run of decoder-priming zeros, which is
    # a whole silent video frame at the start of the render
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ss", f"{offset:.6f}"]
    if duration:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-vn", "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise SystemExit("ffmpeg not found; it is needed to read audio and write video")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"ffmpeg could not read {path}:\n{exc.stderr.decode().strip()}")
    if not out:
        raise SystemExit(f"{path}: decoded to no audio (is the offset past the end?)")
    return np.frombuffer(out, dtype=np.float32)


def _stft(y: np.ndarray, hop: int, n_frames: int) -> np.ndarray:
    """Magnitude spectrogram, (n_fft//2+1, n_frames), frames centered on hops."""
    pad = N_FFT // 2
    yp = np.pad(y, pad, mode="reflect" if len(y) > pad else "constant")
    window = np.hanning(N_FFT).astype(np.float32)
    starts = np.arange(n_frames) * hop
    idx = starts[:, None] + np.arange(N_FFT)[None, :]
    idx = np.minimum(idx, len(yp) - 1)
    return np.abs(np.fft.rfft(yp[idx] * window, axis=1)).T.astype(np.float32)


def _db(a: np.ndarray, ref: float) -> np.ndarray:
    db = 20.0 * np.log10(np.maximum(a, 1e-10) / max(ref, 1e-10))
    return np.maximum(db, db.max() - TOP_DB)


def _norm(x: np.ndarray, lo_pct=8.0, hi_pct=97.0) -> np.ndarray:
    """Stretch the useful percentile range of a track to 0..1."""
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _envelope(b: np.ndarray, fps: int, release: float, attack_ratio=0.25) -> np.ndarray:
    """Asymmetric one-pole: rise quickly, fall slowly, like a VU meter.

    Raw per-frame band values jitter enough to make a whole-plane function
    flicker; a fast attack keeps transients sharp while the slow release
    stops the picture from strobing between frames.
    """
    if release <= 0:
        return b
    fall = float(np.exp(-1.0 / max(1e-6, release * fps)))
    rise = float(np.exp(-1.0 / max(1e-6, release * attack_ratio * fps)))
    out = np.empty_like(b)
    prev = b[:, 0]
    for t in range(b.shape[1]):
        cur = b[:, t]
        k = np.where(cur > prev, rise, fall)
        prev = k * prev + (1.0 - k) * cur
        out[:, t] = prev
    return out


def analyze(path, fps: int, n_bands: int, offset: float = 0.0,
            duration: float | None = None, smooth: float = 0.12) -> Analysis:
    """Split `path` into `n_bands` geometric frequency bands, one value per frame."""
    if SR % fps:
        raise SystemExit(f"fps {fps} does not divide {SR}; use 15/20/24/25/30/48/50/60")
    if n_bands < 1:
        raise SystemExit("need at least one band")

    hop = SR // fps
    y = decode(path, SR, offset, duration)
    n_frames = max(1, len(y) // hop)

    S = _stft(y, hop, n_frames)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    peak = float(S.max())

    edges = np.geomspace(BAND_LO, min(BAND_HI, SR / 2), n_bands + 1)
    raw = np.empty((n_bands, n_frames), dtype=np.float32)
    for i in range(n_bands):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not m.any():  # band narrower than a bin -> take the nearest one
            m = np.zeros_like(freqs, bool)
            m[np.argmin(np.abs(freqs - edges[i]))] = True
        raw[i] = _db(S[m].mean(axis=0), peak)

    shape = raw - raw.mean(axis=0, keepdims=True)
    loud = raw.mean(axis=0)
    bands = np.stack([_norm(0.78 * shape[i] + 0.22 * loud) for i in range(n_bands)])
    bands = _envelope(bands.astype(np.float32), fps, smooth)

    level = _norm(_db(S.mean(axis=0), peak), 5.0, 99.0).astype(np.float32)
    level = _envelope(level[None, :], fps, smooth)[0]

    return Analysis(fps=fps, n_frames=n_frames, bands=bands, level=level,
                    offset=float(offset))
