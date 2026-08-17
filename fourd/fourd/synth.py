"""Synthetic test signals.

These exist so sync and mapping can be checked against audio whose content is
known to the sample, rather than against a song where "did that land on the
right frame?" is a matter of opinion.
"""
from __future__ import annotations

import numpy as np


def click_track(duration: float = 12.0, sr: int = 48000, period: float = 1.0,
                ) -> np.ndarray:
    """A click exactly every `period` seconds over silence.

    Each click is a short broadband burst with real low-frequency content, so
    it registers in the 30-120 Hz kick band and drives the same code path a
    real kick does. Placed at exact sample indices: click k is at sample
    round(k * period * sr), so the expected frame is unambiguous.
    """
    n = int(round(duration * sr))
    x = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(0)
    ln = int(0.004 * sr)
    t = np.arange(ln) / sr
    burst = rng.standard_normal(ln) * np.exp(-t / 0.0008)
    burst += 1.4 * np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.010)
    burst /= np.abs(burst).max()
    for k in range(int(duration / period) + 1):
        i = int(round(k * period * sr))
        if i + ln <= n:
            x[i:i + ln] += burst
    return (0.9 * x).astype(np.float32)


def click_times(duration: float = 12.0, period: float = 1.0) -> np.ndarray:
    return np.arange(0, int(duration / period) + 1) * period


def sine_sweep(duration: float = 20.0, sr: int = 48000,
               f0: float = 100.0, f1: float = 10000.0) -> np.ndarray:
    """Exponential sweep. Used to check that d_w moves monotonically with
    spectral centroid."""
    n = int(round(duration * sr))
    t = np.arange(n) / sr
    k = np.log(f1 / f0) / duration
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
    env = np.minimum(1.0, np.minimum(t / 0.05, (duration - t) / 0.05))
    return (0.7 * np.sin(phase) * env).astype(np.float32)


def silence(duration: float = 10.0, sr: int = 48000) -> np.ndarray:
    return np.zeros(int(round(duration * sr)), dtype=np.float32)


def isolated_loop(which: str, duration: float = 16.0, sr: int = 48000,
                  bpm: float = 120.0) -> np.ndarray:
    """A single drum voice repeating, for the xw/yw/zw response tests."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tests.test_drivers import hat, kick, snare

    shot = {"kick": kick, "snare": snare, "hat": hat}[which](sr)
    beat = 60.0 / bpm
    step = {"kick": beat, "snare": 2 * beat, "hat": beat / 4}[which]
    n = int(round(duration * sr))
    out = np.zeros(n, dtype=np.float32)
    i, t = 0, 0.0
    while t < duration:
        i = int(round(t * sr))
        if i + len(shot) <= n:
            out[i:i + len(shot)] += shot
        t += step
    return out
