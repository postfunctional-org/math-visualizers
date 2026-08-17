"""Acceptance tests for the w-plane drivers.

The brief's criterion: an isolated kick loop must produce a clear xw response
and a near-zero zw response, and an isolated hi-hat loop the inverse. That is
a statement about *leakage*, and it is the only clean way to test it - on real
music, a backbeat snare is a subset of a four-on-the-floor kick's beats, so
the two drivers genuinely co-occur and any correlation-based check punishes
correct behaviour.

Each synthetic drum here deliberately includes a broadband attack click, which
is what causes bleed into the upper bands in the first place. A test whose
kick was a pure sine would pass without exercising the thing under test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fourd import config as C
from fourd import features, stems

SR = 48000
BPM = 120.0
BEAT = 60.0 / BPM
BARS = 16


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def kick(sr: int = SR) -> np.ndarray:
    """Pitch-swept sine plus a broadband click, as a real kick has."""
    n = int(0.30 * sr)
    t = np.arange(n) / sr
    f = 90.0 * np.exp(-t / 0.045) + 42.0
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.075)
    click = _rng(1).standard_normal(n) * np.exp(-t / 0.0016) * 0.30
    return (body + click).astype(np.float32)


def snare(sr: int = SR) -> np.ndarray:
    """Band-shaped noise plus a body tone.

    Deliberately not white noise. White noise spread over 6-15 kHz carries
    more power than over 180-900 Hz simply because that band is twelve times
    wider, so a "snare" made of white noise is really a hi-hat with a thump,
    and it would test the classifier against a sound no drum makes.
    """
    from fourd import dsp

    n = int(0.25 * sr)
    t = np.arange(n) / sr
    noise = dsp.bandpass(_rng(2).standard_normal(n), 150.0, 1800.0, sr)
    noise = noise / (np.abs(noise).max() + 1e-12)
    body = 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.040)
    sizzle = dsp.bandpass(_rng(4).standard_normal(n), 4000.0, 12000.0, sr)
    sizzle = 0.12 * sizzle / (np.abs(sizzle).max() + 1e-12)
    env = np.exp(-t / 0.055)
    return ((noise * env + body + sizzle * np.exp(-t / 0.020)) * 0.7).astype(np.float32)


def hat(sr: int = SR) -> np.ndarray:
    n = int(0.09 * sr)
    t = np.arange(n) / sr
    return (_rng(3).standard_normal(n) * np.exp(-t / 0.012) * 0.45).astype(np.float32)


def loop(hits: dict[str, list[float]], sr: int = SR) -> np.ndarray:
    """Place one-shots at the given beat offsets, repeated for BARS bars."""
    total = int(BARS * 4 * BEAT * sr) + sr
    out = np.zeros(total, dtype=np.float32)
    shots = {"kick": kick(sr), "snare": snare(sr), "hat": hat(sr)}
    for name, offsets in hits.items():
        s = shots[name]
        for bar in range(BARS):
            for off in offsets:
                i = int((bar * 4 + off) * BEAT * sr)
                out[i:i + len(s)] += s
    return out


def drivers_for(sig: np.ndarray, cfg) -> dict[str, np.ndarray]:
    """Run the real drum-driver path over a signal standing in for the stem."""
    fps, S = int(cfg["render"]["fps"]), int(cfg["render"]["subframes"])
    duration = len(sig) / SR
    n_frames = int(round(duration * fps))
    t_dst = features.timeline_times(n_frames, S, fps)
    bands = stems.split_drums(sig, SR, cfg)
    drv, _ = features.classify_drum_onsets(bands, SR, t_dst, cfg)
    return drv


def energy(v: np.ndarray) -> float:
    return float(np.sum(v))


def report(title: str, drv: dict[str, np.ndarray], expect: str) -> bool:
    e = {k: energy(v) for k, v in drv.items()}
    top = max(e, key=e.get)
    ref = max(e[expect], 1e-12)
    rel = {k: v / ref for k, v in e.items()}
    ok = top == expect and all(v < 0.10 for k, v in rel.items() if k != expect)
    print(f"  {title:24s} " + "  ".join(f"{k}={rel[k]:6.3f}" for k in ("kick", "snare", "hat"))
          + f"   expect '{expect}' dominant -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    cfg = C.load()
    print("isolated-loop leakage tests (energy relative to the expected driver):")
    results = []
    results.append(report("kick only (4-on-floor)",
                          drivers_for(loop({"kick": [0, 1, 2, 3]}), cfg), "kick"))
    results.append(report("hi-hat only (16ths)",
                          drivers_for(loop({"hat": list(np.arange(0, 4, 0.25))}), cfg), "hat"))
    results.append(report("snare only (2 and 4)",
                          drivers_for(loop({"snare": [1, 3]}), cfg), "snare"))

    # Silence must produce nothing at all.
    sil = drivers_for(np.zeros(int(8 * SR), dtype=np.float32), cfg)
    quiet = all(energy(v) < 1e-6 for v in sil.values())
    print(f"  {'silence':24s} " + "  ".join(f"{k}={energy(v):.2e}" for k, v in sil.items())
          + f"   expect all zero -> {'PASS' if quiet else 'FAIL'}")
    results.append(quiet)

    # A full pattern: every driver should fire, and on the right beats.
    full = drivers_for(loop({"kick": [0, 1, 2, 3], "snare": [1, 3],
                             "hat": list(np.arange(0, 4, 0.25))}), cfg)
    rate = int(cfg["render"]["fps"]) * int(cfg["render"]["subframes"])
    ok_full = True
    print("  full pattern - driver energy by beat position in bar:")
    for name in ("kick", "snare", "hat"):
        v = full[name]
        acc = np.zeros(4)
        for bar in range(2, BARS - 1):
            for b in range(4):
                i = int((bar * 4 + b) * BEAT * rate)
                acc[b] += v[i - int(0.03 * rate):i + int(0.09 * rate)].sum()
        acc = acc / max(acc.max(), 1e-12)
        print(f"    {name:6s} 1:{acc[0]:.2f} 2:{acc[1]:.2f} 3:{acc[2]:.2f} 4:{acc[3]:.2f}")
        if name == "snare":                      # must prefer 2 and 4
            ok = (acc[1] + acc[3]) > 3.0 * (acc[0] + acc[2])
            ok_full &= ok
        if name == "kick":                       # must fire on all four
            ok_full &= acc.min() > 0.35
    print(f"    -> {'PASS' if ok_full else 'FAIL'}")
    results.append(ok_full)

    print(f"\n{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
