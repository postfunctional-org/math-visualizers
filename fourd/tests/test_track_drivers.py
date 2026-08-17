"""Validate the drum drivers against the real track's own drums stem.

The synthetic tests in test_drivers.py prove the leakage model works on
signals whose content is known exactly. This one checks the drivers against
ground truth extracted independently from the actual audio, which is the only
way to catch a driver that is well-behaved in the lab and wrong on music.

Two checks:
  1. Each driver must track *its own* band better than either other band.
  2. Each driver's energy per beat-position must match the pattern measured
     directly from the drums stem.

Note the measurement window is symmetric around the beat. Beat times are
quantized to the STFT hop and drum hits are not exactly on the grid, so a
window that starts at the beat silently drops any hit landing a few
milliseconds early - which on a first pass made a correct kick driver look
anti-correlated with its own band.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fourd import audio as A
from fourd import config as C
from fourd import stems
from fourd.timeline import Timeline

SR = 48000
PRE, POST = 0.045, 0.075


def main() -> int:
    cfg = C.load()
    # Locate this track's own cache by audio hash. Picking the most recently
    # modified timeline is wrong: the other suites write synthetic ones
    # (silence, isolated loops, a click track) into the same work/ tree, and
    # this test then silently scored itself against a 16-second test signal
    # with no beats in its analysis window.
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "Glassy Bell.mp3")
    if not src.exists():
        print(f"{src} not found")
        return 1
    work = Path("work") / A.file_hash(src)
    tls = sorted(work.glob("timeline_*.npz"), key=os.path.getmtime)
    drums_wav = work / "stems" / "drums.wav"
    if not tls or not drums_wav.exists():
        print(f"no cached analysis for {src.name}; run analyze.py first")
        return 1
    tl = Timeline.load(tls[-1])
    drums = A.decode(drums_wav, sr=SR)
    bands = stems.split_drums(drums, SR, cfg)
    rate = tl.rate

    beats = tl.events["beats"]
    beats = beats[(beats > 20) & (beats < tl.duration - 12)]
    pre_a, post_a = int(PRE * SR), int(POST * SR)
    pre_t, post_t = int(PRE * rate), int(POST * rate)

    # Ground truth is band RMS over a *post-onset* window, not peak amplitude
    # and not a symmetric window.
    #
    # Peak in the 180-900 Hz band is the kick's harmonics on beats 1 and 3 -
    # precisely the bleed the drivers exist to reject - so scoring against peak
    # marks a correctly de-leaked snare as wrong. Widening the window
    # symmetrically has the same problem for the same reason: on this track the
    # kick and snare are simultaneous, so no window can measure "snare
    # presence" without some kick in it. A window running forward from the beat
    # weights the snare's noise tail over the kick's attack, which is the one
    # arrangement that separates them, and it is the measurement that first
    # established this track's pattern (kick on 1&3, snare and hat on 2&4).
    def band_rms(v, b):
        seg = v[int(b * SR):int(b * SR) + int(0.060 * SR)]
        return float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0

    truth = {k: np.array([band_rms(v, b) for b in beats]) for k, v in bands.items()}
    drv = {k: np.array([tl[f"onset_{k}"][int(b * rate) - pre_t:int(b * rate) + post_t].sum()
                        for b in beats]) for k in bands}

    from scipy.stats import spearmanr

    print(f"1. does each driver track its own band?  (n={len(beats)} beats)")
    print(f"   {'driver':8s}" + "".join(f"{k + ' band':>13s}" for k in bands))
    ok = True
    for k in bands:
        sc = {o: spearmanr(drv[k], truth[o]).statistic for o in bands}
        best = max(sc, key=sc.get)
        ok &= best == k and sc[k] > 0.4
        print(f"   {k:8s}" + "".join(f"{sc[o]:+13.3f}" for o in bands)
              + f"   best: {best} {'OK' if best == k else 'WRONG'}")

    db = tl.events["downbeats"]

    def pos(x):
        i = np.searchsorted(db, x) - 1
        if i < 0 or i >= len(db) - 1:
            return None
        return int(round(((x - db[i]) / (db[i + 1] - db[i])) * 4)) % 4

    print("\n2. driver energy vs stem energy, by beat position in bar")
    ok2 = True
    for k in bands:
        acc_d, acc_t = {p: [] for p in range(4)}, {p: [] for p in range(4)}
        for i, b in enumerate(beats):
            p = pos(b)
            if p is None:
                continue
            acc_d[p].append(drv[k][i])
            acc_t[p].append(truth[k][i])
        md = np.array([np.mean(acc_d[p]) for p in range(4)])
        mt = np.array([np.mean(acc_t[p]) for p in range(4)])
        md /= max(md.max(), 1e-12)
        mt /= max(mt.max(), 1e-12)
        err = float(np.abs(md - mt).max())
        ok2 &= err < 0.35
        print(f"   {k:6s} driver {md[0]:.2f} {md[1]:.2f} {md[2]:.2f} {md[3]:.2f}"
              f"   stem {mt[0]:.2f} {mt[1]:.2f} {mt[2]:.2f} {mt[3]:.2f}"
              f"   max err {err:.2f} {'OK' if err < 0.35 else 'OFF'}")

    print(f"\n{'PASS' if (ok and ok2) else 'FAIL'}")
    return 0 if (ok and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
