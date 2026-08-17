"""Acceptance tests for the mapping layer.

These are the brief's behavioural checks, run against synthetic audio whose
content is known exactly:

  - silence            -> the object is nearly still, only drift
  - isolated kick loop -> clear xw response with visible ring-out,
                          near-zero zw response
  - isolated hat loop  -> the inverse
  - sine sweep         -> d_w moves monotonically

The first one matters more than it looks: an oscillator bank driven by a
normalized onset envelope will happily amplify a silent track's noise floor to
full scale, and the result is an object that thrashes during a fade-out.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fourd import audio as A
from fourd import config as C
from fourd import mapping, synth
from fourd.analyze import analyze
from fourd.rot4 import PLANES

SR = 48000
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))


def build(sig: np.ndarray, scratch: Path, name: str, cfg) -> tuple:
    wav = scratch / f"{name}.wav"
    A.write_wav(wav, sig, SR)
    tl = analyze(wav, cfg)
    rot = mapping.build(tl, cfg, verbose=False)
    return tl, rot


def plane_activity(rot, plane: str) -> float:
    """Standard deviation of a plane's angular rate: how much the audio is
    actually moving it, independent of its constant base rate."""
    return float(np.std(rot.omega[:, PLANES.index(plane)]))


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    scratch = root / "work" / "_mapping_test"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)

    cfg = C.load()
    cfg["separation"]["enabled"] = False
    cfg["analysis"]["segments"]["min_segment_s"] = 3.0

    # -- silence ---------------------------------------------------------
    tl, rot = build(synth.silence(10.0, SR), scratch, "silence", cfg)
    act = max(plane_activity(rot, p) for p in ("xw", "yw", "zw"))
    exc = float(rot.excitation.max())
    base = float(cfg["mapping"]["omega_base"])
    travel = abs(float(rot.angles[-1, PLANES.index("xw")]))
    expect = base * tl.duration
    check("silence: object nearly still, only drift",
          act < 0.02 and exc < 0.02,
          f"max rate sd {act:.5f}, max excitation {exc:.5f}, "
          f"xw travel {travel:.3f} rad vs drift-only {expect:.3f}")

    # -- isolated kick ---------------------------------------------------
    tl, rot = build(synth.isolated_loop("kick", 16.0, SR), scratch, "kick", cfg)
    xw, yw, zw = (plane_activity(rot, p) for p in ("xw", "yw", "zw"))
    check("isolated kick loop: clear xw response, near-zero zw",
          xw > 0.10 and zw < 0.12 * xw,
          f"xw {xw:.4f}  yw {yw:.4f}  zw {zw:.4f}  (zw/xw {zw / max(xw,1e-9):.4f})")

    # Ring-out, measured on a *single* impulse. In a 120 BPM loop the next
    # kick arrives every 0.5 s while the ring period is 1.1 s, so the
    # oscillator is re-excited before it can cross zero and a loop cannot show
    # the ring-out even when it is working correctly.
    one = np.zeros(int(4.0 * SR), dtype=np.float32)
    from tests.test_drivers import kick as kick_shot
    ks = kick_shot(SR)
    one[int(1.0 * SR):int(1.0 * SR) + len(ks)] = ks
    tl1, rot1 = build(one, scratch, "one_kick", cfg)
    d = rot1.disp[:, 0]
    pk = int(np.argmax(np.abs(d)))
    tail = d[pk:pk + int(2.0 * tl1.rate)]
    crossings = int(np.sum(np.diff(np.signbit(tail)) != 0))
    decay = abs(tail[-1]) / max(abs(tail[0]), 1e-9)
    check("kick response rings out rather than stepping",
          crossings >= 2 and decay < 0.1,
          f"{crossings} zero crossings in 2 s, decayed to {decay:.3f} of peak")

    # -- isolated hi-hat: the inverse -------------------------------------
    tl, rot = build(synth.isolated_loop("hat", 16.0, SR), scratch, "hat", cfg)
    xw, yw, zw = (plane_activity(rot, p) for p in ("xw", "yw", "zw"))
    check("isolated hi-hat loop: clear zw response, near-zero xw",
          zw > 0.10 and xw < 0.12 * zw,
          f"xw {xw:.4f}  yw {yw:.4f}  zw {zw:.4f}  (xw/zw {xw / max(zw,1e-9):.4f})")

    # -- sine sweep -> d_w monotonic --------------------------------------
    tl, rot = build(synth.sine_sweep(20.0, SR, 100.0, 10000.0), scratch, "sweep", cfg)
    n = len(rot.d_w)
    trim = slice(int(0.06 * n), int(0.94 * n))       # ignore the fade in/out
    dw = rot.d_w[trim]
    # coarse-grain before testing monotonicity: the requirement is that d_w
    # tracks the sweep, not that it is monotone sample by sample
    b = dw[:len(dw) // 40 * 40].reshape(40, -1).mean(axis=1)
    down = int(np.sum(np.diff(b) < 0))
    corr = float(np.corrcoef(np.arange(len(b)), b)[0, 1])
    check("sine sweep 100 Hz -> 10 kHz: d_w moves monotonically",
          down >= 36 and corr < -0.95,
          f"{down}/39 steps decreasing, corr with time {corr:+.4f}, "
          f"d_w {b[0]:.3f} -> {b[-1]:.3f}")

    width = max(len(n) for n, _, _ in RESULTS)
    for name, ok, detail in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:{width}s}  {detail}")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{n_ok}/{len(RESULTS)} passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
