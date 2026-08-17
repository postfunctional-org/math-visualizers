"""Screen a rendered video for photosensitive-flash risk.

Counts *flashes* the way the accessibility guidance defines them -- a pair of
opposing changes in relative luminance of at least 10%, where the darker state
is below 0.80 -- and reports the worst one-second window. The commonly cited
limit is more than three in any one second.

Two mistakes are easy to make here and this tool exists because both were made
by hand first:

  * Thresholding against the *video's own* luminance range instead of an
    absolute 10%. A dark video has a small range, so "10% of range" can be a
    third of the real threshold and everything trips it.
  * Counting single transitions rather than opposing pairs, which turns a slow
    drift or a monotonic decay ramp into a run of phantom "flashes".

Between them those two errors overstated the flash rate of a real render by
about 5x.

Scope: this reads frame-average luminance, so it is a whole-frame proxy. The
guidance concerns flashing over more than ~25% of a 10-degree field, so a small
bright element strobing against a still background will be under-reported, and
a full-frame change is measured about right. Red-flash (saturated red
transitions) is not covered at all.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# WCAG-style general flash thresholds
FLASH_DELTA = 0.10  # minimum relative-luminance change either way
DARK_STATE = 0.80  # the darker of the pair must sit below this
LIMIT = 3  # more than this many in any one second fails


def frame_luma(path: str, probe_h: int = 90) -> tuple[list[float], float]:
    """Per-frame average luma (0..1, linearised) plus the frame rate."""
    fps = 60.0
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True).stdout.strip()
        if "/" in out:
            a, b = out.split("/")
            fps = float(a) / float(b)
        elif out:
            fps = float(out)
    except Exception:
        pass

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        stats = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", path,
             "-vf", f"scale=-2:{probe_h},signalstats,"
                    f"metadata=print:key=lavfi.signalstats.YAVG:file={stats}",
             "-f", "null", "-"],
            check=True)
        raw = [float(m.group(1)) for m in
               re.finditer(r"YAVG=([\d.]+)", Path(stats).read_text())]
    finally:
        Path(stats).unlink(missing_ok=True)
    if not raw:
        raise SystemExit(f"no frames read from {path}")

    # Y' is gamma-encoded and usually limited-range; relative luminance is
    # linear. Approximating the transfer with gamma 2.2 matters a lot in dark
    # material -- skipping it materially overcounts.
    out_l = []
    for y in raw:
        v = (y - 16.0) / 219.0
        v = min(max(v, 0.0), 1.0)
        out_l.append(v ** 2.2)
    return out_l, fps


def transitions(lum: list[float], delta: float) -> list[tuple[int, float, float]]:
    """Direction-alternating luminance transitions of at least `delta`.

    Tracks running extremes and only fires on a reversal, so a monotonic ramp
    -- however long -- is one transition, not a run of them. Returns
    (frame, from_level, to_level).
    """
    res: list[tuple[int, float, float]] = []
    lo = hi = lum[0]
    direction = 0
    for i, x in enumerate(lum):
        hi = max(hi, x)
        lo = min(lo, x)
        if direction != -1 and hi - x >= delta:
            res.append((i, hi, x))
            direction, lo, hi = -1, x, x
        elif direction != 1 and x - lo >= delta:
            res.append((i, lo, x))
            direction, lo, hi = 1, x, x
    # the darker state of the pair must be below DARK_STATE to count
    return [t for t in res if min(t[1], t[2]) < DARK_STATE]


def check(path: str, delta: float, limit: int) -> bool:
    lum, fps = frame_luma(path)
    tr = transitions(lum, delta)
    win = max(1, int(round(fps)))

    # each transition pairs with its predecessor, so transitions inside a
    # one-second window is the flash count for that window
    peak, peak_at = 0, 0
    for start in range(0, len(lum), max(1, win // 10)):
        c = sum(1 for t in tr if start <= t[0] < start + win)
        if c > peak:
            peak, peak_at = c, start
    d1 = max((abs(lum[i] - lum[i - 1]) for i in range(1, len(lum))), default=0.0)

    ok = peak <= limit
    verdict = "PASS" if peak < limit else ("AT LIMIT" if ok else "OVER LIMIT")
    print(f"{Path(path).name}")
    print(f"  {len(lum)} frames @ {fps:.2f} fps   mean luminance {sum(lum)/len(lum):.3f}")
    print(f"  transitions >= {delta:.2f}: {len(tr)}")
    print(f"  peak flashes in any 1s: {peak}  (limit {limit})  at {peak_at/fps:6.1f}s")
    print(f"  largest single-frame step: {d1:.3f}")
    print(f"  -> {verdict}")
    if tr and peak >= limit:
        worst = [t for t in tr if peak_at <= t[0] < peak_at + win]
        print("     " + "  ".join(f"{t[0]/fps:.2f}s" for t in worst))
    print()
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("videos", nargs="+")
    p.add_argument("--delta", type=float, default=FLASH_DELTA,
                   help="minimum relative-luminance change counted as a transition")
    p.add_argument("--limit", type=int, default=LIMIT,
                   help="flashes per second that constitutes a failure")
    args = p.parse_args()

    ok = True
    for v in args.videos:
        ok &= check(v, args.delta, args.limit)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
