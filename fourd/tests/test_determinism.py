"""Phase 7 checkpoint + acceptance tests: determinism and resume.

Three things must hold for a multi-day render to be trustworthy:

  1. Rendering the same frames twice gives byte-identical files.
  2. A run killed partway and restarted gives exactly what an uninterrupted
     run would have.
  3. Resuming with a changed config is refused rather than silently producing
     a video with a seam in it.

The first two only hold if every random value is a pure function of (frame,
subframe, sample, pixel) and never of a generator whose state depends on how
many frames were rendered before it. That failure mode is silent - the seam is
visible in the output but nothing errors - so it needs a test.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "Glassy Bell.mp3"
LO, HI = 1000 / 60.0, 1011 / 60.0        # frames 1000-1010 inclusive


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run(extra: list[str], out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "render.py"), str(AUDIO),
         "--renderer", "march", "--out", str(out), "--no-encode",
         "--range", f"{LO}", f"{HI}", "--width", "480", "--height", "202"] + extra,
        cwd=ROOT, capture_output=True, text=True)


def frames_dir(out: Path) -> Path:
    """Find the render directory. Its name is derived from the range, so it is
    discovered rather than guessed."""
    cands = sorted(out.glob("*/frames"))
    if not cands:
        raise SystemExit(f"no frames directory under {out}")
    return cands[0]


def frame_digests(d: Path) -> dict[int, str]:
    return {int(p.stem.split("_")[1]): digest(p)
            for p in sorted(d.glob("frame_*.png"))}


def main() -> int:
    scratch = ROOT / "work" / "_determinism"
    if scratch.exists():
        shutil.rmtree(scratch)
    ok = True

    # -- 1. same range twice -> byte identical ---------------------------
    a, b = scratch / "a", scratch / "b"
    for out in (a, b):
        r = run([], out)
        if r.returncode != 0:
            print(r.stdout[-2500:], r.stderr[-2500:])
            return 1
    da = frame_digests(frames_dir(a))
    db = frame_digests(frames_dir(b))
    same = da == db and len(da) > 0
    ok &= same
    print(f"1. determinism: {len(da)} frames rendered twice -> "
          f"{'byte-identical' if same else 'DIFFER'}")
    if not same:
        for k in sorted(set(da) | set(db)):
            if da.get(k) != db.get(k):
                print(f"     frame {k}: {da.get(k)} vs {db.get(k)}")

    # -- 2. interrupted run matches uninterrupted ------------------------
    c = scratch / "c"
    run([], c)
    cdir = frames_dir(c)
    keep = sorted(cdir.glob("frame_*.png"))[:4]      # simulate a kill at ~35%
    for p in sorted(cdir.glob("frame_*.png"))[4:]:
        p.unlink()
    print(f"2. resume: kept {len(keep)} frames, deleted the rest, restarting")
    r = run([], c)
    if r.returncode != 0:
        print(r.stdout[-2500:])
        return 1
    dc = frame_digests(cdir)
    resumed_ok = dc == da
    ok &= resumed_ok
    print(f"   resumed result vs uninterrupted -> "
          f"{'identical' if resumed_ok else 'DIFFERS'}")
    if not resumed_ok:
        for k in sorted(set(da) | set(dc)):
            if da.get(k) != dc.get(k):
                print(f"     frame {k}: {da.get(k)} vs {dc.get(k)}")

    # -- 3. changed config must refuse to resume -------------------------
    r = run(["--height", "204"], c)
    refused = r.returncode == 2 and "refusing to resume" in r.stdout
    ok &= refused
    print(f"3. changed config: {'refused, as it must' if refused else 'ALLOWED - BAD'}"
          f" (exit {r.returncode})")

    # -- 4. frame-parallel matches single-process ------------------------
    d = scratch / "d"
    r = run(["--jobs", "4"], d)
    if r.returncode != 0:
        print(r.stdout[-2500:], r.stderr[-2500:])
        return 1
    dd = frame_digests(frames_dir(d))
    par_ok = dd == da
    ok &= par_ok
    print(f"4. frame-parallel (4 processes) vs single -> "
          f"{'identical' if par_ok else 'DIFFERS'}")

    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
