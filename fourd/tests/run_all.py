#!/usr/bin/env python
"""Run every acceptance test the brief asks for, in order of cost.

    ./tests/run_all.py           # everything
    ./tests/run_all.py --fast    # skip the ones that render frames
"""
from __future__ import annotations
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES = [
    ("4D math (incl. drift at 1e5 compositions)", "test_rot4.py",         False),
    ("drum drivers: isolated-loop leakage",       "test_drivers.py",      False),
    ("drum drivers vs the real track's stems",    "test_track_drivers.py", False),
    ("mapping: silence / kick / hat / sweep",     "test_mapping.py",      False),
    ("sync: click test through to the mp4",       "test_sync.py",         True),
    ("determinism, resume, frame-parallel",       "test_determinism.py",  True),
]

def main() -> int:
    fast = "--fast" in sys.argv
    results = []
    for name, script, renders in SUITES:
        if fast and renders:
            print(f"SKIP  {name}")
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "tests" / script)],
                           cwd=ROOT, capture_output=True, text=True)
        ok = r.returncode == 0
        results.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({time.time()-t0:.0f}s)")
        if not ok:
            print(r.stdout[-3000:])
            print(r.stderr[-2000:])
    n = sum(1 for _, ok in results if ok)
    print(f"\n{n}/{len(results)} suites passed")
    return 0 if n == len(results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
