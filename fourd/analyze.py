#!/usr/bin/env python
"""Phase 1 CLI: analyze an audio file into a cached feature timeline.

    ./analyze.py "Glassy Bell.mp3"
    ./analyze.py "Glassy Bell.mp3" --zoom 60 75    # detail plot of a window
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fourd import config as C
from fourd import plots
from fourd.analyze import analyze, cache_paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--force", action="store_true",
                    help="recompute even if a cached timeline exists")
    ap.add_argument("--zoom", nargs=2, type=float, metavar=("T0", "T1"),
                    default=None, help="also write a zoomed plot of a window")
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()

    cfg = C.load(args.config)
    tl = analyze(args.audio, cfg, force=args.force)
    print()
    print(tl.summary())

    work, _, key = cache_paths(args.audio, cfg)
    stem = args.audio.stem.replace(" ", "_")
    p = plots.diagnostic(tl, args.audio, args.out / f"{stem}_features.png")
    print(f"\nplot: {p}")
    p2 = plots.ssm_plot(tl, args.out / f"{stem}_ssm.png")
    print(f"plot: {p2}")
    if args.zoom:
        p3 = plots.diagnostic(tl, args.audio,
                              args.out / f"{stem}_zoom_{args.zoom[0]:.0f}-{args.zoom[1]:.0f}.png",
                              t0=args.zoom[0], t1=args.zoom[1])
        print(f"plot: {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
