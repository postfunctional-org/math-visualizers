#!/usr/bin/env python
"""Phase 4 checkpoint: plot the cached rotation timeline against the waveform."""
from __future__ import annotations
import argparse
from pathlib import Path
from fourd import config as C, mapping, rotplots
from fourd.analyze import analyze, cache_paths

ap = argparse.ArgumentParser()
ap.add_argument("audio", type=Path)
ap.add_argument("--config", type=Path, default=None)
ap.add_argument("--out", type=Path, default=Path("out"))
ap.add_argument("--zoom", nargs=2, type=float, default=None)
a = ap.parse_args()

cfg = C.load(a.config)
tl = analyze(a.audio, cfg)
work, _, key = cache_paths(a.audio, cfg)
path = work / f"rotation_{C.hash_of(cfg['mapping'], key)}.npz"
if path.exists():
    rot = mapping.RotationTimeline.load(path)
    print(f"rotation: cached -> {path}")
else:
    rot = mapping.build(tl, cfg); rot.save(path)

stem = a.audio.stem.replace(" ", "_")
print("plot:", rotplots.rotation_plot(tl, rot, a.audio, a.out / f"{stem}_rotation.png"))
if a.zoom:
    print("plot:", rotplots.rotation_plot(tl, rot, a.audio,
          a.out / f"{stem}_rotation_zoom.png", a.zoom[0], a.zoom[1]))
print(f"\nisoclinic windows: {rot.meta['iso_count']} ({rot.meta['iso_total_s']:.2f}s)")
for x, y in rot.iso_windows[:12]:
    print(f"  {x:7.3f} - {y:7.3f}  ({y-x:.3f}s)")
