#!/usr/bin/env python
"""Phase 8 CLI: grade a rendered frame directory into the final video.

    ./grade.py out/Glassy_Bell_march            # whole render
    ./grade.py out/... --exposure 1.6 --crf 12  # try a different look
"""
from __future__ import annotations
import argparse, json, subprocess, time
from pathlib import Path
from fourd import config as C, grade as G, encode as E

ap = argparse.ArgumentParser()
ap.add_argument("render_dir", type=Path)
ap.add_argument("--audio", type=Path, default=None)
ap.add_argument("--out", type=Path, default=None)
ap.add_argument("--config", type=Path, default=None)
ap.add_argument("--fps", type=float, default=None)
ap.add_argument("--crf", type=int, default=None)
ap.add_argument("--exposure", type=float, default=None)
ap.add_argument("--contrast", type=float, default=None)
ap.add_argument("--saturation", type=float, default=None)
ap.add_argument("--tonemap", default=None)
a = ap.parse_args()

cfg = C.load(a.config)
rj = a.render_dir / "render.json"
stamp = json.loads(rj.read_text()) if rj.exists() else {}
cj = a.render_dir / "config.json"
if cj.exists():
    cfg = C.Config(json.loads(cj.read_text()))   # grade what was actually rendered

g = dict(cfg["grade"])
for k in ("exposure", "contrast", "saturation", "tonemap"):
    if getattr(a, k) is not None:
        g[k] = getattr(a, k)

frames_dir = a.render_dir / "frames"
ext = "png"
linear = bool(stamp.get("linear", cfg["render"].get("linear_frames", False)))
fps = a.fps or float(cfg["render"]["fps"])
audio = a.audio or (a.render_dir / "audio_range.wav")
if not Path(audio).exists():
    import glob
    cands = sorted(glob.glob("work/*/audio.wav"))
    audio = Path(cands[-1]) if cands else None
out = a.out or (a.render_dir / f"{a.render_dir.name}_graded.mp4")

t0 = time.time()
G.grade_to_video(frames_dir, Path(audio), out, fps, g, ext=ext, linear=linear,
                 crf=a.crf or int(cfg["grade"]["crf"]),
                 preset=str(cfg["grade"]["preset"]))
info = E.probe_durations(out)
try:
    commit = subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
except Exception:
    commit = "unknown"
side = out.with_suffix(".txt")
side.write_text(
    f"output: {out}\nframes: {info['n_frames']}\nfps: {fps}\n"
    f"video_duration: {info['video_duration']:.4f}\n"
    f"audio_duration: {info['audio_duration']:.4f}\n"
    f"grade: {json.dumps(g, sort_keys=True)}\n"
    f"render_stamp: {json.dumps(stamp, sort_keys=True)}\n"
    f"commit: {commit}\ngrade_seconds: {time.time()-t0:.1f}\n")
print(f"{out}  ({info['n_frames']} frames, video {info['video_duration']:.3f}s, "
      f"audio {info['audio_duration']:.3f}s)")
print(f"sidecar -> {side}")
