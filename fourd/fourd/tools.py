"""Phase 5: preview and iteration tooling.

Built before the expensive renderer, not after. With frames measured in tens
of seconds, the difference between "look at one frame, guess, re-render" and
"look at 24 frames spread across the track, or the same shot with one constant
varied five ways" is the difference between tuning this in an afternoon and
never tuning it at all.
"""
from __future__ import annotations

import copy
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


def contact_sheet(render_fn, tl, rot, cfg: dict, out: Path, n: int = 24,
                  cols: int = 6, width: int = 480, height: int = 202,
                  t0: float | None = None, t1: float | None = None,
                  label: bool = True) -> Path:
    """Render n frames spread evenly across the track into one grid image.

    The fastest way to find out whether a track's worth of output has variety
    or whether every minute of it looks the same - which is not visible from
    any single frame, and is expensive to discover after the fact.
    """
    import cv2

    t0 = 0.0 if t0 is None else t0
    t1 = tl.duration if t1 is None else t1
    idx = np.linspace(int(t0 * tl.fps), min(int(t1 * tl.fps), tl.n_frames - 1),
                      n).astype(int)

    rows = int(np.ceil(n / cols))
    sheet = np.zeros((rows * height, cols * width, 3), dtype=np.float32)
    for i, f in enumerate(idx):
        img = render_fn(int(f), rot, tl, cfg, width, height)
        r, c = divmod(i, cols)
        sheet[r * height:(r + 1) * height, c * width:(c + 1) * width] = img
        if label:
            t = f / tl.fps
            cv2.putText(sheet, f"{int(t // 60)}:{t % 60:05.2f}",
                        (c * width + 6, r * height + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0.85, 0.85, 0.95), 1,
                        cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.clip(sheet[..., ::-1], 0, 1) * 65535.0)
    return out


def set_path(cfg: dict, dotted: str, value) -> dict:
    out = copy.deepcopy(cfg)
    node = out
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node[p]
    node[parts[-1]] = value
    return out


def parameter_sweep(render_fn, build_rot, tl, cfg: dict, param: str,
                    values: list, out_dir: Path, t0: float, t1: float,
                    width: int = 640, height: int = 270,
                    fps: float | None = None, audio: Path | None = None) -> Path:
    """Render the same short range N times with one parameter varied, tiled
    side by side into one video.

    This is how the oscillator constants actually get tuned: k and c are not
    numbers anyone can pick correctly by reasoning, only by watching four
    versions of the same eight bars next to each other.
    """
    import cv2

    from . import encode as E
    from . import frames as F

    fps = tl.fps if fps is None else fps
    lo = max(0, int(t0 * tl.fps))
    hi = min(tl.n_frames, int(t1 * tl.fps))
    cols = len(values)

    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = out_dir / "tiles"
    if tiles_dir.exists():
        shutil.rmtree(tiles_dir)
    tiles_dir.mkdir()

    print(f"sweep: {param} over {values}, frames {lo}-{hi} "
          f"({(hi - lo) / tl.fps:.1f}s) x{cols}")
    rots = []
    for v in values:
        c2 = set_path(cfg, param, v)
        print(f"  building rotation for {param}={v}")
        rots.append(build_rot(tl, c2))

    t_start = time.time()
    for i, n in enumerate(range(lo, hi)):
        row = np.zeros((height, cols * width, 3), dtype=np.float32)
        for j, v in enumerate(values):
            c2 = set_path(cfg, param, v)
            img = render_fn(n, rots[j], tl, c2, width, height)
            row[:, j * width:(j + 1) * width] = img
            cv2.putText(row, f"{param.split('.')[-1]}={v}",
                        (j * width + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0.9, 0.9, 1.0), 1, cv2.LINE_AA)
        F.write(tiles_dir / f"frame_{i:06d}.png", row, linear=False)
        if i % 30 == 0:
            el = time.time() - t_start
            print(f"\r  {i + 1}/{hi - lo}  {(i + 1) / max(el, 1e-9):.1f} fps",
                  end="", flush=True)
    print()

    mp4 = out_dir / f"sweep_{param.replace('.', '_')}.mp4"
    aud = audio
    if aud is not None:
        trimmed = out_dir / "audio.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(aud),
                        "-ss", f"{t0}", "-to", f"{t1}", "-c", "copy",
                        str(trimmed)], check=True)
        aud = trimmed
        E.encode(tiles_dir, aud, mp4, fps, crf=18, preset="medium")
    else:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
                        "-i", str(tiles_dir / "frame_%06d.png"),
                        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                        "-pix_fmt", "yuv420p", str(mp4)], check=True)
    print(f"sweep -> {mp4}")
    return mp4
