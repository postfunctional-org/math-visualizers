"""Render an expression over a music track, one frame per FFT frame.

Frames are piped to ffmpeg as raw RGB while they are computed, so encoding
overlaps with rendering and nothing is buffered to disk in between.
"""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np

import audio as audio_mod
from pretty_graph import DEFAULT_HEIGHT, DEFAULT_WIDTH, render


def _hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def frame_variables(a, i: int) -> dict:
    """Everything frame i of `a` puts in scope: the bands, plus where we are.

    `t` runs 0 at the first frame to 1 at the last, so an expression can lean
    on it to move through a whole arrangement over the length of the track.
    With --start/--duration it spans the rendered clip, not the source file.
    """
    i = int(np.clip(i, 0, a.n_frames - 1))
    return {
        **a.frame(i),
        # the same values as an array, so a callable can loop over them and
        # an overlay can read exactly what the field was handed
        "bands": np.concatenate([[a.level[i]], a.bands[:, i]]).astype(float),
        "t": i / max(1, a.n_frames - 1),
        # song time, not clip time: a preset gated on the track's own
        # structure would otherwise see --start 101 as second zero
        "secs": a.offset + i / a.fps,
        "frame": float(i),
    }


def render_video(
    out,
    audio_path,
    *,
    fps: int = 30,
    n_bands: int = 8,
    start: float = 0.0,
    duration: float | None = None,
    smooth: float = 0.12,
    crf: int = 18,
    enc_preset: str = "medium",
    quiet: bool = False,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    overlay=None,
    **render_opts,
):
    """Render `audio_path` to `out`, returning the Analysis that drove it."""
    a = audio_mod.analyze(audio_path, fps=fps, n_bands=n_bands,
                          offset=start, duration=duration, smooth=smooth)
    if not quiet:
        print(f"{a.n_frames} frames  {_hms(a.seconds)}  {fps}fps  "
              f"{n_bands} bands  {width}x{height}", flush=True)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0",
        "-ss", f"{start:.6f}", *(["-t", f"{duration:.6f}"] if duration else []),
        "-i", str(audio_path),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", enc_preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out),
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except FileNotFoundError:
        raise SystemExit("ffmpeg not found; it is needed to write video")

    t0 = time.time()
    try:
        secs = a.n_frames / fps
        for i in range(a.n_frames):
            variables = frame_variables(a, i)
            rgb = render(width=width, height=height, variables=variables,
                         **render_opts)
            if overlay is not None:
                rgb = overlay.apply(rgb, i / fps, secs, variables["t"], variables)
            proc.stdin.write(rgb.tobytes())

            if not quiet and (i % 30 == 0 or i == a.n_frames - 1):
                done = i + 1
                rate = done / max(1e-6, time.time() - t0)
                eta = (a.n_frames - done) / max(1e-6, rate)
                print(f"\r  {done}/{a.n_frames}  {100 * done / a.n_frames:5.1f}%  "
                      f"{rate:4.1f} fps  eta {_hms(eta)}   ", end="", file=sys.stderr)
    except BrokenPipeError:
        raise SystemExit("ffmpeg closed the pipe early; run without -loglevel error to see why")
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if not quiet:
        print(f"\r  {a.n_frames} frames in {_hms(time.time() - t0)}"
              f"{' ' * 24}", file=sys.stderr)
    if proc.returncode:
        raise SystemExit(f"ffmpeg exited {proc.returncode}")
    return a
