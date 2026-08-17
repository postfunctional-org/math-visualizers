"""Phase 8: tonemap from linear to display, grade, encode.

The rendered frames are kept exactly as rendered - linear, unclamped. Grading
reads them and writes the video, so changing the look costs minutes rather
than re-rendering for days. Nothing here is ever baked into a frame file.

Graded frames are piped straight into ffmpeg as raw video rather than written
out as a second image sequence: the intermediate would be another ~100 GB and
buys nothing.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def aces(x: np.ndarray) -> np.ndarray:
    """Narkowicz's ACES filmic approximation. Rolls highlights off smoothly
    instead of clipping them, which matters here because specular hits on a
    raymarched surface run far above 1.0."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def reinhard(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + x)


TONEMAPS = {"aces": aces, "reinhard": reinhard,
            "none": lambda x: np.clip(x, 0.0, 1.0)}


def bloom(img: np.ndarray, threshold: float, strength: float,
          radius: float) -> np.ndarray:
    """Add a soft glow around anything above `threshold`, in linear light.

    Done before tonemapping, because bloom is a lens/sensor effect on incoming
    radiance; applying it after the curve makes highlights look pasted on.
    """
    import cv2

    if strength <= 0.0:
        return img
    bright = np.maximum(img - threshold, 0.0)
    k = max(3, int(radius) | 1)
    blur = cv2.GaussianBlur(bright, (k, k), radius * 0.5)
    return img + blur * strength


def apply_grade(img: np.ndarray, g: dict) -> np.ndarray:
    """linear scene -> display-referred sRGB in [0,1]."""
    x = np.maximum(img.astype(np.float32), 0.0) * float(g["exposure"])

    if float(g.get("bloom_strength", 0.0)) > 0:
        x = bloom(x, float(g["bloom_threshold"]), float(g["bloom_strength"]),
                  float(g["bloom_radius"]))

    x = TONEMAPS[g.get("tonemap", "aces")](x)

    # saturation, around Rec.709 luma
    sat = float(g.get("saturation", 1.0))
    if sat != 1.0:
        lum = (x * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
        x = np.clip(lum + (x - lum) * sat, 0.0, 1.0)

    # contrast about a pivot
    con = float(g.get("contrast", 1.0))
    if con != 1.0:
        p = float(g.get("pivot", 0.42))
        x = np.clip((x - p) * con + p, 0.0, 1.0)

    lift = float(g.get("lift", 0.0))
    if lift:
        x = np.clip(x * (1.0 - lift) + lift, 0.0, 1.0)

    vig = float(g.get("vignette", 0.0))
    if vig > 0:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        x = x * (1.0 - vig * np.clip(r - 0.55, 0, None) ** 2)[..., None]

    # linear -> sRGB transfer
    x = np.clip(x, 0.0, 1.0)
    x = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(x, 0.0, 1.0)


def grade_to_video(frames_dir: Path, audio: Path, out: Path, fps: float,
                   g: dict, ext: str = "png", linear: bool = True, crf: int = 16,
                   preset: str = "slower", indices: list[int] | None = None,
                   progress_every: int = 200) -> Path:
    """Read frames, grade, pipe raw RGB into ffmpeg."""
    import time

    from . import frames as F

    files = sorted(frames_dir.glob(f"frame_*.{ext}"))
    if indices is not None:
        want = set(indices)
        files = [p for p in files if int(p.stem.split("_")[1]) in want]
    if not files:
        raise SystemExit(f"no frame_*.{ext} in {frames_dir}")

    probe = F.read(files[0], linear=linear)
    h, w = probe.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
        "-framerate", str(fps), "-i", "-",
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
        # A trace of dithered noise before quantization. Smooth raymarched
        # gradients band at any bitrate without it.
        "-vf", "noise=alls=1:allf=t+u,format=yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "320k",
        "-movflags", "+faststart", "-shortest", str(out),
    ]
    print(f"grading {len(files)} frames at {w}x{h} -> {out}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, p in enumerate(files):
            img = F.read(p, linear=linear)
            rgb = (apply_grade(img, g) * 255.0 + 0.5).astype(np.uint8)
            proc.stdin.write(rgb.tobytes())
            if (i + 1) % progress_every == 0 or i + 1 == len(files):
                el = time.time() - t0
                print(f"\r  {i + 1}/{len(files)}  {(i + 1) / max(el, 1e-9):.1f} fps",
                      end="", flush=True)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    print()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with {rc}")
    return out
