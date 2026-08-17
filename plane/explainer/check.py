"""Verification helpers: contact sheets, per-window audio RMS, stream lengths.

`python3 check.py sheet FILE t0 t1 ...`   frames at those times -> check/sheet.jpg
`python3 check.py scan FILE [n]`          n frames spread over the whole file
`python3 check.py audio FILE [win]`       per-window RMS of the decoded audio
`python3 check.py streams FILE`           video and audio durations, separately
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "check"
TW, TH = 480, 270


def _font(size=22):
    fdir = Path(os.environ.get("MATHVIZ_FONTS",
                               "~/Music/_asv/Ronald/fonts")).expanduser()
    try:
        return ImageFont.truetype(str(fdir / "styled/SourceCodePro-Bold.otf"), size)
    except OSError:
        return ImageFont.load_default()


def grab(path, t, size=(TW, TH)):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
         "-frames:v", "1", "-vf", f"scale={size[0]}:{size[1]}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True).stdout
    n = size[0] * size[1] * 3
    if len(raw) < n:
        return np.zeros((size[1], size[0], 3), np.uint8)
    return np.frombuffer(raw[:n], np.uint8).reshape(size[1], size[0], 3)


def sheet(path, times, cols=4, name="sheet.jpg"):
    OUT.mkdir(exist_ok=True)
    rows = (len(times) + cols - 1) // cols
    g = Image.new("RGB", (TW * cols, TH * rows), (0, 0, 0))
    f = _font()
    for i, t in enumerate(times):
        im = Image.fromarray(grab(path, t))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 92, 30], fill=(0, 0, 0))
        d.text((8, 4), f"{t:.1f}s", font=f, fill=(255, 220, 90))
        g.paste(im, (TW * (i % cols), TH * (i // cols)))
    p = OUT / name
    g.save(p, quality=92)
    print(p)
    return p


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def streams(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,duration,nb_frames,width,height",
         "-of", "default=nw=1", str(path)],
        capture_output=True, text=True).stdout
    print(out.strip())
    print(f"container duration {duration(path):.3f}s")


def rms(path, win=1.0):
    sr = 16000
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le",
         "-ac", "1", "-ar", str(sr), "-"], capture_output=True).stdout
    y = np.frombuffer(raw, np.float32)
    n = int(sr * win)
    k = len(y) // n
    print(f"{len(y)/sr:.2f}s of audio, {win}s windows")
    for i in range(k):
        seg = y[i * n:(i + 1) * n]
        v = float(np.sqrt((seg ** 2).mean()))
        db = 20 * np.log10(max(v, 1e-9))
        print(f"  {i*win:6.1f}s  rms {v:.4f}  {db:6.1f} dB  "
              f"{'#' * int(max(0, (db + 60) / 2))}")
    return y


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "sheet":
        sheet(path, [float(a) for a in sys.argv[3:]])
    elif cmd == "scan":
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
        d = duration(path)
        sheet(path, [d * (i + 0.5) / n for i in range(n)], name="scan.jpg")
    elif cmd == "audio":
        rms(path, float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
    elif cmd == "streams":
        streams(path)
