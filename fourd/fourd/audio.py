"""Audio decode via ffmpeg.

Two things this module exists to guarantee:

1. Duration comes from the decoded sample count, never from container
   metadata. Container metadata lies; `Glassy Bell.mp3` for instance reports a
   start_time of 0.023021 s, which is 1.4 frames at 60 fps.

2. There is exactly one canonical decode of the audio. Analysis reads it and
   the final mux reads it, so "sample 0" means the same instant in both. The
   source mp3 also carries an attached MJPEG cover-art stream, which is
   another way a naive `-i track.mp3` mux goes wrong.

Decoding mp3 -> wav at the file's own 48 kHz is not resampling; it just moves
the encoder-delay problem to one place where it can be verified once (the
Phase 3 click test) instead of being latent everywhere.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _need(tool: str) -> str:
    p = shutil.which(tool)
    if p is None:
        raise RuntimeError(f"{tool} not found on PATH")
    return p


def file_hash(path: str | Path) -> str:
    """sha256 of the source file bytes, truncated. Keys every cache."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        [_need("ffprobe"), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, check=True, text=True,
    ).stdout
    return json.loads(out)


def decode(path: str | Path, sr: int = 48000, mono: bool = False) -> np.ndarray:
    """Decode to float32. Returns (n,) if mono else (2, n).

    `-vn` drops attached cover art. `-map 0:a:0` pins the first audio stream.
    """
    ch = 1 if mono else 2
    cmd = [
        _need("ffmpeg"), "-v", "error", "-nostdin",
        "-i", str(path),
        "-map", "0:a:0", "-vn",
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(ch), "-ar", str(sr),
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    a = np.frombuffer(raw, dtype="<f4")
    if mono:
        return np.ascontiguousarray(a)
    n = a.size // 2
    return np.ascontiguousarray(a[: n * 2].reshape(n, 2).T)


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    """Write float32 PCM wav. x is (n,) or (channels, n)."""
    import soundfile as sf

    data = x.T if x.ndim == 2 else x
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(data, dtype=np.float32), sr,
             subtype="FLOAT")


def canonical_wav(src: str | Path, work: Path, sr: int) -> tuple[Path, np.ndarray]:
    """Decode `src` once into work/audio.wav and return (path, samples).

    Every later stage - analysis, stems, the final mux - uses this file, so
    frame 0 and sample 0 refer to the same instant by construction.
    """
    work.mkdir(parents=True, exist_ok=True)
    dst = work / "audio.wav"
    x = decode(src, sr=sr, mono=False)
    if not dst.exists():
        write_wav(dst, x, sr)
    return dst, x


def duration_of(x: np.ndarray, sr: int) -> float:
    """Duration from decoded sample count. The only trustworthy source."""
    n = x.shape[-1]
    return n / float(sr)


def n_frames(duration_s: float, fps: int) -> int:
    return int(round(duration_s * fps))
