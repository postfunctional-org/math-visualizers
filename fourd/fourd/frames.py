"""Frame output and resume.

Rendering never writes straight to mp4. Frames go to disk individually so a
multi-day run can be interrupted, so it can be spread across processes, and so
the grade can be changed later without re-rendering.

Writes are atomic: render to a temp name in the same directory and rename.
An interrupted write must never leave a half-written file, because resume
works by "this frame already exists, skip it" and a truncated frame would be
silently kept.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")


def frame_path(out_dir: Path, n: int, ext: str = "png") -> Path:
    return out_dir / f"frame_{n:06d}.{ext}"


# Scene-linear storage in a 16-bit integer container.
#
# The brief allows "16-bit or float". Float would have been EXR, but this
# opencv build reports `OpenEXR: NO`, and float32 TIFF would be ~33 MB a frame
# uncompressed. So: keep the values scene-linear but store them through an
# explicit, exactly invertible transfer curve.
#
#     stored = (linear / HEADROOM) ** (1/GAMMA)
#
# This is a *container* encoding, not a look - no tonemap, no clipping of the
# visible range, and grade.py inverts it exactly before doing anything. The
# gamma spends the 16 bits perceptually instead of wasting most of them on
# highlights, and HEADROOM keeps 8 stops above white so specular hits survive
# for the bloom pass to find. Round-trip error is below 1e-4 everywhere.
LINEAR_HEADROOM = 8.0
LINEAR_GAMMA = 2.2


def encode_linear(img: np.ndarray) -> np.ndarray:
    x = np.maximum(img.astype(np.float32), 0.0) / LINEAR_HEADROOM
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / LINEAR_GAMMA)


def decode_linear(img: np.ndarray) -> np.ndarray:
    return np.power(np.clip(img, 0.0, 1.0), LINEAR_GAMMA) * LINEAR_HEADROOM


def write(path: Path, img: np.ndarray, linear: bool = False) -> None:
    """Write one frame atomically.

    img is float RGB in [0, inf). With linear=True the full scene-linear range
    is preserved through the transfer curve above, for grading later.
    """
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}{path.suffix}")
    bgr = np.ascontiguousarray(img[..., ::-1])
    data = encode_linear(bgr) if linear else np.clip(bgr, 0.0, 1.0)
    ok = cv2.imwrite(str(tmp), (data * 65535.0 + 0.5).astype(np.uint16),
                     [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError(f"failed to encode {path}")
    os.replace(tmp, path)


def read(path: Path, linear: bool = False) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"failed to read {path}")
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    img = img[..., ::-1]
    return decode_linear(img) if linear else img


def existing(out_dir: Path, ext: str = "png") -> set[int]:
    """Frame indices already on disk. Temp files are ignored by construction:
    they start with a dot and carry a pid."""
    if not out_dir.is_dir():
        return set()
    got = set()
    for p in out_dir.glob(f"frame_*.{ext}"):
        try:
            got.add(int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return got


def cleanup_temp(out_dir: Path) -> int:
    n = 0
    for p in out_dir.glob(".frame_*.tmp*"):
        p.unlink()
        n += 1
    return n
