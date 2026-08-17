"""Phase 6: the GPU raymarcher.

Motion blur is real temporal supersampling: output frame n renders S subframes
at times t_n + (s + 0.5)/(S*fps), each with the rotation state cached for that
subframe, accumulated in linear light before any tonemapping. It is emphatically
not a screen-space directional blur - the whole point is that the smeared arcs
follow the actual 4D motion, which a post-process cannot know about.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from . import rot4

_KERNEL_SRC = Path(__file__).with_name("kernel.cu")
_lock = threading.Lock()
_cache: dict = {}

OBJECTS = ("duocylinder", "clifford", "gyroid", "tesseract", "metaballs")


def _modules():
    """Compile once per process. NVRTC ships inside the cupy wheel, so this
    needs no system CUDA toolkit."""
    with _lock:
        if "march" not in _cache:
            import cupy as cp

            src = _KERNEL_SRC.read_text()
            opts = ("--use_fast_math",)
            _cache["march"] = cp.RawKernel(src, "march", options=opts)
            _cache["overlay"] = cp.RawKernel(src, "overlay", options=opts)
        return _cache["march"], _cache["overlay"]


def object_params(name: str, cfg: dict) -> tuple[int, float, float, float]:
    o = cfg["render6"]["objects"][name]
    return (OBJECTS.index(name), float(o["a"]), float(o["b"]), float(o["c"]))


def _metaball_centres(tl, k: int, n: int = 7) -> np.ndarray:
    """Metaball centres driven by chroma: each ball owns a pitch class, and
    the loudest classes push their ball outward.

    The radii have to stay comparable to the spread or the balls never touch,
    and "metaballs" that only ever fly apart as separate spheres are just
    spheres. Keeping max spread close to the ball radius means loud pitch
    classes pull their ball out of the mass and quiet ones let it merge back.
    """
    out = np.zeros((n, 5), dtype=np.float32)
    for i in range(n):
        ch = tl.get(f"chroma{(i * 12 // n):02d}")
        amp = float(ch[k]) if ch is not None else 0.5
        a = 2.0 * np.pi * i / n
        r = 0.16 + 0.34 * amp
        out[i] = (r * np.cos(a), r * np.sin(a),
                  r * np.cos(a * 2.3 + 1.1), r * np.sin(a * 1.7 + 0.4),
                  0.30 + 0.16 * amp)
    return out


def object_for_frame(rot, tl, cfg: dict, k: int) -> str:
    """Which 4D object is being rendered, switched at segment boundaries."""
    rcfg = cfg["render6"]
    seq = list(rcfg.get("object_sequence") or [rcfg["object"]])
    if not rcfg.get("switch_on_segments", False) or len(seq) == 1:
        return rcfg["object"]
    seg = int(rot.segment_of[min(k, len(rot.segment_of) - 1)])
    return seq[seg % len(seq)]


def render(n: int, rot, tl, cfg: dict, width: int, height: int,
           flash=False, preview: bool | None = None) -> np.ndarray:
    """Render output frame `n`. A pure function of the frame index.

    Nothing here reads mutable state: the rotation timeline is precomputed, and
    every random value is seeded from (frame, subframe, sample, pixel). That is
    what makes resume reproducible and frame-parallelism free.
    """
    import cupy as cp

    march_k, overlay_k = _modules()
    rcfg = cfg["render6"]
    q = rcfg["preview"] if preview else rcfg["quality"]

    S_all = tl.subframes
    n_sub = int(q["subframes"])
    # Pick evenly spaced subframes from within this frame's exposure. Frame n
    # covers [n/fps, (n+1)/fps); subframe s of S sits at t_n + (s+0.5)/(S*fps).
    if n_sub >= S_all:
        picks = list(range(S_all))
    else:
        picks = [int((i + 0.5) * S_all / n_sub) for i in range(n_sub)]

    accum = cp.zeros(width * height * 3, dtype=cp.float32)
    threads = 128
    blocks = (width * height + threads - 1) // threads

    cam = rcfg["camera"]
    ctrl = rcfg["control"]

    for s in picks:
        k = min(n * S_all + s, rot.angles.shape[0] - 1)
        R = cp.asarray(rot4.from_angles(rot.angles[k]).astype(np.float32).ravel())

        name = object_for_frame(rot, tl, cfg, k)
        obj, pa, pb, pc = object_params(name, cfg)
        balls = _metaball_centres(tl, k) if name == "metaballs" else np.zeros((1, 5), np.float32)
        balls_d = cp.asarray(balls.ravel().astype(np.float32))

        d_w = float(rot.d_w[k])
        w_slice = float(rot.w_slice[k])
        persp = d_w / max(d_w - w_slice, 1e-3)

        seg = int(rot.segment_of[k])
        # Camera repositions and the palette shifts at segment boundaries -
        # discrete changes keyed to structure, so the visual has sections too.
        # Camera repositions per segment, but the orbit must stay bounded.
        # Accumulating a per-segment increment carried the camera ~95 degrees
        # round by the end of the track, which swung the world-anchored
        # reference object into the foreground and changed the composition
        # into something quite different from what was tuned.
        yaw = float(cam["yaw"]) + float(cam["yaw_per_segment"]) * np.sin(seg * 1.7)
        pitch = float(cam["pitch"]) + float(cam["pitch_per_segment"]) * np.sin(seg * 2.3 + 1.0)
        hue = (seg * float(rcfg["hue_per_segment"])) % 1.0
        iso_shift = 1.0 if bool(rot.iso_mask[min(k, len(rot.iso_mask) - 1)]) else 0.0

        march_k((blocks,), (threads,), (
            R, balls_d, accum,
            np.int32(width), np.int32(height),
            np.float32(w_slice), np.float32(persp),
            np.float32(cam["distance"]), np.float32(yaw), np.float32(pitch),
            np.float32(cam["fov"]),
            np.float32(q["aperture"]), np.float32(cam["focus"]),
            np.int32(obj), np.float32(pa), np.float32(pb), np.float32(pc),
            np.int32(balls.shape[0]), np.float32(rcfg["objects"]["metaballs"]["k"]),
            np.float32(rot.angles[k][0]),          # control object: xy only
            np.float32(ctrl["scale"]), np.float32(ctrl["x"]),
            np.float32(ctrl["y"]),
            np.int32(1 if ctrl["show"] else 0),
            np.float32(hue), np.float32(iso_shift), np.float32(rcfg["cell_scale"]),
            np.float32(rcfg["exposure"]),
            # Each object reaches a different distance in w; the tint ramp has to
            # span that shape's own extent or it clips at both ends.
            np.float32(rcfg["objects"][name].get("w_extent", rcfg["w_extent"])),
            np.int32(q["spp"]), np.int32(q["max_steps"]),
            np.int32(q["ao_steps"]), np.int32(q["shadow_steps"]),
            np.float32(rcfg["objects"][name].get("step_scale", 0.85)),
            np.float32(q["normal_eps"]),
            np.uint32((n * 8191 + s * 131 + 17) & 0xFFFFFFFF),
        ))

    accum /= np.float32(len(picks))

    if rcfg["w_readout"]:
        frac = float(np.clip(0.5 + 0.5 * rot.w_slice[min(n * S_all, len(rot.w_slice) - 1)]
                             / max(rcfg["w_extent"], 1e-6), 0.0, 1.0))
        overlay_k((blocks,), (threads,), (
            accum, np.int32(width), np.int32(height),
            np.float32(frac), np.float32(rcfg["w_readout_alpha"])))

    img = cp.asnumpy(accum).reshape(height, width, 3)
    return img
