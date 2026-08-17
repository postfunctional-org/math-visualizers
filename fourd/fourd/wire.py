"""Wireframe tesseract renderer.

This began as the Phase 3 skeleton - deliberately ugly, existing only so sync
bugs would surface while they were cheap. It is a deliverable now, so it does
the things that actually matter for a wireframe:

  * **Real temporal supersampling.** Output frame n accumulates S subframes at
    the rotation state cached for each, in linear light. On a wireframe this
    matters more than on a solid surface: an edge is one pixel wide, so without
    motion blur a fast w-rotation strobes badly, and with it the edges leave
    smeared arcs that trace the actual 4D path.
  * **Tapered, sub-pixel edges.** Each edge is drawn as a chain of quads whose
    half-width shrinks with depth, so lines thin out as they recede instead of
    stepping between integer thicknesses.
  * **Colour along the edge, not just per edge.** The w-tint is interpolated
    between the two endpoints, so an edge running from low w to high w shows
    the gradient rather than an average.

The one thing carried over unchanged from the skeleton is the reason any of
this is tinted at all: the eye cannot tell correct 4D rotation from arbitrary
morphing - both look like wobbling - so w has to be visible as data, not
inferable only from silhouette changes.
"""
from __future__ import annotations

import numpy as np

from . import rot4

_V, EDGES = rot4.tesseract()
# Normalize to unit 4D radius.
#
# The tesseract's vertices sit at (+-1,+-1,+-1,+-1), so its 4D radius is 2, not
# 1 - but d_w's range in the config (and the brief's "d_w ~ 2.5") is written for
# a unit-radius object. At double the radius the safety clamp that stops
# d_w - w going negative had to override the audio on 80% of frames, which
# quietly destroyed the spectral-centroid -> d_w channel: the object stopped
# inflating and contracting with the timbre. Scaling the object is the fix;
# the camera scale compensates for the apparent size.
VERTS = _V / 2.0
# w of each vertex before any rotation: the identity tag that lets a viewer
# track one region as it passes through another.
W_TAG = (_V[:, 3] + 1.0) * 0.5

# A plain 3D cube for the control object: 8 vertices, 12 edges.
_C_VERTS = np.array([[(1 if (i >> k) & 1 else -1) for k in range(3)]
                     for i in range(8)], dtype=np.float64)
_C_EDGES = np.array([(i, i ^ (1 << k)) for i in range(8) for k in range(3)
                     if i < (i ^ (1 << k))], dtype=np.int32)

_SHIFT = 4                     # cv2 fixed-point bits -> 1/16 px endpoints
_SH = 1 << _SHIFT


def _hue_rotate(c: np.ndarray, h: float) -> np.ndarray:
    """Rotate colours about the luma axis by h turns.

    The palette shift has to move the *output* colours. Adding the shift to the
    ramp's input instead - which is what this did first - slides every vertex
    toward one end of the ramp and clips them together, so the whole object
    goes one flat colour and w stops being readable at all. The mapping from w
    to ramp position must stay fixed; only the colours it yields may change.
    """
    if not h:
        return c
    a = 2.0 * np.pi * h
    ca, sa = np.cos(a), np.sin(a)
    lr, lg, lb = 0.213, 0.715, 0.072
    m = np.array([
        [lr + ca * (1 - lr) - sa * lr,   lg - ca * lg - sa * lg,        lb - ca * lb + sa * (1 - lb)],
        [lr - ca * lr + sa * 0.143,      lg + ca * (1 - lg) + sa * 0.140, lb - ca * lb - sa * 0.283],
        [lr - ca * lr - sa * (1 - lr),   lg - ca * lg + sa * lg,        lb + ca * (1 - lb) + sa * lb],
    ])
    return np.clip(c @ m.T, 0.0, None)


def _ramp(t, shift: float = 0.0, hue: float = 0.0) -> np.ndarray:
    """Cool-to-warm ramp over w. `shift` nudges the hue inside an isoclinic
    window - a subtle change in the colour ramp, not a flash. `hue` is the
    per-segment palette rotation."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    r = 0.16 + 0.84 * t
    g = 0.34 + 0.42 * np.sin(np.pi * t) - 0.14 * t
    b = 1.00 - 0.80 * t
    if shift:
        r, g, b = r * (1 - 0.28 * shift), g * (1 + 0.34 * shift), b * (1 + 0.22 * shift)
    return _hue_rotate(np.stack([r, g, b], axis=-1), hue)


def flash_frames(tl, driver: str = "onset_kick", height: float = 0.35) -> set[int]:
    """Frames whose exposure contains an onset *peak*.

    Thresholding the envelope is not the same test: an onset is a smoothed rise
    tens of milliseconds wide, so at 60 fps it crosses any fixed threshold for
    two or three consecutive frames. Those are the shoulders of one event, and
    flagging them makes a correctly synced render look like it flashes early.
    """
    from scipy.signal import find_peaks

    v = tl.get(driver)
    if v is None:
        return set()
    S = tl.subframes
    # Padded because find_peaks cannot report a maximum at index 0, so an onset
    # on the very first sample would be invisible to it.
    peaks, _ = find_peaks(np.concatenate([[0.0], v, [0.0]]), height=height,
                          distance=max(1, int(0.05 * tl.rate)))
    return {(int(k) - 1) // S for k in peaks}


def _project(pts4: np.ndarray, R: np.ndarray, d_w: float, width: int,
             height: int, cfg: dict, yaw: float = 0.0, pitch: float = 0.0):
    """4D -> 3D by w-perspective -> 2D by an ordinary camera."""
    wc = cfg["wire"]
    p4 = pts4 @ R.T
    # d_w must clear this object's actual w extent. The tesseract's is not 1:
    # its vertices are at (+-1,+-1,+-1,+-1), so after a 4D rotation |w| reaches
    # 2. Clamping against a nominal unit radius let d_w - w go negative, which
    # flips the projection and sends vertices to coordinates too large for the
    # rasteriser - it killed a full-track render at frame 9401.
    d_w = max(float(d_w), float(np.abs(p4[:, 3]).max()) + float(wc["w_clearance"]))
    p3 = rot4.project_4to3(p4, d_w)
    return _camera(p3, width, height, cfg, yaw, pitch)


def _camera(p3: np.ndarray, width: int, height: int, cfg: dict,
            yaw: float = 0.0, pitch: float = 0.0):
    wc = cfg["wire"]
    if yaw or pitch:
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        p3 = p3 @ (rx @ ry).T
    d_z = float(wc["camera_distance"])
    z = np.maximum(p3[:, 2] + d_z, 1e-3)
    s = float(wc["scale"]) * height
    xy = np.stack([p3[:, 0] / z, p3[:, 1] / z], axis=1) * s
    xy[:, 0] += width * 0.5
    xy[:, 1] = height * 0.5 - xy[:, 1]
    # A multi-day render must never die on a rasteriser argument.
    xy = np.nan_to_num(xy, nan=-1e5, posinf=1e5, neginf=-1e5)
    lim = 8 * max(width, height)
    return np.clip(xy, -lim, lim), z


def _draw_edges(img, xy, z, edges, colours, cfg, width_scale=1.0, zref=None):
    """Draw edges as chains of tapered, sub-pixel quads.

    A quad per sub-segment rather than cv2.line because line thickness is an
    integer: an edge receding from 5 px to 2 px would step visibly instead of
    tapering, and at 60 fps that stepping crawls.
    """
    import cv2

    wc = cfg["wire"]
    segs = int(wc["gradient_segments"])
    w_near, w_far = float(wc["line_width_near"]), float(wc["line_width_far"])
    fade = float(wc["depth_fade"])
    zref = z.max() if zref is None else zref

    def halfwidth(zz):
        t = np.clip((zz / max(zref, 1e-6) - 0.55) / 0.9, 0.0, 1.0)
        return 0.5 * (w_near + (w_far - w_near) * t) * width_scale

    def dim(zz):
        t = np.clip((zz / max(zref, 1e-6) - 0.5) / 1.0, 0.0, 1.0)
        return float(np.clip(1.0 - fade * t, 0.08, 1.0))

    # Painter's order: far edges first, so near ones lay over them.
    order = np.argsort([-(z[a] + z[b]) for a, b in edges])
    for e in order:
        a, b = edges[e]
        pa, pb = xy[a], xy[b]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        ca, cb = colours[a], colours[b]
        ha, hb = halfwidth(z[a]), halfwidth(z[b])
        da, db = dim(z[a]), dim(z[b])
        for s in range(segs):
            t0, t1 = s / segs, (s + 1) / segs
            q0, q1 = pa + (pb - pa) * t0, pa + (pb - pa) * t1
            d = q1 - q0
            L = float(np.hypot(*d))
            if L < 1e-6:
                continue
            nx, ny = -d[1] / L, d[0] / L
            r0 = ha + (hb - ha) * t0
            r1 = ha + (hb - ha) * t1
            quad = np.array([
                [q0[0] + nx * r0, q0[1] + ny * r0],
                [q1[0] + nx * r1, q1[1] + ny * r1],
                [q1[0] - nx * r1, q1[1] - ny * r1],
                [q0[0] - nx * r0, q0[1] - ny * r0],
            ]) * _SH
            tm = 0.5 * (t0 + t1)
            col = (ca + (cb - ca) * tm) * (da + (db - da) * tm)
            cv2.fillConvexPoly(img, np.round(quad).astype(np.int32),
                               tuple(float(v) for v in col),
                               lineType=cv2.LINE_AA, shift=_SHIFT)


def render(n: int, rot, tl, cfg: dict, width: int, height: int,
           flash: bool | set[int] = False) -> np.ndarray:
    """Render output frame `n`. A pure function of the frame index."""
    import cv2

    wc = cfg["wire"]
    S_all = tl.subframes
    n_sub = int(wc["subframes"])
    # Frame n covers [n/fps, (n+1)/fps); subframe s of S sits at
    # t_n + (s+0.5)/(S*fps). Pick evenly from inside that exposure.
    if n_sub >= S_all:
        picks = list(range(S_all))
    else:
        picks = [int((i + 0.5) * S_all / n_sub) for i in range(n_sub)]

    acc = np.zeros((height, width, 3), dtype=np.float32)
    buf = np.empty_like(acc)
    bright = float(wc["core_brightness"])
    ctrl = wc["control"]
    flare_w = np.asarray(wc["flare_weights"], dtype=np.float64)   # xw, yw, zw
    drive_gain = float(cfg["mapping"]["drive_gain"])

    for s in picks:
        k = min(n * S_all + s, rot.angles.shape[0] - 1)
        buf[:] = 0.0

        # Discrete change at structural boundaries: the palette shifts and the
        # camera repositions, so the render has sections rather than three
        # unbroken minutes of the same shot. Bounded oscillation, not an
        # accumulating step - accumulating carried the camera right round.
        seg = int(rot.segment_of[min(k, len(rot.segment_of) - 1)])
        yaw = float(wc["yaw_per_segment"]) * np.sin(seg * 1.7)
        pitch = float(wc["pitch_per_segment"]) * np.sin(seg * 2.3 + 1.0)
        hue = (seg * float(wc["hue_per_segment"])) % 1.0

        # Glow and vertex size follow the oscillator displacement, which is the
        # same damped state that drives rotation - so a kick makes the frame
        # flare and ring out. Rotation *rate* alone is a weak read: the eye
        # integrates speed, so an object that merely speeds up on the beat
        # looks smooth rather than struck.
        # Weighted toward the kick's own oscillator rather than the average of
        # all three. Averaging is what made this read as unreactive: with three
        # planes struck at different instants the mean barely moves - measured
        # 0.47..0.54 across half a second - so nothing visibly pulsed. The kick
        # plane alone has 3.2x the beat-to-beat depth.
        dsp_k = np.abs(rot.disp[min(k, len(rot.disp) - 1)]) / max(drive_gain, 1e-9)
        exc = float(np.dot(flare_w, dsp_k))
        flare = 1.0 + float(wc["glow_gain"]) * exc

        R = rot4.from_angles(rot.angles[k])
        xy, z = _project(VERTS, R, float(rot.d_w[k]), width, height, cfg,
                         yaw, pitch)
        iso = 1.0 if bool(rot.iso_mask[min(k, len(rot.iso_mask) - 1)]) else 0.0
        cols = _ramp(W_TAG, 0.7 * iso, hue) * bright * flare

        _draw_edges(buf, xy, z, EDGES, cols, cfg)

        vr = float(wc["vertex_radius"]) * (1.0 + float(wc["vertex_gain"]) * exc)
        zref = z.max()
        for i in range(len(VERTS)):
            if not np.isfinite(xy[i]).all():
                continue
            r = vr * float(np.clip(1.25 - 0.75 * z[i] / max(zref, 1e-6), 0.35, 1.0))
            cv2.circle(buf, (int(round(xy[i, 0] * _SH)), int(round(xy[i, 1] * _SH))),
                       max(1, int(round(r * _SH))),
                       tuple(float(v) for v in cols[i] * 1.35), -1,
                       lineType=cv2.LINE_AA, shift=_SHIFT)

        # The 3D control object: a plain cube turning only in xy. It gives the
        # eye a baseline for what ordinary rotation looks like, so the
        # tesseract's behaviour reads as contrastive rather than absolute.
        # Placed in camera space so it keeps its corner and its size.
        if ctrl["show"]:
            a = float(rot.angles[k][0])
            ca, sa = np.cos(a), np.sin(a)
            rot_xy = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            cp = (_C_VERTS @ rot_xy.T) * float(ctrl["scale"])
            cp[:, 0] += float(ctrl["x"])
            cp[:, 1] += float(ctrl["y"])
            cxy, cz = _camera(cp, width, height, cfg, yaw, pitch)
            grey = np.tile(np.array([0.40, 0.43, 0.50]) * bright * 0.5, (8, 1))
            _draw_edges(buf, cxy, cz, _C_EDGES, grey, cfg,
                        width_scale=0.55, zref=cz.max())

        acc += buf

    acc /= float(len(picks))

    # A thin bar showing the current slice depth against the object's w extent.
    # Small and low contrast: a readout, not a graphic.
    if wc.get("w_readout", False):
        k0 = min(n * S_all, len(rot.w_slice) - 1)
        frac = float(np.clip(0.5 + 0.5 * float(rot.w_slice[k0]) / 1.25, 0.0, 1.0))
        m, bw = height // 26, height // 3
        bh = max(height // 220, 2)
        x0, y0 = width - m - bw, height - m - bh
        al = float(wc.get("w_readout_alpha", 0.5))
        acc[y0:y0 + bh, x0:x0 + bw] += np.float32(0.10 * al)
        kx = x0 + int(frac * bw)
        acc[y0 - 2:y0 + bh + 2, max(x0, kx - 1):min(x0 + bw, kx + 2)] += np.float32(0.9 * al)

    # Sync probe: white on the frame whose exposure window contains a kick
    # onset peak. That window is exactly what frame n represents, so an
    # off-by-one anywhere upstream shows up here.
    if flash and (flash is True or n in flash):
        acc[:] = 1.0

    return acc
