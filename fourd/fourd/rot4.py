"""4D rotation. No rendering, no audio, no config - just the algebra.

In 4D a rotation happens in a *plane*, not around an axis. There are six:
xy, xz, yz (the ordinary 3D rotations, wearing a costume) and xw, yw, zw
(the ones with no 3D analogue, where the object appears to shrink and inflate,
surfaces pass through each other, and cells turn inside out).

Rotation in plane (a, b) by theta is the identity with four entries replaced:

    M[a][a] =  cos t     M[a][b] = -sin t
    M[b][a] =  sin t     M[b][b] =  cos t
"""
from __future__ import annotations

import numpy as np

# Canonical order. The three w-planes come last so that `angles[3:]` is
# exactly the set the audio drives.
PLANES: tuple[str, ...] = ("xy", "xz", "yz", "xw", "yw", "zw")
PLANE_AXES: dict[str, tuple[int, int]] = {
    "xy": (0, 1), "xz": (0, 2), "yz": (1, 2),
    "xw": (0, 3), "yw": (1, 3), "zw": (2, 3),
}
W_PLANES: tuple[str, ...] = ("xw", "yw", "zw")


def rotation(plane: str, theta: float) -> np.ndarray:
    """4x4 rotation matrix for a single plane."""
    a, b = PLANE_AXES[plane]
    m = np.eye(4, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    m[a, a] = c
    m[a, b] = -s
    m[b, a] = s
    m[b, b] = c
    return m


def from_angles(angles) -> np.ndarray:
    """Compose one matrix from six plane angles, in PLANES order.

    The renderer calls this fresh at every subframe from accumulated *scalar*
    angles, rather than multiplying each frame's matrix onto a running one.
    That is deliberate: a 4-minute render at 60 fps with 16 subframes would
    compose roughly 230,000 matrices, and accumulated drift that is invisible
    in a 30-second demo would visibly deform the object by the end of a track.
    Rebuilding from angles makes the drift structurally impossible rather than
    merely small.
    """
    angles = np.asarray(angles, dtype=np.float64)
    if angles.shape[-1] != 6:
        raise ValueError(f"expected 6 angles, got {angles.shape}")
    m = np.eye(4, dtype=np.float64)
    for name, t in zip(PLANES, angles):
        m = rotation(name, float(t)) @ m
    return m


def compose(*mats: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    for m in mats:
        out = m @ out
    return out


def orthonormalize(m: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix, via polar decomposition (SVD).

    Available for anyone who does accumulate matrices. Unlike Gram-Schmidt,
    this is symmetric in the columns, so it does not privilege the first axis.
    """
    u, _s, vt = np.linalg.svd(np.asarray(m, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:          # reflection: flip the least-significant axis
        u = u.copy()
        u[:, -1] *= -1
        r = u @ vt
    return r


def is_rotation(m: np.ndarray, tol: float = 1e-9) -> bool:
    m = np.asarray(m, dtype=np.float64)
    return (np.allclose(m.T @ m, np.eye(4), atol=tol)
            and abs(np.linalg.det(m) - 1.0) < tol)


def orthogonality_error(m: np.ndarray) -> float:
    m = np.asarray(m, dtype=np.float64)
    return float(np.abs(m.T @ m - np.eye(4)).max())


# --------------------------------------------------------------------------
# isoclinic rotations
# --------------------------------------------------------------------------

def invariant_angles(m: np.ndarray) -> tuple[float, float]:
    """The two rotation angles of a general 4D rotation.

    Every 4D rotation has two invariant planes and turns through some angle in
    each. When those angles are equal in magnitude the rotation is
    *isoclinic*: every point moves through the same angle and the object
    glides along Hopf fibers, which has no 3D counterpart at all.
    """
    ev = np.linalg.eigvals(np.asarray(m, dtype=np.float64))
    ang = np.sort(np.abs(np.angle(ev)))
    # eigenvalues come in conjugate pairs, so angles come in equal pairs
    return float(ang[0]), float(ang[2])


def isoclinic_measure(m: np.ndarray) -> float:
    """0 when perfectly isoclinic, growing as the two angles diverge."""
    t1, t2 = invariant_angles(m)
    denom = max(abs(t1) + abs(t2), 1e-12)
    return float(abs(abs(t1) - abs(t2)) / denom)


# --------------------------------------------------------------------------
# projection
# --------------------------------------------------------------------------

def project_4to3(p4: np.ndarray, d_w: float) -> np.ndarray:
    """4D -> 3D by w-perspective. Structurally the same as 3D perspective.

        scale = d_w / (d_w - w)

    d_w must stay clear of the object's maximum w or the scale blows up.
    """
    p4 = np.asarray(p4, dtype=np.float64)
    w = p4[..., 3]
    scale = d_w / np.maximum(d_w - w, 1e-6)
    return p4[..., :3] * scale[..., None]


def project_3to2(p3: np.ndarray, d_z: float) -> np.ndarray:
    """Ordinary 3D perspective onto the image plane."""
    p3 = np.asarray(p3, dtype=np.float64)
    z = p3[..., 2]
    scale = d_z / np.maximum(d_z - z, 1e-6)
    return p3[..., :2] * scale[..., None]


# --------------------------------------------------------------------------
# the tesseract, for the Phase 3 skeleton and as a legibility anchor
# --------------------------------------------------------------------------

def tesseract() -> tuple[np.ndarray, np.ndarray]:
    """16 vertices at every (+-1, +-1, +-1, +-1); 32 edges joining pairs that
    differ in exactly one coordinate."""
    verts = np.array([[(1 if (i >> k) & 1 else -1) for k in range(4)]
                      for i in range(16)], dtype=np.float64)
    edges = [(i, i ^ (1 << k)) for i in range(16) for k in range(4)
             if i < (i ^ (1 << k))]
    return verts, np.array(edges, dtype=np.int32)
