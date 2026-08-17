"""Phase 2 checkpoint: 4D rotation algebra, including drift at 1e5 compositions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fourd import rot4

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))


def main() -> int:
    rng = np.random.default_rng(20260815)

    # -- every rotation matrix is a rotation -----------------------------
    worst_o, worst_d = 0.0, 0.0
    for plane in rot4.PLANES:
        for t in np.linspace(-4 * np.pi, 4 * np.pi, 97):
            m = rot4.rotation(plane, t)
            worst_o = max(worst_o, rot4.orthogonality_error(m))
            worst_d = max(worst_d, abs(np.linalg.det(m) - 1.0))
    check("M^T M = I for all six planes", worst_o < 1e-12, f"max err {worst_o:.2e}")
    check("det(M) = 1 for all six planes", worst_d < 1e-12, f"max err {worst_d:.2e}")

    # -- composition is associative --------------------------------------
    worst = 0.0
    for _ in range(200):
        a, b, c = (rot4.rotation(rot4.PLANES[rng.integers(6)],
                                 rng.uniform(-np.pi, np.pi)) for _ in range(3))
        worst = max(worst, np.abs((a @ b) @ c - a @ (b @ c)).max())
    check("composition is associative", worst < 1e-12, f"max err {worst:.2e}")

    # -- compose then invert returns to identity -------------------------
    worst = 0.0
    for _ in range(200):
        mats = [rot4.rotation(rot4.PLANES[rng.integers(6)],
                              rng.uniform(-np.pi, np.pi)) for _ in range(8)]
        m = rot4.compose(*mats)
        worst = max(worst, np.abs(m @ m.T - np.eye(4)).max())
    check("compose then invert = identity", worst < 1e-12, f"max err {worst:.2e}")

    # -- xy leaves w alone; xw does not ----------------------------------
    pts = rng.normal(size=(500, 4))
    w_before = pts[:, 3].copy()
    xy = pts @ rot4.rotation("xy", 0.7).T
    xw = pts @ rot4.rotation("xw", 0.7).T
    dw_xy = float(np.abs(xy[:, 3] - w_before).max())
    dw_xw = float(np.abs(xw[:, 3] - w_before).mean())
    check("rotation in xy leaves every w unchanged", dw_xy < 1e-14, f"max dw {dw_xy:.2e}")
    check("rotation in xw changes w", dw_xw > 0.1, f"mean |dw| {dw_xw:.3f}")
    # the three 3D planes must all leave w alone
    ok3d = all(float(np.abs((pts @ rot4.rotation(p, 0.9).T)[:, 3] - w_before).max()) < 1e-14
               for p in ("xy", "xz", "yz"))
    check("xy/xz/yz all leave w unchanged", ok3d)
    okw = all(float(np.abs((pts @ rot4.rotation(p, 0.9).T)[:, 3] - w_before).mean()) > 0.1
              for p in rot4.W_PLANES)
    check("xw/yw/zw all change w", okw)

    # -- drift: 1e5 composed random rotations ----------------------------
    # The brief calls for 1e4 and the acceptance test for 1e5; do 1e5.
    n = 100_000
    m = np.eye(4)
    planes = rng.integers(0, 6, size=n)
    angles = rng.uniform(-np.pi, np.pi, size=n)
    for i in range(n):
        m = rot4.rotation(rot4.PLANES[planes[i]], angles[i]) @ m
    err = rot4.orthogonality_error(m)
    check(f"orthogonality holds after {n:,} composed rotations",
          err < 1e-9, f"max |M^T M - I| = {err:.3e}")
    check("det still 1 after drift test", abs(np.linalg.det(m) - 1.0) < 1e-9,
          f"det = {np.linalg.det(m):.15f}")

    # The renderer never accumulates: it rebuilds from scalar angles, so the
    # equivalent test is that rebuilding is exact regardless of angle size.
    big = np.array([1e5, -3e4, 7e4, 2e5, -9e4, 4e4]) + rng.uniform(-1, 1, 6)
    m2 = rot4.from_angles(big)
    check("from_angles exact at huge accumulated angles",
          rot4.orthogonality_error(m2) < 1e-12,
          f"max err {rot4.orthogonality_error(m2):.2e}")

    # -- orthonormalize repairs a damaged matrix -------------------------
    bad = rot4.from_angles(rng.uniform(-3, 3, 6)) + rng.normal(scale=1e-3, size=(4, 4))
    fixed = rot4.orthonormalize(bad)
    check("orthonormalize returns a true rotation", rot4.is_rotation(fixed, 1e-12),
          f"err {rot4.orthogonality_error(fixed):.2e}")

    # -- isoclinic detection ---------------------------------------------
    # Equal angles in two orthogonal planes (xy and zw) is isoclinic.
    iso = rot4.rotation("xy", 0.6) @ rot4.rotation("zw", 0.6)
    non = rot4.rotation("xy", 0.6) @ rot4.rotation("zw", 0.15)
    a1, a2 = rot4.invariant_angles(iso)
    check("isoclinic rotation has equal invariant angles",
          rot4.isoclinic_measure(iso) < 1e-9, f"angles {a1:.4f}, {a2:.4f}")
    check("non-isoclinic rotation does not",
          rot4.isoclinic_measure(non) > 0.1,
          f"measure {rot4.isoclinic_measure(non):.3f}")
    # an isoclinic rotation moves every point through the same angle
    p = rng.normal(size=(400, 4))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    q = p @ iso.T
    cosang = np.clip(np.einsum("ij,ij->i", p, q), -1, 1)
    spread = float(np.ptp(np.arccos(cosang)))
    check("isoclinic moves every point through one angle", spread < 1e-9,
          f"spread {spread:.2e} rad")

    # -- projection -------------------------------------------------------
    p4 = np.array([[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.9], [0.5, 0.0, 0.0, -0.9]])
    pr = rot4.project_4to3(p4, 2.5)
    check("w-perspective: larger w projects larger",
          pr[1, 0] > pr[0, 0] > pr[2, 0],
          f"x -> {pr[2,0]:.4f}, {pr[0,0]:.4f}, {pr[1,0]:.4f}")

    # -- tesseract --------------------------------------------------------
    v, e = rot4.tesseract()
    unit = np.all(np.abs(np.abs(v) - 1) < 1e-15)
    degs = np.bincount(e.ravel(), minlength=16)
    diffs = [int(np.sum(v[a] != v[b])) for a, b in e]
    check("tesseract: 16 vertices at (+-1,+-1,+-1,+-1)", v.shape == (16, 4) and unit)
    check("tesseract: 32 edges", e.shape == (32, 2), f"got {e.shape[0]}")
    check("tesseract: every edge differs in exactly one coordinate",
          all(d == 1 for d in diffs))
    check("tesseract: every vertex has degree 4", bool(np.all(degs == 4)))

    # -- report -----------------------------------------------------------
    width = max(len(n) for n, _, _ in RESULTS)
    for name, ok, detail in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:{width}s}  {detail}")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{n_ok}/{len(RESULTS)} passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
