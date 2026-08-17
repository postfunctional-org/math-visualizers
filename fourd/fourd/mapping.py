"""Phase 4: audio features -> rotation state, in one pass before any frame.

Two rules shape everything here.

**No feature is mapped onto an angle.** Direct mapping is what makes a
visualizer feel cheap: the object jitters in lockstep with the waveform
instead of moving like a struck physical thing. Each w-plane instead carries a
damped harmonic oscillator that the audio *hits*; the oscillator's
displacement modulates the plane's angular velocity, so a kick produces an
acceleration with a visible ring-out rather than an instantaneous jump.

**The pass is complete before frame zero renders.** The result is an array of
rotation state per subframe, cached next to the features. Frame rendering then
becomes a pure function of frame index, which is what makes resume and
frame-parallelism trivial rather than delicate.

Being offline also allows anticipation. A realtime visualizer can only react;
this one knows a drop arrives at 1:47 and starts building at 1:39.
"""
from __future__ import annotations

import numpy as np

from . import dsp
from .rot4 import PLANES, W_PLANES
from .timeline import Timeline

W_INDEX = {name: PLANES.index(name) for name in W_PLANES}


class RotationTimeline:
    """Per-subframe rotation state. Everything the renderer needs about motion."""

    def __init__(self, angles: np.ndarray, omega: np.ndarray, disp: np.ndarray,
                 d_w: np.ndarray, w_slice: np.ndarray, excitation: np.ndarray,
                 anticipation: np.ndarray, iso_windows: np.ndarray,
                 iso_mask: np.ndarray, segment_of: np.ndarray, meta: dict):
        self.angles = angles              # (N, 6) accumulated plane angles
        self.omega = omega                # (N, 6) instantaneous plane rates
        self.disp = disp                  # (N, 3) oscillator displacement xw/yw/zw
        self.d_w = d_w                    # (N,)   projection distance
        self.w_slice = w_slice            # (N,)   which 3D slice is rendered
        self.excitation = excitation      # (N,)   total w-plane excitation 0..1
        self.anticipation = anticipation  # (N,)   look-ahead ramp 0..1
        self.iso_windows = iso_windows    # (M, 2) start/end times, seconds
        self.iso_mask = iso_mask          # (N,)   bool, inside an isoclinic window
        self.segment_of = segment_of      # (N,)   segment index per subframe
        self.meta = meta

    def save(self, path) -> None:
        import json
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh, angles=self.angles, omega=self.omega, disp=self.disp,
                d_w=self.d_w, w_slice=self.w_slice, excitation=self.excitation,
                anticipation=self.anticipation, iso_windows=self.iso_windows,
                iso_mask=self.iso_mask, segment_of=self.segment_of,
                meta=np.frombuffer(json.dumps(self.meta).encode(), dtype=np.uint8))
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> "RotationTimeline":
        import json

        with np.load(path, allow_pickle=False) as z:
            return cls(z["angles"], z["omega"], z["disp"], z["d_w"], z["w_slice"],
                       z["excitation"], z["anticipation"], z["iso_windows"],
                       z["iso_mask"], z["segment_of"],
                       json.loads(bytes(z["meta"]).decode()))


def _use_fallback(tl: Timeline) -> bool:
    """Whether to abandon the separated drivers for raw frequency bands.

    The trigger is a *global* failure - separation or classification found no
    drum events at all - not an individual driver being empty.

    Falling back per-plane on emptiness is wrong and was actively harmful: on
    an isolated kick loop the snare and hat drivers are empty because there is
    no snare and no hi-hat, which is correct, and substituting a mid-band and
    a high-band proxy handed the kick's own broadband click straight back to
    yw and zw. All three planes then moved as one, undoing the entire point of
    the classification. An instrument that is not playing should leave its
    plane drifting.
    """
    if int(tl.meta.get("drum_events", -1)) == 0:
        return True
    return not any(tl.has(f"onset_{n}") and float(np.max(tl[f"onset_{n}"])) > 1e-6
                   for n in ("kick", "snare", "hat"))


def _driver(tl: Timeline, cfg: dict, plane: str, fallback: bool) -> np.ndarray:
    """The feature that excites one w-plane."""
    mcfg = cfg["mapping"]["drivers"]
    name = mcfg[plane]
    if not fallback:
        if tl.has(name):
            return tl[name].astype(np.float64)
        print(f"    {plane}: '{name}' missing, plane will only drift")
        return np.zeros(tl.n, dtype=np.float64)
    alt = mcfg.get(f"fallback_{plane}")
    if alt and tl.has(alt):
        print(f"    {plane}: no drum onsets in the track, using band '{alt}'")
        return tl[alt].astype(np.float64)
    return np.zeros(tl.n, dtype=np.float64)


def anticipation_ramp(tl: Timeline, cfg: dict) -> np.ndarray:
    """Ramp up over the bars preceding a high-energy boundary, release after.

    This is the look-ahead the brief asks for, and it is the one thing a
    realtime visualizer structurally cannot do. Routed to omega_base on the
    w-planes so the object is already accelerating into the drop.
    """
    acfg = cfg["mapping"]["anticipation"]
    rate = tl.rate
    out = np.zeros(tl.n, dtype=np.float64)

    bounds = tl.events.get("boundaries", np.empty(0))
    labels = [b.decode() for b in tl.extra.get("segment_labels", [])]
    if len(bounds) < 2 or not labels:
        return out

    beats_per_bar = float(cfg["analysis"]["beats"]["beats_per_bar"])
    bar_s = (60.0 / max(float(tl.meta.get("tempo", 120.0)), 1e-6)) * beats_per_bar
    ramp_s = float(acfg["bars"]) * bar_s
    rel_s = float(acfg["release_bars"]) * bar_s
    shape = float(acfg["shape"])

    for i, t_b in enumerate(bounds[1:-1], start=1):
        # only anticipate arrivals into a high-energy segment
        if i >= len(labels) or labels[i] != "high":
            continue
        a = max(0.0, t_b - ramp_s)
        i0, i1 = int(a * rate), int(t_b * rate)
        if i1 > i0:
            r = np.linspace(0.0, 1.0, i1 - i0) ** shape
            out[i0:i1] = np.maximum(out[i0:i1], r)
        j1 = min(tl.n, int((t_b + rel_s) * rate))
        if j1 > i1:
            out[i1:j1] = np.maximum(out[i1:j1],
                                    np.linspace(1.0, 0.0, j1 - i1) ** 1.5)
    return out


def build(tl: Timeline, cfg: dict, verbose: bool = True) -> RotationTimeline:
    mcfg = cfg["mapping"]
    rate = tl.rate
    dt = 1.0 / rate
    n = tl.n

    k = float(mcfg["k"])
    c = float(mcfg["c"])
    drive_gain = float(mcfg["drive_gain"])
    omega_gain = float(mcfg["omega_gain"])
    omega_base = float(mcfg["omega_base"])

    fallback = _use_fallback(tl)
    drivers = np.stack([_driver(tl, cfg, p, fallback) for p in W_PLANES])  # (3, N)

    # Calibrate the drive so that `drive_gain` means something physical:
    # peak oscillator displacement per unit onset.
    #
    # Left uncalibrated it is a bare number with no scale, and the first
    # plausible-looking value was far too small - a unit onset moved the
    # oscillator by 0.07, so omega_gain*x contributed 0.13 rad/s against an
    # anticipation term of 0.85, and all three w-planes ended up tracking the
    # anticipation ramp in unison instead of their own drums.
    #
    # An impulse of area A applied to x'' = -k x - c x' gives dv = g*A and a
    # peak displacement of about dv/sqrt(k), so g = drive_gain*sqrt(k)/A. The
    # area is measured from the actual driver rather than assumed, so changing
    # the spike width in Phase 1 cannot silently rescale the motion here.
    gains = np.zeros(3)
    for j in range(3):
        d = drivers[j]
        n_ev = max(1, int(np.sum(np.diff((d > 0.25).astype(np.int8)) > 0)))
        area = float(d.sum()) * dt / n_ev
        gains[j] = drive_gain * np.sqrt(k) / max(area, 1e-9)
    if verbose:
        for j, p in enumerate(W_PLANES):
            print(f"    {p}: drive calibrated to {gains[j]:.1f} "
                  f"(target peak displacement {drive_gain})")
    antic = anticipation_ramp(tl, cfg)
    antic_gain = float(mcfg["anticipation"]["gain"])

    icfg = mcfg["isoclinic"]
    iso_tol = float(icfg["tolerance"])
    iso_capture = float(icfg["capture"])
    iso_coupling = float(icfg["coupling"])

    dcfg = mcfg["drift"]
    drift_rates = np.array([float(dcfg["rate_xy"]), float(dcfg["rate_xz"]),
                            float(dcfg["rate_yz"])])
    atten = float(dcfg["attenuation"])

    angles = np.zeros((n, 6))
    omega = np.zeros((n, 6))
    disp = np.zeros((n, 3))
    excite = np.zeros(n)

    x = np.zeros(3)      # oscillator displacement per w-plane
    v = np.zeros(3)      # and velocity
    th = np.zeros(6)     # accumulated angles

    # With the drive calibrated above, a unit onset produces a peak
    # displacement of drive_gain, so that is the natural scale for excitation.
    x_ref = max(drive_gain, 1e-6)

    for i in range(n):
        f = gains * drivers[:, i]

        # Weak coupling toward an isoclinic state: a spring between the xw and
        # zw oscillators that engages only when their rates are already close,
        # so the state becomes reachable without ever being forced.
        #
        # This has to act on the oscillator *state*. The first version nudged
        # `w_rate`, which is rebuilt from omega_base + gain*x on every subframe,
        # so the nudge was discarded immediately and never fed back - the
        # coupling was a no-op, producing byte-identical output from strength
        # 0.0 to 2.0. Applied as a force on the velocities it accumulates, and
        # because omega = base + gain*x, pulling the displacements together is
        # exactly what pulls the rates together.
        ax, az = omega_gain * x[0], omega_gain * x[2]
        denom = abs(omega_base + ax) + abs(omega_base + az)
        if denom > 1e-9 and abs(ax - az) / denom < iso_capture:
            mid = 0.5 * (x[0] + x[2])
            f = f.copy()
            f[0] += (mid - x[0]) * iso_coupling * k
            f[2] += (mid - x[2]) * iso_coupling * k

        # semi-implicit Euler: stable for this stiffness at dt = 1/960 s
        v += (-k * x - c * v + f) * dt
        x += v * dt

        w_rate = omega_base + antic_gain * antic[i] + omega_gain * x

        e = float(np.mean(np.abs(x))) / x_ref
        e = min(e, 1.0)
        d_rate = drift_rates * (1.0 - atten * e)

        th[0:3] += d_rate * dt
        for j, plane in enumerate(W_PLANES):
            th[W_INDEX[plane]] += w_rate[j] * dt

        angles[i] = th
        omega[i, 0:3] = d_rate
        for j, plane in enumerate(W_PLANES):
            omega[i, W_INDEX[plane]] = w_rate[j]
        disp[i] = x
        excite[i] = e

    # -- d_w from spectral centroid ---------------------------------------
    dw_cfg = mcfg["d_w"]
    cent = tl["centroid"].astype(np.float64) if tl.has("centroid") else np.full(n, 0.5)
    cent = dsp.smooth(cent, float(dw_cfg["smooth_hz"]), rate)
    d_w = float(dw_cfg["far"]) + (float(dw_cfg["near"]) - float(dw_cfg["far"])) * cent
    # Hard clamp: d_w approaching the object's max |w| is a division by zero
    # and a visual explosion, so it can never get within min_clearance of it.
    w_max = 1.0
    d_w = np.maximum(d_w, w_max + float(dw_cfg["min_clearance"]))

    # -- w_slice ----------------------------------------------------------
    wcfg = mcfg["w_slice"]
    t = tl.times
    bass = tl["rms_bass"].astype(np.float64) if tl.has("rms_bass") else np.zeros(n)
    if float(np.max(bass)) <= 1e-9 and tl.has("rms_mix"):
        bass = tl["rms_mix"].astype(np.float64)
    lfo = np.sin(2 * np.pi * float(wcfg["lfo_hz"]) * t)
    w_slice = float(wcfg["depth"]) * lfo + float(wcfg["bass_gain"]) * (bass - 0.5)
    w_slice = dsp.smooth(w_slice, float(wcfg["smooth_hz"]), rate)

    # -- isoclinic windows -------------------------------------------------
    # Gate on the excitation of the two planes actually involved (xw and zw),
    # not the average across all three. Averaging let one strongly driven plane
    # carry a window in which the other was idle - which is not the state being
    # looked for, it is one plane drifting through the other's constant rate.
    per_plane = np.abs(disp) / x_ref
    iso_windows, iso_mask = find_isoclinic(
        omega, rate, iso_tol, float(icfg["min_duration"]),
        np.minimum(per_plane[:, 0], per_plane[:, 2]),
        float(icfg.get("min_excitation", 0.0)))

    # -- segment index per subframe ---------------------------------------
    bounds = tl.events.get("boundaries", np.array([0.0, tl.duration]))
    segment_of = np.clip(np.searchsorted(bounds, t, side="right") - 1,
                         0, max(len(bounds) - 2, 0)).astype(np.int32)

    meta = {
        "k": k, "c": c, "drive_gain": drive_gain, "omega_gain": omega_gain,
        "omega_base": omega_base, "timeline_rate": rate, "n": n,
        "fps": tl.fps, "subframes": tl.subframes, "n_frames": tl.n_frames,
        "duration": tl.duration, "tempo": tl.meta.get("tempo"),
        "iso_count": int(len(iso_windows)),
        "iso_total_s": float(np.sum(iso_windows[:, 1] - iso_windows[:, 0]))
        if len(iso_windows) else 0.0,
        "w_plane_travel_rad": {p: float(abs(angles[-1, W_INDEX[p]]))
                               for p in W_PLANES},
        "drift_travel_rad": {p: float(abs(angles[-1, i]))
                             for i, p in enumerate(PLANES[:3])},
        "mean_excitation": float(excite.mean()),
        "anticipation_events": int(np.sum(np.diff((antic > 0.01).astype(int)) > 0)),
    }

    if verbose:
        print(f"  oscillators: k={k} c={c} zeta={c / (2 * np.sqrt(k)):.3f} "
              f"ring={np.sqrt(k) / (2 * np.pi):.2f} Hz")
        print(f"  w-plane travel (rad): " + " ".join(
            f"{p}={meta['w_plane_travel_rad'][p]:.1f}" for p in W_PLANES))
        print(f"  3D drift travel (rad): " + " ".join(
            f"{p}={meta['drift_travel_rad'][p]:.1f}" for p in PLANES[:3]))
        print(f"  mean w-excitation {excite.mean():.3f}, "
              f"anticipation ramps {meta['anticipation_events']}")
        print(f"  isoclinic windows: {len(iso_windows)} "
              f"({meta['iso_total_s']:.2f}s total)")

    return RotationTimeline(angles, omega, disp, d_w, w_slice, excite, antic,
                            iso_windows, iso_mask, segment_of, meta)


def find_isoclinic(omega: np.ndarray, rate: float, tol: float,
                   min_duration: float, excitation: np.ndarray | None = None,
                   min_excitation: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Windows where |omega_xw| and |omega_zw| agree to within `tol`.

    Scanned from the precomputed timeline rather than waited for: offline, the
    whole rotation history is known, so these can be found, logged and marked
    with a shift in the colour ramp instead of passing unnoticed.
    """
    a = np.abs(omega[:, PLANES.index("xw")])
    b = np.abs(omega[:, PLANES.index("zw")])
    denom = np.maximum(a + b, 1e-12)
    close = (np.abs(a - b) / denom) < tol
    if excitation is not None and min_excitation > 0:
        # Require real motion, not two idle planes that happen to agree.
        close &= excitation >= min_excitation

    windows = []
    i = 0
    n = len(close)
    min_len = int(min_duration * rate)
    while i < n:
        if close[i]:
            j = i
            while j < n and close[j]:
                j += 1
            if j - i >= min_len:
                windows.append((i / rate, j / rate))
            i = j
        else:
            i += 1

    mask = np.zeros(n, dtype=bool)
    for t0, t1 in windows:
        mask[int(t0 * rate):int(t1 * rate)] = True
    return (np.array(windows, dtype=np.float64).reshape(-1, 2), mask)
