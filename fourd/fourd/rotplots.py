"""Phase 4 checkpoint plot: the cached rotation timeline against the waveform,
with isoclinic windows and anticipation ramps marked.

The point of looking at this before rendering anything expensive is to confirm
that the object is moving because of the music rather than in spite of it: the
w-plane rates should visibly kick, ring out and settle, the 3D drift should
back off exactly when the w-planes get busy, and the anticipation ramps should
be climbing *before* the boundaries, not after.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rot4 import PLANES, W_PLANES

W_COLORS = {"xw": "#ff5555", "yw": "#ffaa33", "zw": "#66ddff"}
DRIVER_OF = {"xw": "onset_kick", "yw": "onset_snare", "zw": "onset_hat"}


def rotation_plot(tl, rot, src: Path, out: Path,
                  t0: float | None = None, t1: float | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import audio as A

    t0 = 0.0 if t0 is None else t0
    t1 = tl.duration if t1 is None else t1
    t = tl.times
    m = (t >= t0) & (t <= t1)

    rows = 1 + 3 * 2 + 4          # waveform, (driver+rate) x3, drift, dw, wslice, excite
    heights = [2.6] + [0.85, 1.25] * 3 + [1.2, 1.0, 1.0, 1.0]
    fig, axes = plt.subplots(len(heights), 1, figsize=(26, 0.95 * sum(heights)),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    fig.patch.set_facecolor("#0d0d12")

    beats = tl.events.get("beats", np.empty(0))
    bounds = tl.events.get("boundaries", np.empty(0))
    labels = [b.decode() for b in tl.extra.get("segment_labels", [])]

    def decorate(ax, iso=True):
        ax.set_facecolor("#0d0d12")
        for s in ax.spines.values():
            s.set_color("#333344")
        ax.tick_params(colors="#8888aa", labelsize=7)
        for b in bounds[(bounds >= t0) & (bounds <= t1)]:
            ax.axvline(b, color="#ff2266", lw=1.4, alpha=0.8, zorder=6)
        if iso:
            for a, b in rot.iso_windows:
                if b >= t0 and a <= t1:
                    ax.axvspan(a, b, color="#33ffcc", alpha=0.20, lw=0, zorder=0)
        ax.set_xlim(t0, t1)

    # -- waveform ---------------------------------------------------------
    ax = axes[0]
    sr = int(tl.meta["sample_rate"])
    x = A.decode(src, sr=sr, mono=True)
    tw = np.arange(len(x)) / sr
    mw = (tw >= t0) & (tw <= t1)
    xs, ts = x[mw], tw[mw]
    step = max(1, len(xs) // 12000)
    k = (len(xs) // step) * step
    ax.fill_between(ts[:k:step], xs[:k].reshape(-1, step).min(axis=1),
                    xs[:k].reshape(-1, step).max(axis=1), color="#4488ff", lw=0)
    decorate(ax)
    ax.set_ylabel("mix", color="#ccccdd", fontsize=8, rotation=0, ha="right",
                  va="center")
    ax.set_title(
        f"{Path(tl.meta['source']).name}  -  rotation timeline   "
        f"{rot.meta['iso_count']} isoclinic windows "
        f"({rot.meta['iso_total_s']:.2f}s, shaded)   "
        f"anticipation ramps: {rot.meta['anticipation_events']}   [{t0:.0f}-{t1:.0f}s]",
        color="#eeeeff", fontsize=11, loc="left")
    for lab, b in zip(labels, bounds[:-1]):
        if t0 <= b <= t1:
            ax.text(b + 0.2, ax.get_ylim()[1] * 0.7, lab, color="#ff2266", fontsize=7)

    # -- per w-plane: driver on top, resulting rate below ------------------
    i = 1
    for plane in W_PLANES:
        col = W_COLORS[plane]
        drv = tl.get(DRIVER_OF[plane])
        ax = axes[i]
        if drv is not None:
            ax.fill_between(t[m], 0, drv[m], color=col, lw=0, alpha=0.55)
        decorate(ax, iso=False)
        ax.set_yticks([])
        ax.set_ylabel(f"{DRIVER_OF[plane].replace('onset_', '')}\ndriver",
                      color=col, fontsize=7, rotation=0, ha="right", va="center")
        i += 1

        ax = axes[i]
        w = rot.omega[:, PLANES.index(plane)]
        ax.plot(t[m], w[m], color=col, lw=0.7)
        ax.axhline(rot.meta["omega_base"], color="#666677", lw=0.5, ls=":")
        decorate(ax)
        ax.set_ylabel(f"omega {plane}\n(rad/s)", color=col, fontsize=8,
                      rotation=0, ha="right", va="center", family="monospace")
        i += 1

    # -- 3D drift, attenuated by w-excitation ------------------------------
    ax = axes[i]
    for j, p in enumerate(PLANES[:3]):
        ax.plot(t[m], rot.omega[m, j], lw=0.7, label=p)
    decorate(ax)
    ax.legend(loc="upper right", fontsize=6, ncol=3, framealpha=0.2,
              labelcolor="#ccccdd")
    ax.set_ylabel("3D drift\n(suppressed)", color="#ccccdd", fontsize=8,
                  rotation=0, ha="right", va="center")
    i += 1

    ax = axes[i]
    ax.fill_between(t[m], 0, rot.excitation[m], color="#ffffff", lw=0, alpha=0.5)
    ax.plot(t[m], rot.anticipation[m], color="#33ff88", lw=1.1)
    decorate(ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("w-excitation\n+ anticipation", color="#33ff88", fontsize=8,
                  rotation=0, ha="right", va="center")
    i += 1

    ax = axes[i]
    ax.plot(t[m], rot.d_w[m], color="#cc88ff", lw=0.8)
    decorate(ax)
    ax.set_ylabel("d_w\n(centroid)", color="#cc88ff", fontsize=8, rotation=0,
                  ha="right", va="center")
    i += 1

    ax = axes[i]
    ax.plot(t[m], rot.w_slice[m], color="#88ffcc", lw=0.8)
    ax.axhline(0, color="#666677", lw=0.5, ls=":")
    decorate(ax)
    ax.set_ylabel("w_slice", color="#88ffcc", fontsize=8, rotation=0,
                  ha="right", va="center")

    axes[-1].set_xlabel("time (s)", color="#ccccdd", fontsize=9)
    fig.tight_layout(pad=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=105, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
