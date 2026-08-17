"""Diagnostic plots.

The Phase 1 checkpoint is visual: if the kick onsets do not land on the kicks,
nothing downstream can save it, and the only way to know is to look.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import audio as A
from .timeline import Timeline

# Stacked in the order that matters when you are checking sync: the things
# driving the w-planes sit directly under the waveform.
ROWS = [
    ("onset_kick", "kick onset  -> xw", "#ff5555"),
    ("onset_snare", "snare onset -> yw", "#ffaa33"),
    ("onset_hat", "hat onset   -> zw", "#66ddff"),
    ("centroid", "centroid    -> d_w", "#cc88ff"),
    ("rms_drums", "rms drums", "#ff8888"),
    ("rms_bass", "rms bass", "#88ff88"),
    ("rms_other", "rms other", "#8888ff"),
    ("rms_vocals", "rms vocals", "#ffff88"),
    ("onset_drums", "onset drums", "#ff6666"),
    ("flatness", "flatness", "#aaaaaa"),
    ("tempo", "tempo", "#88ffcc"),
    ("rms_mix", "rms mix", "#ffffff"),
]


def diagnostic(tl: Timeline, src: Path, out: Path,
               t0: float | None = None, t1: float | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = 0.0 if t0 is None else t0
    t1 = tl.duration if t1 is None else t1

    rows = [r for r in ROWS if tl.has(r[0])]
    bands = [k for k in sorted(tl.series) if k.startswith("band")]
    chroma = np.stack([tl[f"chroma{i:02d}"] for i in range(12)
                       if tl.has(f"chroma{i:02d}")])

    n_panels = 1 + len(rows) + 2 + (1 if "novelty" in tl.extra else 0)
    heights = [3.2] + [1.0] * len(rows) + [2.2, 2.2]
    if "novelty" in tl.extra:
        heights.append(1.4)

    fig, axes = plt.subplots(
        n_panels, 1, figsize=(26, 1.0 * sum(heights)),
        gridspec_kw={"height_ratios": heights}, sharex=True)
    fig.patch.set_facecolor("#0d0d12")

    t = tl.times
    m = (t >= t0) & (t <= t1)

    beats = tl.events.get("beats", np.empty(0))
    downbeats = tl.events.get("downbeats", np.empty(0))
    bounds = tl.events.get("boundaries", np.empty(0))
    labels = [b.decode() for b in tl.extra.get("segment_labels", [])]

    def decorate(ax, light=False):
        ax.set_facecolor("#0d0d12")
        for s in ax.spines.values():
            s.set_color("#333344")
        ax.tick_params(colors="#8888aa", labelsize=7)
        for b in beats[(beats >= t0) & (beats <= t1)]:
            ax.axvline(b, color="#3a3a55", lw=0.35, zorder=0)
        for b in downbeats[(downbeats >= t0) & (downbeats <= t1)]:
            ax.axvline(b, color="#5a5a88", lw=0.8, zorder=0)
        for b in bounds[(bounds >= t0) & (bounds <= t1)]:
            ax.axvline(b, color="#ff2266", lw=1.6, alpha=0.85, zorder=5)
        ax.set_xlim(t0, t1)

    # -- waveform -------------------------------------------------------
    ax = axes[0]
    x = A.decode(src, sr=int(tl.meta["sample_rate"]), mono=True)
    sr = int(tl.meta["sample_rate"])
    tw = np.arange(len(x)) / sr
    mw = (tw >= t0) & (tw <= t1)
    # Envelope-decimate so a 3-minute waveform is honest at plot resolution.
    xs, ts = x[mw], tw[mw]
    step = max(1, len(xs) // 12000)
    k = (len(xs) // step) * step
    lo = xs[:k].reshape(-1, step).min(axis=1)
    hi = xs[:k].reshape(-1, step).max(axis=1)
    ax.fill_between(ts[:k:step], lo, hi, color="#4488ff", lw=0)
    decorate(ax)
    ax.set_ylabel("mix", color="#ccccdd", fontsize=8, rotation=0,
                  ha="right", va="center")
    ax.set_title(
        f"{Path(tl.meta['source']).name}   "
        f"{tl.duration:.2f}s   {tl.meta['tempo']:.1f} BPM   "
        f"{tl.n_frames} frames @ {tl.fps}fps x{tl.subframes}   "
        f"[{t0:.1f}-{t1:.1f}s]",
        color="#eeeeff", fontsize=11, loc="left")

    for lab, b in zip(labels, bounds[:-1]):
        if t0 <= b <= t1:
            ax.text(b + 0.15, ax.get_ylim()[1] * 0.72, lab, color="#ff2266",
                    fontsize=7, va="top")

    # -- feature rows ---------------------------------------------------
    for ax, (key, label, color) in zip(axes[1:], rows):
        v = tl[key]
        ax.fill_between(t[m], 0, v[m], color=color, lw=0, alpha=0.85)
        decorate(ax)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([])
        ax.set_ylabel(label, color=color, fontsize=8, rotation=0,
                      ha="right", va="center", family="monospace")

    i = 1 + len(rows)

    # -- bands ----------------------------------------------------------
    ax = axes[i]
    if bands:
        img = np.stack([tl[b][m] for b in bands])
        ax.imshow(img, aspect="auto", origin="lower", cmap="magma",
                  extent=[t0, t1, 0, len(bands)], vmin=0, vmax=1,
                  interpolation="nearest")
        edges = tl.meta.get("band_edges", None)
        ax.set_yticks(np.arange(len(bands)) + 0.5)
        ax.set_yticklabels([f"b{j}" for j in range(len(bands))], fontsize=6)
    decorate(ax)
    ax.set_ylabel("bands\n(fallback)", color="#ccccdd", fontsize=8,
                  rotation=0, ha="right", va="center")
    i += 1

    # -- chroma ---------------------------------------------------------
    ax = axes[i]
    ax.imshow(chroma[:, m], aspect="auto", origin="lower", cmap="viridis",
              extent=[t0, t1, 0, 12], vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(np.arange(12) + 0.5)
    ax.set_yticklabels(list("C C# D D# E F F# G G# A A# B".split()), fontsize=6)
    decorate(ax)
    ax.set_ylabel("chroma", color="#ccccdd", fontsize=8, rotation=0,
                  ha="right", va="center")
    i += 1

    # -- novelty --------------------------------------------------------
    if "novelty" in tl.extra:
        ax = axes[i]
        nt = tl.extra["novelty_times"]
        nm = (nt >= t0) & (nt <= t1)
        ax.fill_between(nt[nm], 0, tl.extra["novelty"][nm],
                        color="#ff2266", lw=0, alpha=0.7)
        decorate(ax)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([])
        ax.set_ylabel("novelty", color="#ff2266", fontsize=8, rotation=0,
                      ha="right", va="center")

    axes[-1].set_xlabel("time (s)", color="#ccccdd", fontsize=9)
    fig.tight_layout(pad=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def ssm_plot(tl: Timeline, out: Path) -> Path:
    """Self-similarity matrix with boundaries drawn on, for checking that the
    segmentation is following real structure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ssm = tl.extra["ssm"]
    d = tl.duration
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor("#0d0d12")
    ax.imshow(ssm, origin="lower", cmap="magma", extent=[0, d, 0, d],
              vmin=np.percentile(ssm, 5), vmax=np.percentile(ssm, 99))
    for b in tl.events.get("boundaries", []):
        ax.axvline(b, color="#33ffcc", lw=0.8, alpha=0.8)
        ax.axhline(b, color="#33ffcc", lw=0.8, alpha=0.8)
    ax.set_title("self-similarity (MFCC + chroma) with segment boundaries",
                 color="#eeeeff", fontsize=11)
    ax.tick_params(colors="#8888aa", labelsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
