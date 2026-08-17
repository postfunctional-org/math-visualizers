"""Phase 1 driver: audio in, cached feature timeline out.

No rendering happens here. The deliverable is a timeline file plus a
diagnostic plot you can hold up against a track you know.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import audio as A
from . import config as C
from . import dsp, features, stems
from .timeline import Timeline

# Only these config paths change the analysis result, so only these belong in
# the cache key. Changing the renderer's width must not invalidate stems.
ANALYSIS_KEYS = [
    "audio.sample_rate", "render.fps", "render.subframes",
    "analysis", "separation",
]
# Bump whenever the *meaning* of a feature changes. The cache key covers the
# config, but not the code that reads it, and a stale timeline is invisible.
CODE_VERSION = "p1.19"


def cache_paths(src: Path, cfg: C.Config) -> tuple[Path, Path, str]:
    work = Path("work") / A.file_hash(src)
    key = C.hash_of(C.subset(cfg, ANALYSIS_KEYS), CODE_VERSION)
    return work, work / f"timeline_{key}.npz", key


def analyze(src: Path, cfg: C.Config, force: bool = False) -> Timeline:
    work, tl_path, key = cache_paths(src, cfg)
    if tl_path.exists() and not force:
        print(f"timeline: cached -> {tl_path}")
        return Timeline.load(tl_path)

    sr = int(cfg["audio"]["sample_rate"])
    fps = int(cfg["render"]["fps"])
    S = int(cfg["render"]["subframes"])
    t0 = time.time()

    print(f"analyzing {src}")
    wav_path, x = A.canonical_wav(src, work, sr)
    duration = A.duration_of(x, sr)
    n_frames = A.n_frames(duration, fps)
    t_dst = features.timeline_times(n_frames, S, fps)
    mono = x.mean(axis=0)
    print(f"  decoded {x.shape[-1]} samples @ {sr} Hz -> {duration:.4f} s, "
          f"{n_frames} frames, {len(t_dst)} subframes @ {fps * S} Hz")

    series: dict[str, np.ndarray] = {}
    events: dict[str, np.ndarray] = {}
    extra: dict[str, np.ndarray] = {}

    # -- stems ----------------------------------------------------------
    st = stems.separate(wav_path, work, cfg, sr)
    quality = stems.separation_quality(st, x)
    print("  separation: " + " ".join(f"{k}={v:.3f}" for k, v in quality.items()))

    for name, sig in st.items():
        r, o = features.env_pair(sig, sr, t_dst, cfg)
        series[f"rms_{name}"] = r
        series[f"onset_{name}"] = o

    # -- kick / snare / hat, carved from the isolated drums stem ---------
    drum_parts = stems.split_drums(st["drums"], sr, cfg)
    for name, sig in drum_parts.items():
        band_lo = float(cfg["analysis"]["drum_split"][name][0])
        r, o = features.env_pair(sig, sr, t_dst, cfg, band_lo=band_lo)
        series[f"rms_{name}"] = r
        series[f"onset_{name}"] = o
    # Keep the raw band envelopes; they are what you look at when a classified
    # driver seems to have lost a hit it should have kept.
    pairs = (("kick", "snare"), ("kick", "hat"), ("snare", "hat"))
    for name in drum_parts:
        series[f"onset_{name}_raw"] = series[f"onset_{name}"].copy()
    before = {f"corr_{a}_{b}": round(features._corr(series[f"onset_{a}"],
                                                    series[f"onset_{b}"]), 4)
              for a, b in pairs}

    drivers, dstats = features.classify_drum_onsets(drum_parts, sr, t_dst, cfg)
    for name, v in drivers.items():
        series[f"onset_{name}"] = v
    after = {f"corr_{a}_{b}": round(features._corr(series[f"onset_{a}"],
                                                   series[f"onset_{b}"]), 4)
             for a, b in pairs}
    print(f"  drum split: {', '.join(drum_parts)}")
    print(f"    {dstats['events']} drum onsets -> {dstats['per_band']}")
    print(f"    leakage removed: {dstats['leakage']}")
    print(f"    driver corr before (band-split): {before}")
    print(f"    driver corr after  (classified): {after}")

    # -- mix-level features ---------------------------------------------
    r_mix, o_mix = features.env_pair(mono, sr, t_dst, cfg)
    series["rms_mix"] = r_mix
    series["onset_mix"] = o_mix

    series.update(features.band_energies(mono, sr, t_dst, cfg))
    print("  bands: 5 log-spaced")

    spec, S_mag, mfcc, t_stft = features.spectral(mono, sr, t_dst, cfg)
    ranges = {k: v for k, v in spec.items() if k.startswith("_")}
    series.update({k: v for k, v in spec.items() if not k.startswith("_")})
    print(f"  spectral: centroid {ranges['_centroid_range']}, "
          f"flatness {ranges['_flatness_range']}")

    # -- beats -----------------------------------------------------------
    bg = features.beat_grid(mono, sr, series["onset_kick"], t_dst, cfg)
    events["beats"] = bg["beat_times"]
    events["downbeats"] = bg["downbeat_times"]
    tc, _ = dsp.normalize_global(bg["tempo_curve"], *cfg["analysis"]["norm_percentiles"])
    series["tempo"] = tc
    extra["tempo_curve_bpm"] = bg["tempo_curve"]
    print(f"  beats: {len(bg['beat_times'])} @ {bg['tempo']:.2f} BPM, "
          f"{len(bg['downbeat_times'])} downbeats (phase {bg['downbeat_phase']})")

    # -- structure -------------------------------------------------------
    chroma_t = np.stack([series[f"chroma{i:02d}"] for i in range(12)])
    seg = features.segments(mfcc, chroma_t, t_stft, r_mix, t_dst,
                            duration, bg["tempo"], cfg)
    events["boundaries"] = seg["boundaries"]
    events["segment_energy"] = seg["segment_energy"]
    extra["novelty"] = seg["novelty"]
    extra["novelty_times"] = seg["novelty_times"]
    extra["ssm"] = seg["ssm"]
    extra["segment_labels"] = np.asarray(
        [s.encode() for s in seg["segment_labels"]], dtype="S8")
    print(f"  segments: {len(seg['boundaries']) - 1} "
          f"[{' '.join(seg['segment_labels'])}]")

    meta = {
        "source": str(src),
        "audio_hash": A.file_hash(src),
        "config_key": key,
        "code_version": CODE_VERSION,
        "sample_rate": sr,
        "fps": fps,
        "subframes": S,
        "timeline_rate": fps * S,
        "n_frames": n_frames,
        "n_subframes": len(t_dst),
        "duration": duration,
        "n_samples": int(x.shape[-1]),
        "tempo": bg["tempo"],
        "downbeat_phase": bg["downbeat_phase"],
        "separation_quality": quality,
        "drum_events": int(dstats["events"]),
        "driver_corr_before": before,
        "driver_corr_after": after,
        "feature_ranges": {k.lstrip("_"): v for k, v in ranges.items()},
    }
    tl = Timeline(meta, series, events, extra)
    tl.save(tl_path)
    print(f"  saved {tl_path}  ({time.time() - t0:.1f}s)")
    return tl
