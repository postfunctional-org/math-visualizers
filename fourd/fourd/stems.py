"""Source separation, cached.

This is the expensive step and the single biggest quality win in the whole
pipeline: it means `xw` is driven by an actually isolated kick rather than a
low-band proxy that a bassline also lights up.

Separation runs once per audio file and is cached as wav, both because it is
slow and because the stems are the thing you want to listen to when a mapping
looks wrong.

demucs emits four stems (drums/bass/other/vocals), but the w-planes need kick
vs snare vs hat separately. Those are carved out of the *isolated drums stem*,
which is a much cleaner signal to band-split than the full mix - nothing else
is competing in those bands once bass, vocals and synths have been removed.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import audio as A
from . import dsp

STEM_NAMES = ("drums", "bass", "other", "vocals")


def separate(wav_path: Path, work: Path, cfg: dict, sr: int) -> dict[str, np.ndarray]:
    """Return {stem_name: (2, n) float32}, separating only if not cached."""
    scfg = cfg["separation"]
    if not scfg.get("enabled", True):
        # Treat the mix as the drums stem. Correct for synthetic test signals,
        # where there is nothing to separate and demucs would scatter a click
        # across stems by guesswork.
        print("  stems: separation disabled, using mix as drums")
        x = A.decode(wav_path, sr=sr)
        z = np.zeros_like(x)
        return {"drums": x, "bass": z, "other": z.copy(), "vocals": z.copy()}

    out_dir = work / "stems"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {n: out_dir / f"{n}.wav" for n in STEM_NAMES}

    if all(p.exists() for p in paths.values()):
        print("  stems: cached")
        return {n: A.decode(p, sr=sr) for n, p in paths.items()}

    import torch
    from demucs.api import Separator

    device = scfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("  stems: CUDA unavailable, falling back to CPU (slower)")
        device = "cpu"

    print(f"  stems: separating with {scfg['model']} on {device} "
          f"(shifts={scfg['shifts']}, overlap={scfg['overlap']}) ...")
    t0 = time.time()
    sep = Separator(model=scfg["model"], device=device,
                    shifts=int(scfg["shifts"]), overlap=float(scfg["overlap"]),
                    progress=True)
    _origin, parts = sep.separate_audio_file(wav_path)

    stems: dict[str, np.ndarray] = {}
    for name, tensor in parts.items():
        arr = tensor.detach().cpu().numpy().astype(np.float32)  # (2, n) @ model sr
        if sep.samplerate != sr:
            n_out = int(round(arr.shape[-1] * sr / sep.samplerate))
            arr = dsp.resample_to(arr, sep.samplerate, sr, n_out)
        stems[name] = arr
        A.write_wav(paths[name], arr, sr)
    print(f"  stems: done in {time.time() - t0:.1f}s -> {out_dir}")

    del sep
    if device == "cuda":
        torch.cuda.empty_cache()
    return {n: stems[n] for n in STEM_NAMES if n in stems}


def split_drums(drums: np.ndarray, sr: int, cfg: dict) -> dict[str, np.ndarray]:
    """Carve kick / snare / hat out of the isolated drums stem.

    Returns mono float32 signals at the input sample rate.
    """
    mono = drums.mean(axis=0) if drums.ndim == 2 else drums
    out = {}
    for name, (lo, hi) in cfg["analysis"]["drum_split"].items():
        out[name] = dsp.bandpass(mono, float(lo), float(hi), sr)
    return out


def separation_quality(stems: dict[str, np.ndarray], mix: np.ndarray) -> dict[str, float]:
    """Cheap sanity metrics, so the fallback to band proxies is a decision
    based on evidence rather than a guess.

    Reports each stem's share of total stem energy, plus how well the stems
    sum back to the mix (a residual well above zero means the model threw
    something away).
    """
    # Report level in dB relative to the mix, not energy share: share is
    # dominated by whichever stem holds the bass and says nothing useful about
    # whether the quiet stems were recovered.
    mix_rms = float(np.sqrt(np.mean(mix.astype(np.float64) ** 2))) or 1e-12
    q = {}
    for name, s in stems.items():
        rms = float(np.sqrt(np.mean(s.astype(np.float64) ** 2)))
        q[f"db_{name}"] = round(20.0 * np.log10(max(rms, 1e-12) / mix_rms), 2)
    n = min([mix.shape[-1]] + [s.shape[-1] for s in stems.values()])
    resid = mix[..., :n].astype(np.float64).copy()
    for s in stems.values():
        resid -= s[..., :n]
    mix_e = float(np.mean(mix[..., :n].astype(np.float64) ** 2)) or 1e-12
    q["residual_db"] = round(10.0 * np.log10(max(np.mean(resid ** 2) / mix_e, 1e-12)), 2)
    return q
