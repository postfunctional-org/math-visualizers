"""Feature extraction onto the subframe timeline.

The timeline is sampled at `fps x subframes`, not at `fps`. Phase 6 renders S
temporal subsamples per output frame for motion blur and needs real feature
values at those in-between instants; interpolating a 60 Hz series up
afterwards is a different and worse thing.

Timeline sample k represents time `(k + 0.5) / (fps * subframes)`, which is
exactly the subframe instant Phase 6 asks for: output frame n, subframe s is
global index k = n*S + s.

Everything here is offline, so:
  - smoothing is zero-phase (peaks sit on their transients),
  - normalization uses global percentiles over the whole track,
  - analysis is free to be non-causal and expensive.
"""
from __future__ import annotations

import numpy as np

from . import dsp

EPS = 1e-12


def timeline_times(n_frames: int, subframes: int, fps: int) -> np.ndarray:
    """Subframe instants. k = n*S + s  ->  t = (k + 0.5) / (fps*S)."""
    rate = fps * subframes
    return (np.arange(n_frames * subframes, dtype=np.float64) + 0.5) / rate


# --------------------------------------------------------------------------
# time-domain envelopes  (full sample rate, then decimated to the timeline)
# --------------------------------------------------------------------------

def env_pair(sig: np.ndarray, sr: int, t_dst: np.ndarray, cfg: dict,
             band_lo: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(rms, onset) for one signal, on the timeline grid, both normalized.

    RMS is a zero-phase-smoothed true RMS. The onset envelope is the
    half-wave-rectified derivative of that envelope - the rising edge - which
    for an already-isolated source is a cleaner and better-localized transient
    detector than spectral flux on a mix.

    band_lo is the low edge of the band `sig` occupies, if it was bandpassed;
    it sets how fast the envelope follower is allowed to be.
    """
    acfg = cfg["analysis"]
    mono = sig.mean(axis=0) if sig.ndim == 2 else sig

    rms_full = dsp.rms_envelope(mono, sr, float(acfg["env_lowpass_hz"]), band_lo)
    t_src = np.arange(rms_full.shape[-1], dtype=np.float64) / sr
    rms = dsp.resample_at(rms_full, t_src, t_dst, src_rate=sr)

    # Differentiate on the timeline grid, where dt is uniform and known.
    rate = 1.0 / float(np.median(np.diff(t_dst)))
    onset = dsp.half_wave_diff(rms.astype(np.float64))
    onset = dsp.smooth(onset, dsp.env_cutoff(float(acfg["onset_lowpass_hz"]), band_lo),
                       rate)
    onset = np.maximum(onset, 0.0)

    lo, hi = acfg["norm_percentiles"]
    rms_n, _ = dsp.normalize_global(rms, lo, hi)
    # Onsets are spiky and mostly zero; a 98th percentile over all samples
    # would sit in the noise floor. Normalize against the loud tail instead.
    onset_n = _normalize_spiky(onset)
    return rms_n, onset_n


def deleak(mag: np.ndarray, names: list[str], max_leak: float = 0.30
           ) -> tuple[np.ndarray, dict]:
    """Remove inter-band bleed from a per-event *absolute* magnitude matrix.

    Two things make this hard, and both were learned the expensive way.

    First, it has to be done in absolute units. Normalizing each band by its
    own 90th percentile first seems natural - it lets a quiet hi-hat compete
    with a loud kick for identity - but it destroys exactly the information
    needed here: a band containing nothing but leakage has its percentile set
    *by* that leakage, so its normalized prominence is 1.0 whether the drum is
    playing or not. Measured that way every leak coefficient came out at 1.0
    and the estimator was blind.

    Second, no temporal statistic can separate leakage from genuine
    co-occurrence. If a hi-hat plays on every kick, least squares happily
    charges the kick for the hat and erases it; if a snare only ever sounds
    over a kick, the same thing happens in reverse. Fitting harder does not
    help, because the two hypotheses predict identical data.

    So the coefficient is *bounded* rather than trusted. These bands are
    separated by more than an octave and filtered at an effective 8th order;
    bleed above roughly -10 dB is not physically bleed, it is music. Estimate
    from a low quantile of the absolute ratio - which is correct whenever the
    source has any events the target sits out - then cap it. On an isolated
    loop the estimate is the true leakage and lands well under the cap, so the
    acceptance test passes; on a track where two drums are inseparable the cap
    binds and the plane keeps most of its drive.

    Subtraction uses the original magnitudes for every pair at once, so the
    result does not depend on which band is processed first.
    """
    n = len(names)
    leaks: dict[str, float] = {}
    subtract = np.zeros_like(mag)
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            src = mag[i]
            ref = np.percentile(src[src > 0], 90.0) if np.any(src > 0) else 0.0
            mask = src > 0.4 * ref
            if ref <= 0 or mask.sum() < 8:
                continue
            ratio = mag[j][mask] / np.maximum(src[mask], 1e-12)
            est = float(np.percentile(ratio, 25.0))
            # Treat the bound as a hypothesis test, not a clamp. If the
            # measured ratio exceeds what bleed can physically be, the leakage
            # model does not apply to this pair at all, and subtracting the
            # capped amount anyway is worse than subtracting nothing: on this
            # track snare->kick measured 0.72 (median 1.24 - the kick is
            # typically *louder* than the snare it was supposedly leaking
            # from), and clamping that to the cap still tore 0.35 of the snare
            # out of the kick on precisely the loudest beats, inverting the
            # kick's dynamics. Above the bound, decline.
            leak = est if est <= max_leak else 0.0
            leaks[f"{names[i]}->{names[j]}"] = round(leak, 4)
            if leak > 0:
                subtract[j] = np.maximum(subtract[j], leak * src)
    return np.maximum(mag - subtract, 0.0), leaks


def classify_drum_onsets(bands: dict[str, np.ndarray], sr: int,
                         t_dst: np.ndarray, cfg: dict
                         ) -> tuple[dict[str, np.ndarray], dict]:
    """Turn the drums stem into three disjoint driver envelopes.

    Band-splitting alone does not give independent drivers. A kick's attack is
    broadband, so it lights up the snare band too; on this track 78% of
    "snare" onsets were really kicks bleeding through, and no amount of
    subtracting a scalar fixes that, because two non-negative impulse trains
    that fire at the same instants stay correlated.

    The mistake is modelling a drum hit as three simultaneous band events. It
    is one event with one identity. So: gather onset candidates from every
    band, merge candidates that fall within one window into a single event,
    and give that event to whichever band is most prominent *relative to its
    own typical level* - otherwise the kick, being loudest in absolute terms,
    would win everything.

    Exclusive assignment is deliberate. A layered kick+snare goes to one plane
    only, which loses a little musical nuance and buys genuinely independent
    xw/yw/zw motion. That trade is the whole point of the mapping.
    """
    from scipy.signal import find_peaks

    rate = 1.0 / float(np.median(np.diff(t_dst)))
    names = list(bands)

    envs, onsets = {}, {}
    for name, sig in bands.items():
        lo = float(cfg["analysis"]["drum_split"][name][0])
        e = dsp.rms_envelope(sig, sr, float(cfg["analysis"]["env_lowpass_hz"]), lo)
        t_src = np.arange(e.shape[-1], dtype=np.float64) / sr
        envs[name] = dsp.resample_at(e, t_src, t_dst, src_rate=sr).astype(np.float64)
        o = dsp.half_wave_diff(envs[name])
        onsets[name] = dsp.smooth(
            o, dsp.env_cutoff(float(cfg["analysis"]["onset_lowpass_hz"]), lo),
            rate).astype(np.float64)

    merge_win = int(round(0.030 * rate))     # events closer than 30 ms are one hit
    cand: list[int] = []
    for name in names:
        v = onsets[name]
        ref = np.percentile(v[v > 0], 97.0) if np.any(v > 0) else 1.0
        # Pad both ends: find_peaks cannot report a maximum at index 0 or n-1
        # because it has no neighbour to compare against, so a transient
        # sitting on the very first sample is invisible to it.
        p, _ = find_peaks(np.concatenate([[0.0], v, [0.0]]),
                          height=max(ref * 0.08, 1e-9),
                          distance=max(1, int(0.045 * rate)))
        cand.extend((p - 1).tolist())
    cand = np.array(sorted(set(cand)), dtype=int)
    if cand.size == 0:
        # Silence, or a track with no detectable transients. Return a complete
        # stats dict rather than a partial one - callers print it.
        return ({n: np.zeros(len(t_dst), np.float32) for n in names},
                {"events": 0, "per_band": {n: 0 for n in names}, "leakage": {}})

    # collapse near-duplicates into one event, keeping the strongest instant
    groups, cur = [], [cand[0]]
    for i in cand[1:]:
        if i - cur[-1] <= merge_win:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    total = np.sum([onsets[n] for n in names], axis=0)
    ev = np.array([g[int(np.argmax(total[g]))] for g in groups], dtype=int)

    # NOTE: `ev` deliberately stays on the derivative's peak here. Snapping it
    # to the summed envelope's peak seemed like the obvious timing fix and was
    # badly wrong: the summed envelope is dominated by whichever band is
    # loudest, so every band's events collapsed onto the kick's peaks, all
    # three magnitudes ended up sampled at the same instant, and per-band
    # identity was destroyed. The timing correction has to be per-band, and is
    # applied at impulse-placement time below.

    # prominence of each band at each event, relative to that band's own scale
    # Absolute magnitude per band per event: short-window RMS after the attack
    # minus short-window RMS just before it, measured on the raw band signals
    # at full sample rate.
    #
    # Two earlier attempts were wrong in instructive ways. The peak of the
    # envelope's *derivative* is not comparable across bands - a sharp
    # broadband click produces a steep slope wherever it lands, which made a
    # kick look like it put 0.78 of itself into the snare band while carrying
    # almost no energy there. Measuring the rise of the smoothed envelopes was
    # not comparable either, because each band's envelope follower runs at a
    # different cutoff (the kick's at 10 Hz, to avoid ripple from its own 30 Hz
    # fundamental): inside a 25 ms window the kick had barely begun to rise
    # while the snare and hat had fully risen, so the kick was systematically
    # under-measured and the capped snare->kick subtraction inverted it.
    #
    # Reading the band signals directly, with one window for every band,
    # removes both asymmetries.
    #
    # Deliberately NOT normalized per band yet - deleak needs absolute scale.
    a0, a1 = 0, int(round(0.030 * sr))          # attack window
    b0, b1 = int(round(0.040 * sr)), int(round(0.010 * sr))   # baseline before
    mag = np.zeros((len(names), len(ev)))
    for j, name in enumerate(names):
        x = bands[name]
        x = x.mean(axis=0) if x.ndim == 2 else x
        for c, i in enumerate(ev):
            s = int(round(t_dst[i] * sr))
            atk = x[max(0, s + a0):s + a1]
            ra = float(np.sqrt(np.mean(atk ** 2))) if atk.size else 0.0
            # Before the start of the file there is silence, so a baseline
            # window that runs off the front is zero - not whatever single
            # sample happens to be clamped into it. Clamping instead put the
            # baseline right on top of a transient sitting near sample 0 and
            # cancelled it out entirely.
            lo_b, hi_b = s - b0, s - b1
            if lo_b < 0 or hi_b <= lo_b:
                rb = 0.0
            else:
                base = x[lo_b:hi_b]
                rb = float(np.sqrt(np.mean(base ** 2))) if base.size else 0.0
            mag[j, c] = max(ra - rb, 0.0)
    # Normalize each band against its own *active* events, not against every
    # event. The event list pools all three drums, so on 16th-note hi-hats the
    # kick fires at well under half of them; a percentile taken over the whole
    # list therefore sits far below the kick's real working level and clipped
    # the loudest quarter of kicks to a flat 1.0, destroying their dynamics.
    scale = np.array([
        np.percentile(m[m > 0.1 * m.max()], 85.0) if m.max() > 0 else 1.0
        for m in mag])

    # Subtract *leakage*, not competing events.
    #
    # Exclusive argmax assignment decorrelates perfectly but lies about the
    # music: this track is four-on-the-floor, and giving every beat to a single
    # winner handed half the kicks to the snare, so xw would stop responding on
    # beats the listener plainly hears a kick on.
    #
    # What actually needs removing is the kick's broadband click bleeding into
    # the higher bands. A real snare on beat 2 stays, a phantom snare on beat 1
    # goes to zero, and a synthetic kick-only loop drives yw/zw to nothing -
    # which is what the acceptance test checks.
    max_leak = float(cfg["analysis"].get("max_leak", 0.30))
    resid, leaks = deleak(mag, names, max_leak)

    # Gate out bands that are not really playing.
    #
    # Each driver is normalized to its own peak below, so that a quiet hi-hat
    # can still drive its plane fully against a loud kick. The cost is that a
    # band holding two negligible leftovers gets amplified to full scale just
    # the same: on a hi-hat-only loop, two stray residual "kicks" became a
    # full-amplitude xw driver, and all three planes moved. Compare each band's
    # total surviving energy against the loudest band's and drop the ones that
    # are not in the running.
    totals = np.array([float(np.sum(np.maximum(resid[j], 0.0)))
                       for j in range(len(names))])
    ref_total = float(totals.max()) if totals.size else 0.0
    silent = totals < 0.03 * ref_total if ref_total > 0 else np.ones(len(names), bool)

    sigma = max(1.0, 0.008 * rate)           # ~8 ms spike, well under one frame
    drivers, counts = {}, {}
    for j, name in enumerate(names):
        if silent[j]:
            drivers[name] = np.zeros(len(t_dst), np.float32)
            counts[name] = 0
            continue
        # Threshold and normalize against the band's own RAW scale, not the
        # residual's. A band that was nothing but leakage has a residual of
        # ~0, and dividing by that residual's own percentile would inflate it
        # straight back to full strength.
        amp = resid[j] / max(scale[j], 1e-12)
        keep = amp > 0.12
        imp = np.zeros(len(t_dst))
        if keep.any():
            # Place each impulse on *this band's own* envelope peak.
            #
            # Zero-phase smoothing puts the envelope peak exactly on the
            # transient - that is the whole reason for filtering forward and
            # backward - but the derivative used to find events peaks about
            # one sigma earlier, because a symmetric smoother spreads energy
            # backwards in time as well as forwards. On the kick band that is
            # 13 ms, a full frame at 60 fps, and the click test caught it:
            # every flash landed exactly one frame early.
            #
            # Searching forward for the local maximum is self-correcting - it
            # needs no knowledge of each band's filter shape or cutoff - and
            # doing it per band keeps events that belong to different drums
            # from being dragged onto each other.
            e = envs[name]
            back = max(1, int(round(0.008 * rate)))
            fwd = max(2, int(round(0.045 * rate)))
            for c, i in zip(np.where(keep)[0], ev[keep]):
                lo, hi = max(0, i - back), min(len(e), i + fwd + 1)
                at = lo + int(np.argmax(e[lo:hi])) if hi > lo else i
                imp[at] = max(imp[at], min(float(amp[c]), 1.0))
        v = dsp.smooth(imp, 0.1325 * rate / sigma, rate).astype(np.float64)
        peak = v.max()
        drivers[name] = (v / peak).astype(np.float32) if peak > 0 else v.astype(np.float32)
        counts[name] = int(keep.sum())

    return drivers, {"events": int(len(ev)), "per_band": counts, "leakage": leaks}


def decorrelate(series: dict[str, np.ndarray], names: list[str]) -> dict[str, float]:
    """Sequential Gram-Schmidt over the drum driver envelopes.

    Band-splitting the drums stem is not enough on its own: a kick's transient
    click is broadband, so it leaks into the snare band and (less so) the hat
    band. On this track 78% of detected "snare" onsets were sitting on top of
    a kick, correlation +0.43. Driving xw from the kick and yw from that snare
    would make the two planes move as one, and the fourth dimension would read
    as a single pulse instead of three independent rotations - which is also
    exactly what the acceptance test for an isolated kick loop checks.

    So project each driver off the ones before it. Order matters: the kick is
    the reference because it is the most spectrally isolated, then snare, then
    hat. Where a snare genuinely coincides with a kick it is much louder than
    the leakage, so it survives subtraction; where it was *only* leakage it
    goes to zero.

    Rectifying after subtraction (an envelope cannot be negative) means the
    result is not exactly orthogonal, so the achieved correlations are
    returned for inspection rather than assumed.
    """
    basis: list[np.ndarray] = []
    for name in names:
        v = series[name].astype(np.float64)
        for b in basis:
            a = float(np.dot(v, b) / (np.dot(b, b) + EPS))
            if a > 0:
                v = v - a * b
        v = np.maximum(v, 0.0)
        series[name] = _normalize_spiky(v)
        basis.append(series[name].astype(np.float64))

    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out[f"corr_{a.split('_')[-1]}_{b.split('_')[-1]}"] = round(
                _corr(series[a], series[b]), 4)
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def _normalize_spiky(x: np.ndarray) -> np.ndarray:
    """Normalize an impulse train against its own peaks, globally.

    Percentiles over every sample are wrong here because an onset envelope is
    ~99% silence: the 98th percentile lands between hits, not on them. Use a
    high percentile of the values that are actually above the noise floor.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.max() <= EPS:
        return np.zeros_like(x, dtype=np.float32)
    floor = np.percentile(x, 60.0)
    active = x[x > max(floor, x.max() * 1e-3)]
    if active.size < 16:
        active = x
    ref = np.percentile(active, 90.0)
    if ref <= EPS:
        ref = x.max()
    return np.clip(x / ref, 0.0, 1.0).astype(np.float32)


def band_energies(mono: np.ndarray, sr: int, t_dst: np.ndarray, cfg: dict
                  ) -> dict[str, np.ndarray]:
    """5 log-spaced bands off the full mix.

    Kept even when separation succeeds: it is the fallback for tracks where
    demucs does poorly, and it is a useful cross-check when a stem-driven
    mapping looks wrong.
    """
    acfg = cfg["analysis"]
    edges = [float(e) for e in acfg["band_edges_hz"]]
    out = {}
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        b = dsp.bandpass(mono, lo, hi, sr)
        e = dsp.rms_envelope(b, sr, float(acfg["env_lowpass_hz"]), lo)
        t_src = np.arange(e.shape[-1], dtype=np.float64) / sr
        v = dsp.resample_at(e, t_src, t_dst, src_rate=sr)
        out[f"band{i}"], _ = dsp.normalize_global(v, *acfg["norm_percentiles"])
    return out


# --------------------------------------------------------------------------
# spectral features  (STFT hop grid, then resampled to the timeline)
# --------------------------------------------------------------------------

def spectral(mono: np.ndarray, sr: int, t_dst: np.ndarray, cfg: dict) -> dict:
    """Centroid (log-frequency), flatness, chroma, MFCC.

    These all have ~43 ms of analysis support, so they are computed on a
    coarse hop and resampled up. That is not the same compromise as
    interpolating an onset envelope: these features genuinely have no
    structure finer than their own analysis window.
    """
    import librosa

    acfg = cfg["analysis"]
    n_fft, hop = int(acfg["n_fft"]), int(acfg["hop"])
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop))
    t_src = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    # Map to log-frequency: pitch-like, and matches how brightness is heard.
    cent_log = np.log2(np.maximum(cent, 20.0) / 20.0)
    flat = librosa.feature.spectral_flatness(S=S)[0]
    flat_log = np.log10(np.maximum(flat, 1e-10))

    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=hop)
    t_chroma = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(S ** 2),
                                n_mfcc=int(acfg["segments"]["mfcc_n"]))

    pct = acfg["norm_percentiles"]
    cent_t = dsp.resample_at(cent_log, t_src, t_dst)
    flat_t = dsp.resample_at(flat_log, t_src, t_dst)
    chroma_t = dsp.resample_at(chroma, t_chroma, t_dst)

    out = {}
    out["centroid"], out["_centroid_range"] = dsp.normalize_global(cent_t, *pct)
    out["flatness"], out["_flatness_range"] = dsp.normalize_global(flat_t, *pct)
    for i in range(12):
        out[f"chroma{i:02d}"] = np.clip(chroma_t[i], 0.0, 1.0).astype(np.float32)
    return out, S, mfcc, t_src


# --------------------------------------------------------------------------
# beats
# --------------------------------------------------------------------------

def beat_grid(mono: np.ndarray, sr: int, kick_onset: np.ndarray,
              t_dst: np.ndarray, cfg: dict) -> dict:
    """Beats, downbeats and a tempo curve, by full-track dynamic programming.

    librosa's beat tracker is global DP over the whole onset envelope, not a
    running estimate - which is the point of doing this offline.

    Downbeats: librosa does not estimate them, so pick the phase (0..B-1) whose
    beats collect the most *kick* energy. On four-to-the-floor material the
    kick is on every beat and this would be uninformative, so the kick onset
    (the transient, not the level) is used and ties are broken toward the
    phase with the strongest single hits.
    """
    import librosa

    bcfg = cfg["analysis"]["beats"]
    hop = int(cfg["analysis"]["hop"])
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)

    tempo, beats = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop, trim=False, units="time",
        start_bpm=float(np.clip(120.0, bcfg["tempo_min"], bcfg["tempo_max"])),
    )
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=np.float64)

    tempo_curve = librosa.feature.tempo(
        onset_envelope=onset_env, sr=sr, hop_length=hop, aggregate=None,
        std_bpm=2.0,
    )
    # Local tempo estimates hop octaves freely - on this material the raw
    # curve sat at 55 BPM, the half-tempo hypothesis. Fold each estimate onto
    # the octave nearest the global DP tempo so the curve reports *deviation*
    # from the established tempo rather than which octave the estimator liked.
    tempo_curve = _fold_octave(np.asarray(tempo_curve, dtype=np.float64), tempo,
                               float(bcfg["tempo_min"]), float(bcfg["tempo_max"]))
    t_tc = librosa.frames_to_time(np.arange(len(tempo_curve)), sr=sr, hop_length=hop)
    tempo_t = dsp.resample_at(tempo_curve, t_tc, t_dst)

    B = int(bcfg["beats_per_bar"])
    downbeats = np.empty(0)
    phase = 0
    if beats.size >= B:
        rate = 1.0 / float(np.median(np.diff(t_dst)))
        idx = np.clip((beats * rate - 0.5).astype(int), 0, len(kick_onset) - 1)
        # Look in a small window around each beat, since beat times are
        # quantized to the STFT hop (~10.7 ms).
        win = max(1, int(round(0.03 * rate)))
        strength = np.array([
            kick_onset[max(0, i - win):i + win + 1].max() for i in idx
        ])
        scores = [strength[p::B].sum() for p in range(B)]
        phase = int(np.argmax(scores))
        downbeats = beats[phase::B]

    return {
        "beat_times": beats,
        "downbeat_times": downbeats,
        "downbeat_phase": phase,
        "tempo": tempo,
        "tempo_curve": tempo_t,
        "onset_env_hop": onset_env,
    }


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------

def segments(mfcc: np.ndarray, chroma_t: np.ndarray, t_stft: np.ndarray,
             rms_t: np.ndarray, t_dst: np.ndarray, duration: float,
             tempo: float, cfg: dict) -> dict:
    """Self-similarity -> checkerboard novelty -> boundaries -> energy labels.

    Returns the novelty curve as well as the boundaries, because a boundary
    list you cannot see the evidence for is not inspectable.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    scfg = cfg["analysis"]["segments"]
    rate = float(scfg["ssm_rate"])
    n = max(8, int(round(duration * rate)))
    t_ssm = (np.arange(n) + 0.5) / rate

    # Timbre (MFCC, dropping the loudness coefficient) + harmony (chroma).
    m = dsp.resample_at(mfcc[1:], t_stft, t_ssm)
    c = dsp.resample_at(chroma_t, t_dst, t_ssm)
    feat = np.vstack([_zscore(m), _zscore(c) * 0.5])
    feat /= (np.linalg.norm(feat, axis=0, keepdims=True) + EPS)

    ssm = feat.T @ feat  # cosine similarity, in [-1, 1]

    bars_s = (60.0 / max(tempo, 1e-6)) * cfg["analysis"]["beats"]["beats_per_bar"]
    L = int(round(float(scfg["kernel_bars"]) * bars_s * rate))
    L = int(np.clip(L, 8, max(8, n // 4)))
    novelty = _checkerboard_novelty(ssm, L)
    novelty = gaussian_filter1d(novelty, sigma=max(1.0, 0.25 * rate))
    if novelty.max() > novelty.min():
        novelty = (novelty - novelty.min()) / (novelty.max() - novelty.min())

    peaks, _ = find_peaks(novelty,
                          prominence=float(scfg["peak_delta"]),
                          distance=max(1, int(float(scfg["min_segment_s"]) * rate)))
    bounds = np.concatenate([[0.0], t_ssm[peaks], [duration]])
    bounds = np.unique(np.round(bounds, 4))
    # find_peaks' distance constraint can't see the forced boundaries at 0 and
    # `duration`, so a peak near either end leaves a sliver. Absorb anything
    # shorter than min_segment_s into its neighbour.
    bounds = _merge_short(bounds, float(scfg["min_segment_s"]))

    # Coarse energy label per segment, so the mapping can tell a verse from a
    # drop without being told.
    rate_tl = 1.0 / float(np.median(np.diff(t_dst)))
    energies = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        i0, i1 = int(a * rate_tl), max(int(a * rate_tl) + 1, int(b * rate_tl))
        energies.append(float(np.mean(rms_t[i0:min(i1, len(rms_t))])))
    energies = np.asarray(energies)
    labels = _label_by_energy(energies)

    return {
        "novelty": novelty.astype(np.float32),
        "novelty_times": t_ssm,
        "boundaries": bounds,
        "segment_energy": energies.astype(np.float32),
        "segment_labels": np.asarray(labels),
        "ssm": ssm.astype(np.float32),
    }


def _merge_short(bounds: np.ndarray, min_len: float) -> np.ndarray:
    """Drop interior boundaries until every segment is at least min_len.

    Always removes the boundary adjacent to the shortest segment, preferring
    the one that leaves the more balanced pair.
    """
    b = list(np.asarray(bounds, dtype=float))
    while len(b) > 2:
        lens = np.diff(b)
        i = int(np.argmin(lens))
        if lens[i] >= min_len:
            break
        # segment i spans b[i]..b[i+1]; remove whichever end is interior
        if i == 0:
            del b[1]
        elif i == len(lens) - 1:
            del b[-2]
        else:
            del b[i + 1 if lens[i + 1] < lens[i - 1] else i]
    return np.asarray(b)


def _fold_octave(bpm: np.ndarray, ref: float, lo: float, hi: float) -> np.ndarray:
    """Move each estimate by factors of 2 onto the octave closest to `ref`."""
    out = np.array(bpm, dtype=np.float64)
    good = out > 1e-6
    ratio = np.where(good, out / max(ref, 1e-6), 1.0)
    shift = np.round(np.log2(np.maximum(ratio, 1e-9)))
    out = np.where(good, out / (2.0 ** shift), ref)
    return np.clip(out, lo, hi)


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + EPS
    return (x - mu) / sd


def _checkerboard_novelty(ssm: np.ndarray, L: int) -> np.ndarray:
    """Foote novelty: correlate a gaussian-tapered checkerboard down the
    diagonal. High where the block structure changes."""
    g = np.arange(-L, L + 1, dtype=np.float64)
    taper = np.exp(-0.5 * (g / (L / 2.0 + EPS)) ** 2)
    sign = np.outer(np.sign(g + 0.5), np.sign(g + 0.5))
    kernel = sign * np.outer(taper, taper)
    kernel /= np.abs(kernel).sum() + EPS

    n = ssm.shape[0]
    pad = np.pad(ssm, L, mode="edge")
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sum(pad[i:i + 2 * L + 1, i:i + 2 * L + 1] * kernel)
    return np.maximum(out, 0.0)


def _label_by_energy(energies: np.ndarray) -> list[str]:
    if energies.size == 0:
        return []
    lo, hi = np.percentile(energies, [33.0, 67.0])
    out = []
    for e in energies:
        out.append("low" if e <= lo else ("high" if e >= hi else "mid"))
    return out
