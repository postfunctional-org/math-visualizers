"""Zero-phase DSP primitives.

Every smoothing operation here is forward-backward filtered, so an envelope
peak sits exactly on the transient that caused it rather than trailing it by
the filter's group delay. Causal smoothing is a realtime compromise and this
renderer is offline, so it pays nothing to inherit it.

Likewise every normalization is global: percentiles are taken over the whole
track, never a rolling window.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def butter_sos(cutoff, sr: float, btype: str, order: int = 4):
    nyq = 0.5 * sr
    if btype in ("bandpass", "bandstop"):
        wn = [min(max(c / nyq, 1e-6), 0.999999) for c in cutoff]
        if wn[0] >= wn[1]:
            raise ValueError(f"bad band {cutoff} for sr={sr}")
    else:
        wn = min(max(float(cutoff) / nyq, 1e-6), 0.999999)
    return signal.butter(order, wn, btype=btype, output="sos")


def zero_phase(x: np.ndarray, sos) -> np.ndarray:
    """Forward-backward filter. Doubles the effective order, zero group delay."""
    pad = min(3 * (sos.shape[0] * 2), max(0, x.shape[-1] - 1))
    return signal.sosfiltfilt(sos, x, padlen=pad).astype(np.float32)


def bandpass(x: np.ndarray, lo: float, hi: float, sr: float, order: int = 4) -> np.ndarray:
    hi = min(hi, 0.98 * 0.5 * sr)
    return zero_phase(x, butter_sos([lo, hi], sr, "bandpass", order))


# A gaussian's -3 dB point: exp(-2 pi^2 f^2 sigma^2) = 1/sqrt(2)  ->  f*sigma = 0.1325
_GAUSS_FC = 0.1325


def smooth(x: np.ndarray, cutoff_hz: float, sr: float, order: int = 4,
           mode: str = "reflect") -> np.ndarray:
    """Zero-phase lowpass via a symmetric gaussian FIR.

    Deliberately *not* a Butterworth filtfilt. A Butterworth overshoots on
    impulsive input, and an envelope follower's input is nothing but impulses:
    with a 4th-order filtfilt this produced ~5 spurious peaks per snare hit,
    which would drive the Phase 4 oscillators five times per hit and turn a
    clean ring-out into a buzz.

    A gaussian kernel is symmetric (exactly zero phase, not merely
    approximately) and monotonic in both domains, so it cannot ring at all.
    The price is a gentle stopband, which is irrelevant here because these
    signals are envelopes, not audio.
    """
    from scipy.ndimage import gaussian_filter1d

    if cutoff_hz >= 0.49 * sr:
        return np.asarray(x, dtype=np.float32)
    sigma = _GAUSS_FC * sr / max(cutoff_hz, 1e-9)
    if sigma < 0.5:
        return np.asarray(x, dtype=np.float32)
    return gaussian_filter1d(np.asarray(x, dtype=np.float64), sigma,
                             axis=-1, mode=mode, cval=0.0).astype(np.float32)


def env_cutoff(base_hz: float, band_lo_hz: float | None) -> float:
    """Envelope bandwidth can't exceed the band's own period.

    Rectifying a band starting at 30 Hz produces ripple from 60 Hz up; a 28 Hz
    smoother leaves ~20% of that through, which reads as extra onsets. Cap the
    cutoff at band_lo/3 so the ripple is always deep in the stopband.
    """
    if band_lo_hz is None or band_lo_hz <= 0:
        return base_hz
    return min(base_hz, band_lo_hz / 3.0)


def envelope(x: np.ndarray, sr: float, cutoff_hz: float = 28.0) -> np.ndarray:
    """Rectify then zero-phase smooth. Amplitude envelope at the input rate."""
    return np.maximum(smooth(np.abs(x), cutoff_hz, sr), 0.0)


def resample_at(x: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray,
                src_rate: float | None = None) -> np.ndarray:
    """Resample a feature series onto an arbitrary target time grid.

    Anti-aliases first when decimating. The anti-alias filter is zero-phase,
    so pulling a 48 kHz envelope down to the 960 Hz timeline does not shift
    transients off the samples that caused them.
    """
    x = np.asarray(x, dtype=np.float64)
    if src_rate is not None and len(t_dst) > 1:
        dst_rate = 1.0 / float(np.median(np.diff(t_dst)))
        if src_rate > dst_rate * 1.01:
            x = smooth(x, 0.45 * dst_rate, src_rate).astype(np.float64)
    if x.ndim == 1:
        return np.interp(t_dst, t_src, x).astype(np.float32)
    return np.stack([np.interp(t_dst, t_src, row) for row in x]).astype(np.float32)


def resample_to(x: np.ndarray, src_rate: float, dst_rate: float, n_out: int) -> np.ndarray:
    """Uniform-grid convenience wrapper around resample_at."""
    t_src = np.arange(np.shape(x)[-1], dtype=np.float64) / src_rate
    t_dst = np.arange(n_out, dtype=np.float64) / dst_rate
    return resample_at(x, t_src, t_dst, src_rate=src_rate)


def half_wave_diff(x: np.ndarray) -> np.ndarray:
    """Half-wave-rectified first difference: the rising edge of an envelope.

    Prepends zero rather than repeating the first sample, so a transient
    sitting on sample 0 registers as a rise out of silence instead of as a
    signal that was always there. Consistent with the zero-padding in
    rms_envelope.
    """
    d = np.diff(x, prepend=np.zeros_like(x[..., :1]))
    return np.maximum(d, 0.0)


def normalize_global(x: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0):
    """Map the [lo_pct, hi_pct] percentiles across the WHOLE track to [0, 1].

    Returns (normalized, (lo, hi)) so the mapping is inspectable and the raw
    scale is recoverable.
    """
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x, dtype=np.float32), (0.0, 1.0)
    lo, hi = np.percentile(finite, [lo_pct, hi_pct])
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    y = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return y.astype(np.float32), (float(lo), float(hi))


def db(x: np.ndarray, floor_db: float = -80.0) -> np.ndarray:
    return np.maximum(20.0 * np.log10(np.maximum(x, 1e-12)), floor_db)


def rms_envelope(x: np.ndarray, sr: float, cutoff_hz: float = 28.0,
                 band_lo_hz: float | None = None) -> np.ndarray:
    """True RMS via zero-phase smoothing of the squared signal.

    Pass band_lo_hz when x has been bandpassed, so the smoother can be widened
    or narrowed to suit the band (see env_cutoff).

    Zero-padded, not reflected: before the file there is silence. Reflecting
    mirrors a transient at t=0 into negative time, so its envelope peaks at
    sample 0 with no rise at all and the onset detector misses it entirely -
    which is exactly what happened to a click placed on the first sample.
    """
    fc = env_cutoff(cutoff_hz, band_lo_hz)
    return np.sqrt(np.maximum(smooth(x * x, fc, sr, mode="constant"), 0.0))
