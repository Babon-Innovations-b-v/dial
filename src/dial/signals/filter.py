"""Butterworth zero-phase low-pass filter that handles NaN gaps.

A single `lowpass(values, fps, cutoff_hz=6.0, order=2)` is the public
surface. NaN frames are linearly interpolated for filtering, then
re-masked in the output. Channels shorter than the filter padding
requirement, fully-NaN channels, or channels with too few finite
samples are returned unfiltered (defensive fallback). The 6 Hz default
matches the biomech-conventional cutoff (Winter 2009 §2.5).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


_MIN_SAMPLES = 27  # filtfilt needs roughly 3·(3·order + 1) padding samples.


def lowpass(values: np.ndarray, fps: float,
            cutoff_hz: float = 6.0, order: int = 2) -> np.ndarray:
    """2nd-order Butterworth zero-phase low-pass on a 1-D channel.

    Linearly interpolates NaN gaps for filtering and re-masks them in
    the output. Returns the input unchanged if filtering can't be
    applied safely (too few samples, cutoff out of range, all-NaN).
    """
    n = len(values)
    if n < _MIN_SAMPLES:
        return values
    nyquist = fps / 2.0
    wn = cutoff_hz / nyquist
    if wn <= 0 or wn >= 1:
        return values
    nan_mask = np.isnan(values)
    if nan_mask.all():
        return values
    if nan_mask.any():
        idx_finite = np.where(~nan_mask)[0]
        if len(idx_finite) < _MIN_SAMPLES:
            return values
        chan = values.copy()
        chan[nan_mask] = np.interp(
            np.where(nan_mask)[0], idx_finite, values[idx_finite]
        )
    else:
        chan = values
    b, a = butter(order, wn, btype="low")
    filtered = filtfilt(b, a, chan)
    if nan_mask.any():
        filtered = filtered.copy()
        filtered[nan_mask] = np.nan
    return filtered
