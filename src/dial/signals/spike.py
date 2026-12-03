"""Frame-level spike rejection on the predicted signal (implementation detail).

Not reported in the paper because on the matched envelope the mask
flags ~0% of frames. Kept in the validation pipeline as a defensive
guard: body-model output occasionally jitters by more than the natural
angular velocity for one or two frames (typically tracking glitches
around occlusions or fast motion). We flag and drop frames whose raw
value deviates from its own 6 Hz low-passed version by more than a
threshold (default 8°), since the reference (marker-based motion
capture) is clean by construction.
"""
from __future__ import annotations

import numpy as np


SPIKE_THRESH_DEG = 8.0


def spike_mask(raw_signal: np.ndarray, smoothed: np.ndarray,
               thresh_deg: float = SPIKE_THRESH_DEG) -> np.ndarray | None:
    """Boolean mask the size of `raw_signal`; True = KEEP.

    Returns `None` if either input is missing.
    """
    if raw_signal is None or smoothed is None:
        return None
    valid = np.isfinite(raw_signal) & np.isfinite(smoothed)
    diff = np.full_like(raw_signal, np.inf)
    diff[valid] = np.abs(raw_signal[valid] - smoothed[valid])
    return (diff <= thresh_deg) & valid
