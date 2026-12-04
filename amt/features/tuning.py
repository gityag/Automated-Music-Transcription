"""Global tuning estimate of a recording, for test-time CQT re-centring."""
from __future__ import annotations

import librosa
import numpy as np


def estimate_tuning_cents(audio: np.ndarray, sr: int, resolution: float = 0.01) -> float:
    """Deviation of the recording's tuning from A440, in cents (positive =
    sharp), from librosa's spectral-peak estimator (`librosa.estimate_tuning`
    on a 12-bin-per-octave scale). The result lies in [-50, +50): a tuning
    further out than half a semitone is indistinguishable from the next key."""
    t = librosa.estimate_tuning(y=np.asarray(audio, dtype=np.float32), sr=sr,
                                resolution=resolution, bins_per_octave=12)
    return float(100.0 * t)
