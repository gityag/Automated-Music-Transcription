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


# Below this offset re-centring did not help on any real recording tested and
# cost up to 1.2 points of note+offset F1 on MAPS; on synthetically detuned SMD
# a fixed-reference model starts to lose accuracy at about 17-23 cents from
# A440 (README, "Tuning").
AUTO_TUNING_THRESHOLD_CENTS = 15.0


def auto_tuning_cents(audio: np.ndarray, sr: int,
                      threshold: float = AUTO_TUNING_THRESHOLD_CENTS) -> tuple[float, float]:
    """Estimate the recording's tuning and decide whether to correct it.

    Returns (estimate, applied): `applied` is the estimate when it is at least
    `threshold` cents from A440, else 0.0 (no correction)."""
    est = estimate_tuning_cents(audio, sr)
    return est, (est if abs(est) >= threshold else 0.0)
