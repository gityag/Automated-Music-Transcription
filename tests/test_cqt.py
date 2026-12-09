"""
Tests for amt.features.cqt.

The phase-invariance test directly targets the bug this module fixes:
the legacy pipeline kept only the real part of the complex CQT, which
changes with the phase of the input signal even when the signal's pitch
content is identical.
"""
from __future__ import annotations

import numpy as np

from amt.features.cqt import compute_log_cqt, frame_rate

SR = 16_000
FMIN_MIDI = 21
N_BINS = 88
BINS_PER_OCTAVE = 12
HOP_LENGTH = 256


def _sine(freq_hz: float, duration_s: float, sr: int = SR, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(sr * duration_s)) / sr
    return 0.5 * np.sin(2 * np.pi * freq_hz * t + phase).astype(np.float32)


def _cqt(audio: np.ndarray) -> np.ndarray:
    return compute_log_cqt(audio, SR, FMIN_MIDI, N_BINS, BINS_PER_OCTAVE, HOP_LENGTH)


def test_shape_and_dtype():
    audio = _sine(440.0, duration_s=1.0)
    out = _cqt(audio)
    assert out.dtype == np.float32
    assert out.shape[0] == N_BINS


def test_deterministic():
    audio = _sine(440.0, duration_s=0.5)
    a = _cqt(audio)
    b = _cqt(audio)
    np.testing.assert_array_equal(a, b)


def test_silence_is_not_nan_or_inf():
    audio = np.zeros(SR, dtype=np.float32)
    out = _cqt(audio)
    assert np.all(np.isfinite(out))


def test_phase_invariance():
    # This is the regression test for the real-part-only bug: two
    # sine waves at the same frequency and amplitude, differing only
    # in starting phase, must produce (nearly) the same log-magnitude
    # CQT. The legacy `.real` feature would not pass this.
    a = _cqt(_sine(440.0, duration_s=1.0, phase=0.0))
    b = _cqt(_sine(440.0, duration_s=1.0, phase=np.pi / 2))
    # Restrict the comparison to bins that actually carry the note's
    # energy (near its fundamental, MIDI 69 -> row 48) and to interior
    # frames. Bins far from the fundamental hold only numerical noise
    # floor, which is expected to be phase-sensitive since it isn't
    # signal -- comparing it would make this a noise-floor test, not a
    # phase-invariance test.
    signal_rows = slice(44, 53)
    interior_frames = slice(4, -4)
    np.testing.assert_allclose(
        a[signal_rows, interior_frames], b[signal_rows, interior_frames], atol=2.0
    )


def test_frame_rate_matches_hop_length():
    assert frame_rate(SR, HOP_LENGTH) == SR / HOP_LENGTH


def test_default_floor_is_relative_to_clip_maximum():
    # Documents the legacy behaviour kept for existing checkpoints: adding a
    # loud tone elsewhere in the clip raises the floor of a quiet passage.
    quiet = 1e-3 * np.random.default_rng(0).normal(size=SR).astype(np.float32)
    loud = _sine(440.0, 1.0)
    alone = _cqt(quiet)
    with_loud = _cqt(np.concatenate([quiet, loud]))
    assert with_loud[:, :40].min() > alone.min() + 20


def test_absolute_floor_does_not_depend_on_rest_of_clip():
    quiet = 1e-3 * np.random.default_rng(0).normal(size=SR).astype(np.float32)
    loud = _sine(440.0, 1.0)
    args = (SR, FMIN_MIDI, N_BINS, BINS_PER_OCTAVE, HOP_LENGTH)
    alone = compute_log_cqt(quiet, *args, top_db=None)
    with_loud = compute_log_cqt(np.concatenate([quiet, loud]), *args, top_db=None)
    # frames well inside the quiet part (away from the CQT's long low-pitch windows)
    np.testing.assert_allclose(alone[60:, 5:40], with_loud[60:, 5:40], atol=0.5)
    assert alone.min() >= -100.0 - 1e-3


def test_tuning_cents_recentres_a_detuned_tone():
    f0 = 440.0
    sharp = _sine(f0 * 2 ** (30 / 1200), 1.0)
    args = (SR, FMIN_MIDI, N_BINS, BINS_PER_OCTAVE, HOP_LENGTH)
    plain = compute_log_cqt(_sine(f0, 1.0), *args)[:, 10:-10].mean(axis=1)
    off = compute_log_cqt(sharp, *args)[:, 10:-10].mean(axis=1)
    fixed = compute_log_cqt(sharp, *args, tuning_cents=30.0)[:, 10:-10].mean(axis=1)
    k = int(plain.argmax())
    assert int(fixed.argmax()) == k
    # re-centring puts the energy back into the note's own bin
    assert abs(fixed[k] - plain[k]) < abs(off[k] - plain[k])


def test_estimate_tuning_cents_finds_a_sharp_tone():
    from amt.features.tuning import estimate_tuning_cents
    t = np.arange(SR * 2) / SR
    y = sum(np.sin(2 * np.pi * 220 * 2 ** (20 / 1200) * h * t) / h for h in range(1, 4)).astype(np.float32)
    assert abs(estimate_tuning_cents(0.1 * y, SR) - 20) < 5


def test_auto_tuning_corrects_only_large_offsets():
    from amt.features.tuning import auto_tuning_cents
    t = np.arange(SR * 2) / SR
    def tone(cents):
        f = 220 * 2 ** (cents / 1200)
        return (0.1 * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 4))).astype(np.float32)
    est, applied = auto_tuning_cents(tone(25), SR)
    assert abs(est - 25) < 5 and applied == est
    est, applied = auto_tuning_cents(tone(5), SR)
    assert abs(est - 5) < 5 and applied == 0.0
