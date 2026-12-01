"""Tests for the detuning augmentation (amt.data.augment)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from amt.config import Config
from amt.data.augment import fractional_bin_shift, random_detune
from amt.features.cqt import compute_log_cqt


def test_zero_shift_is_identity_and_shapes_are_kept():
    x = (torch.randn(3, 88, 50) * 20 - 40).clamp(min=-100)   # dB, never below the -100 dB floor
    y = fractional_bin_shift(x, torch.zeros(3))
    assert y.shape == x.shape
    torch.testing.assert_close(y, x, atol=1e-3, rtol=0)


def test_full_bin_shift_moves_a_peak_up_or_down_one_bin():
    x = torch.full((2, 88, 4), -100.0)
    x[:, 40] = 0.0
    y = fractional_bin_shift(x, torch.tensor([1.0, -1.0]))
    assert int(y[0, :, 0].argmax()) == 41 and int(y[1, :, 0].argmax()) == 39


def test_half_bin_shift_splits_energy_between_neighbours():
    x = torch.full((1, 88, 1), -100.0)
    x[0, 40] = 0.0
    y = fractional_bin_shift(x, torch.tensor([0.5]))[0, :, 0]
    assert y[40] == pytest.approx(y[41], abs=1e-4) and y[40] == pytest.approx(20 * np.log10(0.5), abs=1e-3)


def test_random_detune_is_reproducible_and_off_at_zero():
    x = torch.randn(4, 88, 8) * 10 - 30
    a = random_detune(x, 50, generator=torch.Generator().manual_seed(1))
    b = random_detune(x, 50, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b)
    assert random_detune(x, 0) is x


def test_shift_approximates_the_cqt_of_detuned_audio():
    sr = 16000
    t = np.arange(sr * 2) / sr

    def cqt(f0):
        y = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6))
        return compute_log_cqt((0.1 * y).astype(np.float32), sr, 21, 88, 12, 256)[:, 20:-20]

    f0 = 440 * 2 ** ((60 - 69) / 12)
    base, real = cqt(f0), cqt(f0 * 2 ** (50 / 1200))
    aug = fractional_bin_shift(torch.from_numpy(base)[None], torch.tensor([0.5]))[0].numpy()
    m = real > real.max() - 60
    assert np.abs(aug - real)[m].mean() < 0.6 * np.abs(base - real)[m].mean()


def test_training_runs_with_detune_augmentation(tmp_path):
    from tests.test_model import _synthetic_piece
    from amt.training.loop import train
    cfg = Config()
    cfg.model.conv_channels = [4, 4]
    cfg.train.batch_size = 4
    cfg.train.segment_frames = 64
    cfg.train.device = "cpu"
    cfg.train.detune_cents = 50.0
    out = train(cfg, [_synthetic_piece(seed=1)], [_synthetic_piece(seed=2)], tmp_path,
                epochs=1, steps_per_epoch=5, log=lambda *_: None)
    assert len(out["history"]) == 1
    ck = torch.load(tmp_path / "best.pt", weights_only=False)
    assert ck["config"]["train"]["detune_cents"] == 50.0
