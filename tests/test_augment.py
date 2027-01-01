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


# --- equalisation, room colouring and noise -------------------------------

from amt.data.augment import _flicker, add_noise, cqt_window_frames, random_eq  # noqa: E402


def test_eq_and_noise_are_off_at_p_zero():
    x = torch.randn(3, 88, 20) * 10 - 40
    assert random_eq(x, p=0) is x
    assert add_noise(x, p=0) is x


def test_eq_with_no_gain_and_no_colour_is_identity():
    x = torch.randn(3, 88, 20) * 10 - 40
    y = random_eq(x, gain_range=(0.0, 0.0), colour_db=0.0, p=1.0, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(y, x)


def test_eq_adds_the_same_gain_to_every_frame_of_a_bin():
    x = torch.randn(2, 88, 30) * 10 - 40
    y = random_eq(x, p=1.0, generator=torch.Generator().manual_seed(3))
    d = y - x
    assert torch.allclose(d, d[:, :, :1].expand_as(d), atol=1e-4)      # a filter does not change over time
    assert d.abs().max() < 10 + 4 * 2.0 * 3                             # bounded by band gains and colouring


def test_eq_matches_the_cqt_of_filtered_audio():
    # a smooth gain applied to audio moves each CQT bin by that gain: EQ is exact in this domain
    sr = 16000
    rng = np.random.default_rng(0)
    y = rng.normal(size=sr * 3).astype(np.float32) * 0.05
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1 / sr)
    g_db = 6.0 * np.exp(-0.5 * ((np.log2(np.maximum(f, 1.0)) - np.log2(500.0)) / 0.5) ** 2)
    yf = np.fft.irfft(Y * 10 ** (g_db / 20), len(y)).astype(np.float32)
    base = compute_log_cqt(y, sr, 21, 88, 12, 256, top_db=None)[:, 20:-20]
    real = compute_log_cqt(yf, sr, 21, 88, 12, 256, top_db=None)[:, 20:-20]
    fk = 27.5 * 2 ** (np.arange(88) / 12)
    pred = base + (6.0 * np.exp(-0.5 * ((np.log2(fk) - np.log2(500.0)) / 0.5) ** 2))[:, None]
    assert np.abs(pred - real).mean() < 0.3 * np.abs(base - real).mean()


def test_flicker_has_unit_mean_and_slower_variation_in_low_bins():
    win = cqt_window_frames()
    z = _flicker(4, 88, 400, win, torch.Generator().manual_seed(1), "cpu")
    torch.testing.assert_close(z.mean(dim=2), torch.ones(4, 88), atol=1e-4, rtol=0)
    lag1 = lambda a: torch.mean((a[..., 1:] - a.mean(-1, keepdim=True)) * (a[..., :-1] - a.mean(-1, keepdim=True))) / a.var()
    assert lag1(z[:, :12]) > 0.8 and lag1(z[:, -12:]) < 0.2            # long windows at the bottom, one frame at the top


def test_noise_level_follows_the_snr():
    x = torch.full((2, 88, 300), -20.0)
    y = add_noise(x, snr_range=(20.0, 20.0), slope_range=(0.0, 0.0), p=1.0, generator=torch.Generator().manual_seed(2))
    added = torch.pow(10.0, y / 10) - torch.pow(10.0, x / 10)
    ratio = added.mean() / torch.pow(10.0, x / 10).mean()
    assert 10 * torch.log10(ratio) == pytest.approx(-20.0, abs=0.5)


def test_noise_slope_gives_three_db_per_octave():
    x = torch.full((1, 88, 2000), -100.0)
    y = add_noise(x, snr_range=(-60.0, -60.0), slope_range=(1.0, 1.0), p=1.0, generator=torch.Generator().manual_seed(4))
    level = 10 * torch.log10(torch.pow(10.0, y[0] / 10).mean(dim=1))
    slope = (level[84] - level[12]) / 6.0                                # 6 octaves apart
    assert slope.item() == pytest.approx(-3.01, abs=0.3)


def test_training_runs_with_eq_and_noise(tmp_path):
    from tests.test_model import _synthetic_piece
    from amt.training.loop import train
    cfg = Config()
    cfg.model.conv_channels = [4, 4]
    cfg.train.batch_size = 4
    cfg.train.segment_frames = 64
    cfg.train.device = "cpu"
    cfg.train.eq_p = 1.0
    cfg.train.noise_p = 1.0
    out = train(cfg, [_synthetic_piece(seed=1)], [_synthetic_piece(seed=2)], tmp_path,
                epochs=1, steps_per_epoch=3, log=lambda *_: None)
    assert len(out["history"]) == 1
    ck = torch.load(tmp_path / "best.pt", weights_only=False)
    assert ck["config"]["train"]["eq_p"] == 1.0 and ck["config"]["train"]["noise_p"] == 1.0
