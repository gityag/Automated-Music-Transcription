"""Tests for reverberant feature copies: scripts/cache_reverb_copies.py and
the sampler's use of them (amt.data.cache)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from amt.data.cache import Piece, SegmentSampler, attach_alt_copies

_spec = importlib.util.spec_from_file_location(
    "cache_reverb_copies", Path(__file__).resolve().parents[1] / "scripts" / "cache_reverb_copies.py")
crc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crc)


def _pieces(n=3, T=400, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append(Piece(stem=f"p{i}", cqt=(rng.normal(size=(88, T)) * 10 - 40).astype(np.float16),
                         frame=(rng.random((88, T)) < 0.05).astype(np.uint8),
                         onset=(rng.random((88, T)) < 0.01).astype(np.uint8)))
    return out


def test_sampler_is_unchanged_when_copies_are_off():
    a, b = _pieces(), _pieces()
    for p in b:
        p.alt_cqt = [p.cqt + np.float16(50)]
    s1 = SegmentSampler(a, 64, 8, seed=5)
    s2 = SegmentSampler(b, 64, 8, seed=5, alt_p=0.0)
    for _ in range(3):
        for t1, t2 in zip(s1.sample(), s2.sample()):
            torch.testing.assert_close(t1, t2)


def test_sampler_draws_copies_with_the_same_labels():
    ps = _pieces()
    for p in ps:
        p.alt_cqt = [p.cqt + np.float16(50)]
    dry = SegmentSampler(_pieces(), 64, 8, seed=5)
    s = SegmentSampler(ps, 64, 8, seed=5, alt_p=1.0)
    x, yf, yo = s.sample()
    assert float(x.mean()) > -40 + 40                       # every window came from a copy
    # labels of the windows match the dry pieces at the same positions
    frames = {p.stem: p.frame for p in ps}
    assert yf.shape == (8, 88, 64) and yo.shape == (8, 88, 64)
    assert any(torch.equal(yf[0], torch.from_numpy(frames[k][:, st:st + 64].astype(np.float32)))
               for k in frames for st in range(0, 400 - 64 + 1))


def test_sampler_mixes_copies_at_the_requested_rate():
    ps = _pieces()
    for p in ps:
        p.alt_cqt = [p.cqt + np.float16(200)]
    s = SegmentSampler(ps, 32, 64, seed=1, alt_p=0.5)
    share = np.mean([(s.sample()[0].mean(dim=(1, 2)) > 60).float().mean().item() for _ in range(20)])
    assert share == pytest.approx(0.5, abs=0.06)


def test_attach_alt_copies_checks_alignment(tmp_path):
    ps = _pieces(2)
    d = tmp_path / "copy0" / "train"
    d.mkdir(parents=True)
    np.savez(d / "p0.npz", cqt=ps[0].cqt + np.float16(1), stem="p0")
    counts = attach_alt_copies(ps, tmp_path)
    assert counts == {1: 1, 0: 1} and ps[0].alt_cqt is not None and ps[1].alt_cqt is None
    np.savez(d / "p1.npz", cqt=ps[1].cqt[:, :-1], stem="p1")
    with pytest.raises(ValueError):
        attach_alt_copies(ps, tmp_path)


def test_reverberate_keeps_length_and_level():
    rng = np.random.default_rng(0)
    y = rng.normal(size=16000).astype(np.float32) * 0.1
    h = np.r_[1.0, np.zeros(99), 0.5 * np.exp(-np.arange(4000) / 800.0) * rng.normal(size=4000)]
    z = crc.reverberate(y, h)
    assert len(z) == len(y)
    assert np.sqrt(np.mean(z ** 2)) == pytest.approx(np.sqrt(np.mean(y ** 2)), rel=1e-4)


def test_simulated_rooms_match_their_targets():
    pytest.importorskip("pyroomacoustics")
    sr = 16000
    rts, drrs = [], []
    for i in range(6):
        h, room = crc.simulate_room(np.random.default_rng([21, 0, i]), sr, (0.3, 1.2), (0.5, 4.0))
        d = crc.describe_rir(h, sr)
        assert 0.3 <= room["rt60_target"] <= 1.2
        rts.append((room["rt60_target"], d["rt60_500"])); drrs.append(d["drr_db"])
    t, m = np.array(rts).T
    assert np.median(np.abs(m - t) / t) < 0.5                  # measured decay follows the target
    assert min(drrs) > -20 and max(drrs) < 25


def test_rooms_are_reproducible():
    pytest.importorskip("pyroomacoustics")
    h1, r1 = crc.simulate_room(np.random.default_rng(crc.job_seed(21, 1, "piece")), 16000)
    h2, r2 = crc.simulate_room(np.random.default_rng(crc.job_seed(21, 1, "piece")), 16000)
    assert r1 == r2 and np.array_equal(h1, h2)


def test_impulse_responses_start_at_the_direct_path():
    pytest.importorskip("pyroomacoustics")
    for i in range(5):
        h, room = crc.simulate_room(np.random.default_rng([3, 0, i]), 16000, dist_range=(3.0, 4.0))
        assert int(np.argmax(np.abs(h))) <= 41                  # at most 2.5 ms before the features would lag


def test_training_runs_with_reverberant_copies(tmp_path):
    from tests.test_model import _synthetic_piece
    from amt.config import Config
    from amt.training.loop import train
    cfg = Config()
    cfg.model.conv_channels = [4, 4]
    cfg.train.batch_size = 4
    cfg.train.segment_frames = 64
    cfg.train.device = "cpu"
    cfg.train.reverb_p = 0.5
    p = _synthetic_piece(seed=1)
    with pytest.raises(ValueError):
        train(cfg, [p], [_synthetic_piece(seed=2)], tmp_path, epochs=1, steps_per_epoch=2, log=lambda *_: None)
    p.alt_cqt = [p.cqt.copy()]
    out = train(cfg, [p], [_synthetic_piece(seed=2)], tmp_path / "ok", epochs=1, steps_per_epoch=2, log=lambda *_: None)
    assert len(out["history"]) == 1
