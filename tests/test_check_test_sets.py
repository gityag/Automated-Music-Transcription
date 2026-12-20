"""Tests for scripts/check_test_sets.py: the model-free audio-MIDI lag estimate."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

SR = 16000
_spec = importlib.util.spec_from_file_location(
    "check_test_sets", Path(__file__).resolve().parents[1] / "scripts" / "check_test_sets.py")
cts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cts)


def _piano_like(notes, duration):
    """Decaying harmonic tones with a 2 ms attack: a timbre unlike pretty_midi's sine synthesis."""
    y = np.zeros(int((duration + 1.5) * SR), dtype=np.float32)
    t = np.arange(int(1.5 * SR)) / SR
    env = np.minimum(t / 0.002, 1.0) * np.exp(-3.0 * t)
    for n in notes:
        f = 440.0 * 2 ** ((n.pitch - 69) / 12)
        tone = sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, 6) if k * f < 7500) * env
        i = int(n.start * SR)
        y[i:i + len(t)] += (tone * n.velocity / 127).astype(np.float32)
    return y


@pytest.mark.parametrize("lag", [0.0, 0.03, -0.04, 0.25])
def test_estimate_lag_recovers_a_known_shift(lag):
    rng = np.random.default_rng(0)
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    t = 0.5
    while t < 40:
        inst.notes.append(pretty_midi.Note(int(rng.integers(40, 110)), int(rng.integers(36, 90)), t, t + 0.4))
        t += float(rng.uniform(0.1, 0.5))
    pm.instruments.append(inst)
    buf = io.BytesIO()
    pm.write(buf)
    y = _piano_like(inst.notes, pm.get_end_time())
    y = np.concatenate([np.zeros(int(lag * SR), np.float32), y]) if lag >= 0 else y[int(-lag * SR):]
    onsets = np.array([n.start for n in inst.notes])
    out = cts.estimate_lag(y, onsets, buf.getvalue())
    assert out["lag_s"] == pytest.approx(lag, abs=0.011)
    assert out["peak_over_runner_up"] > 2
