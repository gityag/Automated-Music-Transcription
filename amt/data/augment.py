"""
Training-time augmentation on the log-CQT.

Detuning. A piano tuned d cents away from A440 moves every partial by
d/100 of a CQT bin (12 bins per octave). Within +-50 cents the nearest key
does not change, so the labels stay the same; only the spectrum moves by a
fraction of a bin. We emulate that directly on the cached features: in
linear amplitude, each bin takes a (1 - |s|) share of its own energy and an
|s| share of the neighbour the energy comes from, where s = d / 100 is the
shift in bins. One shift per training example (a piano is detuned as a
whole), drawn uniformly from [-max_cents, +max_cents].

This is a first-order approximation of re-computing the CQT of resampled
audio (each CQT bin's response to a partial between two bin centres is
split roughly linearly between them); tests/test_augment.py checks that it
moves the features toward the real detuned CQT.
"""
from __future__ import annotations

import torch

AMIN_DB = -100.0   # librosa.amplitude_to_db floor (amin=1e-5)


def fractional_bin_shift(x_db: torch.Tensor, shift_bins: torch.Tensor) -> torch.Tensor:
    """x_db: (B, n_bins, T) log-magnitude CQT in dB. shift_bins: (B,) in [-1, 1];
    positive = sharper (energy moves to higher bins)."""
    if x_db.dim() != 3 or shift_bins.shape != (x_db.shape[0],):
        raise ValueError("expected x (B, n_bins, T) and shift (B,)")
    amp = torch.pow(10.0, x_db.float() / 20.0)
    below = torch.cat([amp[:, :1], amp[:, :-1]], dim=1)    # bin k-1 (edge replicated)
    above = torch.cat([amp[:, 1:], amp[:, -1:]], dim=1)    # bin k+1
    s = shift_bins.float().view(-1, 1, 1)
    w = s.abs()
    neighbour = torch.where(s >= 0, below, above)
    mixed = (1.0 - w) * amp + w * neighbour
    out = 20.0 * torch.log10(torch.clamp(mixed, min=10 ** (AMIN_DB / 20)))
    return out.to(x_db.dtype)


def random_detune(x_db: torch.Tensor, max_cents: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply one random detune in [-max_cents, +max_cents] per example."""
    if max_cents <= 0:
        return x_db
    u = torch.rand(x_db.shape[0], generator=generator, device="cpu")
    shift = (2 * u - 1) * (max_cents / 100.0)
    return fractional_bin_shift(x_db, shift.to(x_db.device))
