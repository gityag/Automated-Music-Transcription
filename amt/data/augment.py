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


# ---------------------------------------------------------------------------
# Equalisation, room colouring and additive noise (Stage 3).
#
# All three act on the cached log-CQT and were checked against the same
# operation applied to real piano audio (SMD excerpts) before being used;
# see docs/augmentation_validation.md. EQ is close to exact in this domain
# (0.28 dB mean error against 2.33 dB without it), and noise added in the
# power domain matches real added noise to within the difference between
# two real noise draws. Reverberation is NOT done here: a decay-only
# feature-domain model made features less like real reverberant ones than
# no augmentation at all, so it is applied to audio before caching.
# ---------------------------------------------------------------------------

import math

OCTAVE_DB_PER_NOISE_SLOPE = 10.0 * math.log10(2.0)   # 1/f^c noise: -3.01*c dB per octave in this CQT


def cqt_bin_octaves(n_bins: int = 88, bins_per_octave: int = 12) -> torch.Tensor:
    """Each bin's distance above the lowest bin, in octaves."""
    return torch.arange(n_bins, dtype=torch.float32) / bins_per_octave


def cqt_window_frames(sr: int = 16000, hop_length: int = 256, fmin_midi: int = 21,
                      n_bins: int = 88, bins_per_octave: int = 12) -> torch.Tensor:
    """Length of each CQT bin's analysis window, in frames (at least 1):
    Q * sr / f_k / hop with Q = 1 / (2^(1/bins_per_octave) - 1)."""
    q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)
    f = 440.0 * 2.0 ** ((fmin_midi - 69) / 12.0) * 2.0 ** (torch.arange(n_bins, dtype=torch.float32) / bins_per_octave)
    return torch.clamp(q * sr / f / hop_length, min=1.0)


def _uniform(shape, lo: float, hi: float, generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=generator, device="cpu")


def random_eq(x_db: torch.Tensor, gain_range: tuple[float, float] = (-10.0, 5.0), n_bands: int = 7,
              colour_db: float = 2.0, p: float = 0.5, bins_per_octave: int = 12,
              generator: torch.Generator | None = None) -> torch.Tensor:
    """Random equalisation plus per-bin room colouring, applied to a random
    share `p` of the examples.

    Broad EQ: `n_bands` peaking bands one octave apart from 62.5 Hz (centres
    jittered by +-0.3 octave), gains uniform in `gain_range` dB (Edwards et
    al. 2024's range), bandwidths for Q 0.7-2; each band is a Gaussian bump in
    log-frequency. Colouring: an independent N(0, colour_db) dB gain per bin,
    the fine-grained frequency response that early reflections give a room
    (about 2 dB per CQT bin in the simulated rooms of the validation)."""
    if p <= 0:
        return x_db
    B, K = x_db.shape[0], x_db.shape[1]
    oct_k = cqt_bin_octaves(K, bins_per_octave) + math.log2(27.5)          # log2 Hz of each bin (A0 = 27.5 Hz)
    centres = math.log2(62.5) + torch.arange(n_bands, dtype=torch.float32) + _uniform((B, n_bands), -0.3, 0.3, generator)
    gains = _uniform((B, n_bands), gain_range[0], gain_range[1], generator)
    q = _uniform((B, n_bands), 0.7, 2.0, generator)
    bw_oct = 2.0 / math.log(2.0) * torch.asinh(1.0 / (2.0 * q))             # peaking-filter bandwidth in octaves
    sigma = bw_oct / 2.355
    curve = (gains[:, :, None] * torch.exp(-0.5 * ((oct_k[None, None, :] - centres[:, :, None]) / sigma[:, :, None]) ** 2)).sum(1)
    if colour_db > 0:
        curve = curve + colour_db * torch.randn((B, K), generator=generator, device="cpu")
    on = (torch.rand(B, generator=generator, device="cpu") < p).float()[:, None]
    curve = (curve * on).to(x_db.device)
    return torch.clamp(x_db.float() + curve[:, :, None], min=AMIN_DB).to(x_db.dtype)


def _flicker(B: int, K: int, T: int, win_frames: torch.Tensor, generator, device) -> torch.Tensor:
    """Unit-mean random power with the time correlation of each bin's CQT
    window: |complex Gaussian|^2, low-passed along time by a Hann window as
    long as the bin's analysis window."""
    re = torch.randn((B, K, T), generator=generator, device="cpu")
    im = torch.randn((B, K, T), generator=generator, device="cpu")
    L = int(torch.round(win_frames.max()).item()) | 1
    kern = torch.zeros((K, 1, L))
    for k in range(K):
        n = int(torch.round(win_frames[k]).item())
        if n <= 1:
            kern[k, 0, L // 2] = 1.0
        else:
            w = torch.hann_window(n + 2, periodic=False)[1:-1]
            s = L // 2 - n // 2
            kern[k, 0, s:s + n] = w
    z = torch.stack([re, im]).reshape(2 * B, K, T)
    z = torch.nn.functional.conv1d(z, kern, padding=L // 2, groups=K).reshape(2, B, K, T)
    pw = z[0] ** 2 + z[1] ** 2
    return (pw / pw.mean(dim=2, keepdim=True)).to(device)


def add_noise(x_db: torch.Tensor, snr_range: tuple[float, float] = (15.0, 35.0),
              slope_range: tuple[float, float] = (0.0, 2.0), p: float = 0.5,
              win_frames: torch.Tensor | None = None, bins_per_octave: int = 12,
              generator: torch.Generator | None = None) -> torch.Tensor:
    """Add stationary noise in the power domain to a random share `p` of the
    examples. The noise is 1/f^c with c uniform in `slope_range` (0 white,
    1 pink, 2 brown), which in this CQT falls by 3.01*c dB per octave; its
    total power is the example's total CQT power divided by 10^(SNR/10), SNR
    uniform in `snr_range` dB; its level flickers like real noise through each
    bin's analysis window (see `_flicker`)."""
    if p <= 0:
        return x_db
    B, K, T = x_db.shape
    win = cqt_window_frames(n_bins=K, bins_per_octave=bins_per_octave) if win_frames is None else win_frames
    P = torch.pow(10.0, x_db.float() / 10.0)
    c = _uniform((B, 1), slope_range[0], slope_range[1], generator)
    shape_db = -OCTAVE_DB_PER_NOISE_SLOPE * c * cqt_bin_octaves(K, bins_per_octave)[None, :]
    shape = torch.pow(10.0, shape_db / 10.0)
    snr = _uniform((B, 1), snr_range[0], snr_range[1], generator)
    sig = P.mean(dim=(1, 2)).cpu()[:, None]
    level = sig * torch.pow(10.0, -snr / 10.0) * K / shape.sum(dim=1, keepdim=True)
    N = (level * shape).to(x_db.device)[:, :, None] * _flicker(B, K, T, win, generator, x_db.device)
    on = (torch.rand(B, generator=generator, device="cpu") < p).float().to(x_db.device)[:, None, None]
    out = 10.0 * torch.log10(torch.clamp(P + on * N, min=10 ** (AMIN_DB / 10)))
    return out.to(x_db.dtype)
