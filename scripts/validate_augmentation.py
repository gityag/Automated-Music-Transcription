"""
Check each Stage 3 augmentation against the same effect applied to real
piano audio (docs/augmentation_validation.md). Development data only.

For --n excerpts of --seconds from the middle of SMD recordings it compares
the CQT of processed audio with the dry CQT processed in the feature domain:
  eq       seven random peaking filters (Edwards et al. 2024's gain range)
  noise    white / pink noise at 10-30 dB SNR, with a second real noise draw
           as the floor that no noise model can beat cell by cell
  reverb   rooms simulated with pyroomacoustics; parametric, oracle and
           stochastic feature-domain models, cell errors and feature
           statistics (colouring, fall, jitter, active share)

Writes CSV tables to --out-dir. Needs pyroomacoustics.

Usage:
  python scripts/validate_augmentation.py --smd-dir data/smd/wav_22050_mono --out-dir results/augmentation
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amt.features.cqt import compute_log_cqt  # noqa: E402

SR, HOP = 16000, 256
DT = HOP / SR
FK = librosa.midi_to_hz(np.arange(21, 109))
Q = 1.0 / (2 ** (1 / 12) - 1)
WIN = np.clip(Q * SR / FK / HOP, 1, None)


def cqt(y):
    return compute_log_cqt(y.astype(np.float32), SR, 21, 88, 12, HOP, top_db=80.0)


def finish(P):
    d = 10 * np.log10(np.maximum(P, 1e-10))
    return np.maximum(d, d.max() - 80)


def err(a, true):
    m = true > true.max() - 60
    off = np.median((true - a)[m])
    return float(np.mean(np.abs(true - a - off)[m]))


def flicker(T, rng, factor=1.0):
    z = rng.normal(size=(88, T)) + 1j * rng.normal(size=(88, T))
    out = np.empty((88, T))
    for k in range(88):
        L = int(round(WIN[k] * factor))
        if L > 1:
            w = np.hanning(L + 2)[1:-1]
            zz = np.convolve(z[k].real, w, "same") + 1j * np.convolve(z[k].imag, w, "same")
        else:
            zz = z[k]
        p = np.abs(zz) ** 2
        out[k] = p / p.mean()
    return out


# ---- EQ ---------------------------------------------------------------
def peq_chain(rng):
    fcs = 62.5 * 2 ** np.arange(7) * 2 ** rng.uniform(-0.3, 0.3, 7)
    gains, qs = rng.uniform(-10, 5, 7), rng.uniform(0.7, 2.0, 7)
    sos = []
    for f0, g, q in zip(fcs, gains, qs):
        A = 10 ** (g / 40); w0 = 2 * np.pi * f0 / SR; al = np.sin(w0) / (2 * q)
        b = [1 + al * A, -2 * np.cos(w0), 1 - al * A]; a = [1 + al / A, -2 * np.cos(w0), 1 - al / A]
        sos.append(np.r_[np.array(b) / a[0], 1, np.array(a[1:]) / a[0]])
    return np.array(sos)


def eq_feature(x_db, sos):
    g = []
    for f in FK:
        _, hh = ss.sosfreqz(sos, worN=f * 2 ** np.linspace(-1 / 24, 1 / 24, 9), fs=SR)
        g.append(10 * np.log10(np.mean(np.abs(hh) ** 2)))
    return finish(10 ** ((x_db + np.array(g)[:, None]) / 10))


# ---- noise ------------------------------------------------------------
def noise_audio(n, colour, rng):
    W = np.fft.rfft(rng.normal(size=n)); f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    return np.fft.irfft(W / f ** (colour / 2), n)


def noise_feature(x_db, nspec_db, rng):
    return finish(10 ** (x_db / 10) + 10 ** (nspec_db / 10)[:, None] * flicker(x_db.shape[1], rng))


# ---- reverberation ----------------------------------------------------
def make_rir(rt60, dims, dist, rng):
    import pyroomacoustics as pra
    e_abs, max_order = pra.inverse_sabine(rt60, dims)
    room = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e_abs), max_order=min(max_order, 40),
                       use_rand_ism=True, max_rand_disp=0.05)
    src = np.array(dims) * np.array([0.35, 0.4, 0.3]); room.add_source(src)
    d = rng.normal(size=3); d[2] = 0; d = d / np.linalg.norm(d) * dist
    room.add_microphone(np.clip(src + d, 0.3, np.array(dims) - 0.3))
    room.compute_rir()
    h = np.asarray(room.rir[0][0], dtype=np.float64)
    return h / np.max(np.abs(h))


def band_rt60_drr(h):
    pk = int(np.argmax(np.abs(h))); w = int(0.0025 * SR)
    drr = 10 * np.log10(np.sum(h[max(0, pk - w):pk + w] ** 2) / np.sum(h[pk + w:] ** 2))
    rts = {}
    for fc in [125, 250, 500, 1000, 2000, 4000]:
        b, a = ss.butter(3, [fc / np.sqrt(2), min(fc * np.sqrt(2), SR / 2 * 0.95)], btype="band", fs=SR)
        e = ss.lfilter(b, a, h[pk:]) ** 2; sch = np.cumsum(e[::-1])[::-1]
        sdb = 10 * np.log10(sch / sch[0] + 1e-12)
        i5, i25 = np.argmax(sdb < -5), np.argmax(sdb < -25)
        rts[fc] = 3.0 * (i25 - i5) / SR if i25 > i5 else np.nan
    return rts, drr


def tail_kernel(rts, drr_db):
    of = np.array(list(rts)); rt_k = np.interp(np.log2(FK), np.log2(of), np.array([rts[f] for f in of]))
    L = int(np.ceil(1.2 * rt_k.max() / DT)) + 1; tau = np.arange(1, L)
    tail = 10 ** (-6 * tau[None, :] * DT / rt_k[:, None])
    return tail / tail.sum(1, keepdims=True) * 10 ** (-drr_db / 10)


def reverb_feature(x_db, rts, drr_db, rng=None, colour_db=0.0, depth=0.0):
    P = 10 ** (x_db / 10); tail = tail_kernel(rts, drr_db)
    rev = np.stack([np.convolve(P[k], np.r_[0.0, tail[k]])[:P.shape[1]] for k in range(88)])
    if depth > 0:
        rev = rev * (1 - depth + depth * flicker(P.shape[1], rng))
    out = P + rev
    if colour_db > 0:
        out = out * 10 ** (rng.normal(0, colour_db, size=(88, 1)) / 10)
    return finish(out)


def oracle_feature(x_db, h):
    P = 10 ** (x_db / 10); H = np.abs(np.fft.rfft(h, 1 << 18)) ** 2; fr = np.fft.rfftfreq(1 << 18, 1 / SR)
    out = np.empty_like(P)
    for k, f in enumerate(FK):
        lo, hi = f * 2 ** (-1 / 24), min(f * 2 ** (1 / 24), SR / 2 * 0.95)
        b, a = ss.butter(2, [lo, hi], btype="band", fs=SR)
        e = ss.lfilter(b, a, h) ** 2; n = int(np.ceil(len(e) / HOP))
        env = np.pad(e, (0, n * HOP - len(e))).reshape(n, HOP).sum(1)
        out[k] = np.convolve(P[k], env / env.sum() * H[(fr >= lo) & (fr <= hi)].mean())[:P.shape[1]]
    return finish(out)


def stats(a, ref):
    m = a > a.max() - 60
    d = np.where(m, a - ref, np.nan); d -= np.nanmedian(d)
    with np.errstate(all="ignore"):
        colour = np.nanstd(np.nanmedian(d, axis=1))
    dd = np.diff(a, axis=1); mm = a[:, 1:] > a.max() - 40
    return dict(colour_sd=colour, fall=-np.median(dd[mm & (dd < 0)]), jitter=np.std(dd[mm]),
                active=np.mean(a > a.max() - 40))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smd-dir", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.smd_dir, "*.wav")), key=os.path.getsize, reverse=True)
    files = files[:: max(1, len(files) // a.n)][: a.n]          # spread over lengths: every 6th of SMD's 50
    dry = {}
    for f in files:
        y, sr = sf.read(f, dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        mid = len(y) // 2; h = int(a.seconds / 2 * SR); seg = y[mid - h: mid + h]
        dry[Path(f).stem] = seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9) * 0.05
    X = {k: cqt(v) for k, v in dry.items()}

    rng = np.random.default_rng(3); rows = []
    for name, y in dry.items():
        for _ in range(3):
            sos = peq_chain(rng); true = cqt(ss.sosfilt(sos, y))
            rows.append(dict(piece=name, dry_vs_true=err(X[name], true), feature_vs_true=err(eq_feature(X[name], sos), true)))
    pd.DataFrame(rows).to_csv(a.out_dir / "eq_validation.csv", index=False)

    rng = np.random.default_rng(9); rows = []
    for name, y in dry.items():
        for colour in [0, 1]:
            for snr in [10, 20, 30]:
                def draw():
                    nz = noise_audio(len(y), colour, rng)
                    return nz / np.sqrt(np.mean(nz ** 2)) * np.sqrt(np.mean(y ** 2)) * 10 ** (-snr / 20)
                n1, n2 = draw(), draw(); t1, t2 = cqt(y + n1), cqt(y + n2)
                nspec = np.median(librosa.amplitude_to_db(np.abs(librosa.cqt(n1.astype(np.float32), sr=SR, fmin=FK[0], n_bins=88,
                                                                            bins_per_octave=12, hop_length=HOP)), ref=1.0, top_db=None), axis=1)
                rows.append(dict(piece=name, colour=colour, snr=snr, real_vs_real=err(t2, t1),
                                 feature_vs_real=err(noise_feature(X[name], nspec, rng), t1), dry_vs_real=err(X[name], t1)))
    pd.DataFrame(rows).to_csv(a.out_dir / "noise_validation.csv", index=False)

    rng = np.random.default_rng(7); rooms = []
    for rt in [0.3, 0.5, 0.8, 1.1, 1.5]:
        for dist in [1.0, 3.0]:
            big = rt >= 0.9
            dims = [float(rng.uniform(10, 18) if big else rng.uniform(5, 9)), float(rng.uniform(14, 28) if big else rng.uniform(6, 14)),
                    float(rng.uniform(6, 12) if big else rng.uniform(3, 6))]
            h = make_rir(rt, dims, dist, rng); rts, drr = band_rt60_drr(h); rooms.append((rt, dist, h, rts, drr))
    rs = np.random.default_rng(5); cells, st = [], []
    for rt, dist, h, rts, drr in rooms:
        for name, y in dry.items():
            x = X[name]; true = cqt(ss.fftconvolve(y, h)[:len(y)])
            par = reverb_feature(x, rts, drr)
            cells.append(dict(rt60=rt, dist=dist, drr=drr, piece=name, dry=err(x, true), parametric=err(par, true), oracle=err(oracle_feature(x, h), true)))
            for label, f in [("dry", x), ("reverberated", true), ("parametric", par),
                             ("stochastic_depth1", reverb_feature(x, rts, drr, rs, 2.0, 1.0)),
                             ("stochastic_depth0.5", reverb_feature(x, rts, drr, rs, 2.0, 0.5))]:
                st.append(dict(rt60=rt, dist=dist, drr=drr, piece=name, model=label, **stats(f, x)))
    pd.DataFrame(cells).to_csv(a.out_dir / "reverb_cell_errors.csv", index=False)
    S = pd.DataFrame(st); S.to_csv(a.out_dir / "reverb_statistics.csv", index=False)
    cols = ["colour_sd", "fall", "jitter", "active"]
    tgt = S[S.model == "reverberated"].groupby(["rt60", "dist"])[cols].mean()
    summ = {}
    for m, g in S.groupby("model"):
        gm = g.groupby(["rt60", "dist"])[cols].mean()
        summ[m] = {**gm.mean().round(3).to_dict(), "mean_rel_err": round(float(((gm - tgt).abs() / tgt.abs()).mean().mean()), 3)}
    summ = pd.DataFrame(summ).T
    summ.to_csv(a.out_dir / "reverb_statistics_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
