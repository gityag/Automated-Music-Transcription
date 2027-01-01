"""
Cache reverberant copies of the cached MAESTRO training features (Stage 3,
run this on Kaggle; CPU only).

For every piece in <cache>/train/ it loads the original audio, convolves it
with the impulse response of a randomly simulated room, restores the dry
recording's RMS level, and computes the log-CQT with the repository's
settings. The result is frame-aligned with the dry features, so the dry
labels are reused: only the features are written.

Why audio and not features: a feature-domain reverberation model made the
features less like those of real reverberant audio than no augmentation at
all (docs/augmentation_validation.md).

Rooms (pyroomacoustics, image-source method with randomised images, which
gives early reflections as well as the tail): target RT60 uniform in
--rt60-range, room size growing with RT60, source-microphone distance
uniform in --dist-range. One room per piece and copy, seeded by
(--seed, copy, piece), so a rerun gives the same rooms.

Memory: at training time every copy is held in RAM like the dry features
(about 6.3 GB per copy for MAESTRO's 962 training pieces, 160 h), so one
copy is the default on a 30 GB machine.

Writes <out>/copy<c>/train/<stem>.npz with
  cqt (float16, 88 x n_frames), stem, and the room: rt60_target, dist,
  dims, measured drr_db, rt60_500, rt60_2000
and <out>/copy<c>/train_rooms.json listing the rooms. Resume-safe.

Usage:
  pip install pyroomacoustics
  python scripts/cache_reverb_copies.py --root $MAESTRO --cache $CACHE --out /kaggle/working/maestro_reverb \\
      --copies 1 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import scipy.signal as ss

from amt.config import Config
from amt.features.cqt import compute_log_cqt

CFG = Config()


def simulate_room(rng: np.random.Generator, sr: int, rt60_range=(0.2, 1.5), dist_range=(0.5, 4.0)):
    """Impulse response of a random shoebox room, peak-normalised, and the
    room's description. Rooms that need an absorption above 1 for the drawn
    RT60 are redrawn."""
    import pyroomacoustics as pra
    for _ in range(50):
        rt60 = float(rng.uniform(*rt60_range))
        s = 0.6 + rt60
        dims = [float(rng.uniform(4, 8) * s), float(rng.uniform(5, 10) * s), float(rng.uniform(2.7, 4.0) * max(1.0, 0.8 * s))]
        try:
            e_abs, max_order = pra.inverse_sabine(rt60, dims)
        except ValueError:
            continue
        room = pra.ShoeBox(dims, fs=sr, materials=pra.Material(e_abs), max_order=min(max_order, 30),
                           use_rand_ism=True, max_rand_disp=0.05)
        src = np.array(dims) * rng.uniform([0.2, 0.2, 0.25], [0.8, 0.8, 0.5])
        room.add_source(src)
        d = rng.normal(size=3); d[2] = rng.normal(scale=0.2)
        dist = float(rng.uniform(*dist_range))
        mic = np.clip(src + d / np.linalg.norm(d) * dist, 0.3, np.array(dims) - 0.3)
        room.add_microphone(mic)
        # pyroomacoustics draws the randomised image positions from its own
        # package generator: seed it from this room's generator so that a rerun
        # gives the same impulse response
        pra.random.seed(int(rng.integers(2 ** 31)))
        room.compute_rir()
        h = np.asarray(room.rir[0][0], dtype=np.float64)
        # Start the response just before its direct-path peak. Left in, the
        # travel time to the microphone plus the simulator's fractional-delay
        # filter would shift the features up to one frame behind the labels;
        # the half filter kept (40 samples, 2.5 ms) is a sixth of a frame.
        half = pra.constants.get("frac_delay_length") // 2
        h = h[max(0, int(np.argmax(np.abs(h))) - half):]
        return h / np.max(np.abs(h)), {"rt60_target": rt60, "dist": float(np.linalg.norm(mic - src)), "dims": dims}
    raise RuntimeError("could not draw a feasible room")


def describe_rir(h: np.ndarray, sr: int) -> dict:
    """Measured direct-to-reverberant ratio and RT60 (T20) at 500 Hz and 2 kHz."""
    pk = int(np.argmax(np.abs(h))); w = int(0.0025 * sr)
    out = {"drr_db": float(10 * np.log10(np.sum(h[max(0, pk - w):pk + w] ** 2) / max(np.sum(h[pk + w:] ** 2), 1e-20)))}
    for fc in (500, 2000):
        b, a = ss.butter(3, [fc / np.sqrt(2), fc * np.sqrt(2)], btype="band", fs=sr)
        e = ss.lfilter(b, a, h[pk:]) ** 2
        sch = np.cumsum(e[::-1])[::-1]
        sdb = 10 * np.log10(sch / sch[0] + 1e-12)
        i5, i25 = int(np.argmax(sdb < -5)), int(np.argmax(sdb < -25))
        out[f"rt60_{fc}"] = float(3.0 * (i25 - i5) / sr) if i25 > i5 else float("nan")
    return out


def reverberate(audio: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolve, keep the original length, restore the original RMS."""
    y = ss.fftconvolve(audio.astype(np.float64), h)[: len(audio)]
    rms_in, rms_out = np.sqrt(np.mean(audio.astype(np.float64) ** 2)), np.sqrt(np.mean(y ** 2))
    return (y * (rms_in / max(rms_out, 1e-12))).astype(np.float32)


def job_seed(seed: int, copy: int, stem: str) -> list[int]:
    return [seed, copy, zlib.crc32(stem.encode())]


def cache_one(job: dict) -> dict:
    out = Path(job["out_path"])
    if out.exists():
        return {"stem": job["stem"], "status": "skipped"}
    t0 = time.time()
    try:
        sr = CFG.audio.sample_rate
        audio, _ = librosa.load(job["wav"], sr=sr)
        h, room = simulate_room(np.random.default_rng(job_seed(job["seed"], job["copy"], job["stem"])), sr,
                                job["rt60_range"], job["dist_range"])
        room.update(describe_rir(h, sr))
        c = CFG.cqt
        cqt = compute_log_cqt(reverberate(audio, h), sr, c.fmin_midi, c.n_bins, c.bins_per_octave, c.hop_length, top_db=c.top_db)
        dry_shape = tuple(np.load(job["dry_path"])["cqt"].shape)
        if cqt.shape != dry_shape:
            raise ValueError(f"reverberant features {cqt.shape} do not match the dry ones {dry_shape}")
        tmp = str(out) + ".tmp.npz"
        np.savez_compressed(tmp, cqt=cqt.astype(np.float16), stem=job["stem"],
                            **{k: np.asarray(v) for k, v in room.items()})
        os.replace(tmp, out)
        return {"stem": job["stem"], "status": "ok", "room": room,
                "audio_seconds": len(audio) / sr, "wall_seconds": time.time() - t0}
    except Exception as e:  # keep going; report at the end
        return {"stem": job["stem"], "status": "FAILED", "error": repr(e)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="MAESTRO folder with maestro-v3.0.0.csv and the year folders")
    ap.add_argument("--cache", required=True, help="feature cache with train/<stem>.npz (scripts/cache_maestro_features.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--copies", type=int, default=1,
                    help="copies per piece; each holds the features of the whole split in memory at training time")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--rt60-range", type=float, nargs=2, default=[0.2, 1.5])
    ap.add_argument("--dist-range", type=float, nargs=2, default=[0.5, 4.0])
    ap.add_argument("--limit", type=int, default=None, help="first N pieces only (timing tests)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    root = Path(a.root)
    df = pd.read_csv(root / "maestro-v3.0.0.csv")
    wav_by_stem = {Path(f).stem: root / f for f in df["audio_filename"]}
    dry = sorted((Path(a.cache) / a.split).glob("*.npz"))
    if a.limit:
        dry = dry[: a.limit]
    missing = [p.stem for p in dry if p.stem not in wav_by_stem]
    if missing:
        raise SystemExit(f"{len(missing)} cached pieces have no audio in {root}, e.g. {missing[:3]}")

    for c in range(a.copies):
        out_dir = Path(a.out) / f"copy{c}" / a.split
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [{"stem": p.stem, "wav": str(wav_by_stem[p.stem]), "dry_path": str(p), "out_path": str(out_dir / p.name),
                 "copy": c, "seed": a.seed, "rt60_range": a.rt60_range, "dist_range": a.dist_range} for p in dry]
        t0, results = time.time(), []
        print(f"copy {c}: {len(jobs)} pieces, {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(cache_one, jobs), 1):
                results.append(r)
                if r["status"] == "FAILED":
                    print(f"  [{i}/{len(jobs)}] FAILED {r['stem']}: {r['error']}", flush=True)
                elif i % 20 == 0 or i == len(jobs):
                    done = sum(x.get("audio_seconds", 0) for x in results)
                    print(f"  [{i}/{len(jobs)}] {done / 3600:.1f} h of audio in {(time.time() - t0) / 60:.1f} min", flush=True)
        rooms = {}
        for p in dry:   # read back every piece's room, including those cached by an earlier session
            f = out_dir / p.name
            if f.exists():
                d = np.load(f)
                rooms[p.stem] = {k: (d[k].tolist()) for k in ("rt60_target", "dist", "dims", "drr_db", "rt60_500", "rt60_2000")}
        (Path(a.out) / f"copy{c}" / f"{a.split}_rooms.json").write_text(json.dumps(rooms, indent=1))
        failed = [r for r in results if r["status"] == "FAILED"]
        drr = np.array([v["drr_db"] for v in rooms.values()]); rt = np.array([v["rt60_500"] for v in rooms.values()])
        print(f"copy {c}: {len(rooms)} of {len(dry)} pieces cached, {len(failed)} failed; "
              f"DRR median {np.median(drr):+.1f} dB [{np.min(drr):+.1f}, {np.max(drr):+.1f}], "
              f"RT60 at 500 Hz median {np.nanmedian(rt):.2f} s [{np.nanmin(rt):.2f}, {np.nanmax(rt):.2f}]", flush=True)


if __name__ == "__main__":
    main()
