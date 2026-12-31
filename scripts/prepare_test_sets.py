"""
Prepare the out-of-domain test sets for Stage 4 without running any
transcription model (docs/protocol.md, "Test-set preparation").

For every Studio MAESTRO recording of the 177 MAESTRO v3 test pieces and
every MDS recording, this:
  - measures the audio-MIDI lag over the first --lag-seconds, as in
    scripts/check_test_sets.py (onset strength against MIDI onsets, corrected
    for the envelope's own delay);
  - estimates the recording's tuning with amt.features.tuning (the same
    estimator the tuning correction uses), to settle whether H6 can be tested;
  - with --save-audio, writes a 16 kHz mono FLAC copy and the reference MIDI
    under <out-dir>/audio/<set>/, so Stage 4 does not download the archives
    again.

Archives are read over HTTP range requests (or from local paths), one
recording at a time, in --workers processes.

Writes <out-dir>/test_set_prep.csv (one row per recording) and
<out-dir>/test_set_prep_summary.json (per subset: counts, lag and tuning
quantiles, how many recordings lie 8 cents or more from A440).

Usage:
  python scripts/prepare_test_sets.py --maestro-csv maestro-v3.0.0/maestro-v3.0.0.csv \\
      --out-dir out/test_set_prep --save-audio --workers 4
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_test_sets as cts  # noqa: E402

FIELDS = ["set", "subset", "name", "sample_rate", "channels", "duration_s", "midi_end_s",
          "lag_raw_s", "method_bias_s", "lag_s", "peak_corr", "peak_over_runner_up",
          "tuning_cents", "error"]
_ZIPS: dict[str, object] = {}


def _zip(src: str):
    if src not in _ZIPS:
        _ZIPS[src] = cts.open_zip(src)
    return _ZIPS[src]


def _read(src: str, name: str) -> bytes:
    """Read one archive member, reopening the archive between retries."""
    def attempt():
        try:
            return _zip(src).read(name)
        except Exception:
            _ZIPS.pop(src, None)
            raise
    return cts.with_retries(attempt)


def process(job: dict) -> dict:
    from amt.features.tuning import estimate_tuning_cents
    row = {k: "" for k in FIELDS}
    row.update(set=job["set"], subset=job["subset"], name=job["name"])
    try:
        data = _read(job["zip"], job["name"])
        midi = Path(job["midi_path"]).read_bytes() if job.get("midi_path") else _read(job["zip"], job["midi_name"])
        info = cts.audio_info(data)
        y = cts.load_audio(data)
        onsets, end = cts.midi_onsets(midi)
        lag = cts.estimate_lag(y, onsets, midi, seconds=job["lag_seconds"])
        row.update(info, midi_end_s=round(end, 3), **lag,
                   tuning_cents=round(estimate_tuning_cents(y, cts.SR), 2))
        if job["save_dir"]:
            import soundfile as sf
            stem = PurePosixPath(job["name"]).stem
            d = Path(job["save_dir"]) / job["set"] / job["subset"]
            d.mkdir(parents=True, exist_ok=True)
            sf.write(d / f"{stem}.flac", y, cts.SR, format="FLAC", subtype="PCM_16")
            (d / f"{stem}.mid").write_bytes(midi)
    except Exception as e:  # keep going; the row records what failed
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def studio_jobs(src: str, maestro_csv: Path) -> list[dict]:
    rows = [r for r in csv.DictReader(open(maestro_csv, newline="")) if r["split"] == "test"]
    z = _zip(src)
    audio = {cts.stem(n): n for n in z.namelist() if PurePosixPath(n).suffix.lower() in cts.AUDIO_EXT}
    jobs = []
    for r in rows:
        s = cts.stem(r["audio_filename"])
        if s in audio:
            jobs.append({"set": "studio_maestro", "subset": "test", "zip": src, "name": audio[s],
                         "midi_path": str(maestro_csv.parent / r["midi_filename"])})
    return jobs


def mds_jobs(src: str) -> list[dict]:
    z = _zip(src)
    names = z.namelist()
    midi = {cts.stem(n): n for n in names if PurePosixPath(n).suffix.lower() in cts.MIDI_EXT}
    jobs = []
    for n in names:
        if PurePosixPath(n).suffix.lower() in cts.AUDIO_EXT and cts.stem(n) in midi:
            jobs.append({"set": "mds", "subset": PurePosixPath(n).parent.name, "zip": src, "name": n,
                         "midi_name": midi[cts.stem(n)]})
    return jobs


def summarize(rows: list[dict], threshold: float = 8.0) -> dict:
    out: dict[str, dict] = {}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(f"{r['set']}/{r['subset']}", []).append(r)
    for g, rs in sorted(groups.items()):
        ok = [r for r in rs if not r["error"]]
        lag = np.array([float(r["lag_s"]) for r in ok]) if ok else np.array([])
        tun = np.array([float(r["tuning_cents"]) for r in ok]) if ok else np.array([])
        q = lambda a: [round(float(v), 3) for v in np.quantile(a, [0, 0.25, 0.5, 0.75, 1])] if a.size else []
        out[g] = {"n": len(rs), "errors": len(rs) - len(ok),
                  "lag_s_min_q1_median_q3_max": q(lag),
                  "tuning_cents_min_q1_median_q3_max": q(tun),
                  f"n_abs_tuning_ge_{threshold:g}": int((np.abs(tun) >= threshold).sum()) if tun.size else 0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maestro-csv", required=True, type=Path)
    ap.add_argument("--studio-zip", default=cts.STUDIO_URL)
    ap.add_argument("--mds-zip", default=cts.MDS_URL)
    ap.add_argument("--skip", choices=["studio", "mds"], action="append", default=[])
    ap.add_argument("--lag-seconds", type=float, default=300.0)
    ap.add_argument("--save-audio", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N recordings per set (testing)")
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    failed_sets = {}
    for name, make in (("studio", lambda: studio_jobs(a.studio_zip, a.maestro_csv)),
                       ("mds", lambda: mds_jobs(a.mds_zip))):
        if name in a.skip:
            continue
        try:
            js = make()
        except Exception as e:  # one unreachable archive must not stop the other set
            failed_sets[name] = f"{type(e).__name__}: {e}"
            print(f"{name}: could not open the archive ({failed_sets[name]})", flush=True)
            continue
        print(f"{name}: {len(js)} recordings", flush=True)
        jobs += js[: a.limit] if a.limit else js
    save_dir = str(a.out_dir / "audio") if a.save_audio else ""
    for j in jobs:
        j.update(lag_seconds=a.lag_seconds, save_dir=save_dir)
    _ZIPS.clear()  # workers open their own connections
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done", flush=True)
    rows.sort(key=lambda r: (r["set"], r["subset"], r["name"]))
    with open(a.out_dir / "test_set_prep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    if failed_sets:
        summary["sets_not_opened"] = failed_sets
    (a.out_dir / "test_set_prep_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
