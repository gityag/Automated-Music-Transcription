"""
Check the two out-of-domain test sets before the protocol is frozen,
without running any transcription model on them.

  Studio MAESTRO (Edwards et al., Zenodo 10082144): the MAESTRO v3 pieces
  re-recorded in a studio on a Disklavier, 16 kHz mono mix.
  MDS (Martak, Hu, Widmer, Zenodo 17467279): Disklavier recordings in
  genre, random and MAESTRO-test subsets.

The archives are read over HTTP range requests, so only the directory and a
few sample files are downloaded. For each set this reports:
  - which files the archive holds, and for Studio MAESTRO how many of the
    177 MAESTRO v3 test pieces it covers (matched by file stem);
  - sample rate, channels and duration of a few test recordings, against
    the duration of their reference MIDI;
  - the lag between audio and MIDI, found by cross-correlating the audio's
    onset strength (librosa) with the MIDI note onsets, corrected for the
    envelope's own delay measured on a synthesis of the same MIDI.
    Model-free: this is data preparation, allowed by the protocol before
    scoring.

Writes <out-dir>/test_set_check.json.

Usage:
  python scripts/check_test_sets.py --maestro-csv maestro-v3.0.0/maestro-v3.0.0.csv \
      --out-dir out/test_set_check
Either archive can be given as a local path instead of a URL (--studio-zip,
--mds-zip), which the tests use.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

STUDIO_URL = "https://zenodo.org/records/10082144/files/studio_maestro.zip?download=1"
MDS_URL = "https://zenodo.org/records/17467279/files/mds_dataset.zip?download=1"
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}
MIDI_EXT = {".mid", ".midi"}
SR = 16000
HOP = 160  # 10 ms


def with_retries(fn, tries: int = 6, first_wait_s: float = 10.0):
    """Call fn(), retrying on errors with doubling waits (10, 20, 40 ... s):
    Zenodo answers range requests with occasional 5xx errors under load."""
    import time
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            if attempt == tries - 1:
                raise
            wait = first_wait_s * 2 ** attempt
            print(f"  retry {attempt + 1}/{tries - 1} in {wait:.0f} s after {type(e).__name__}: {e}", flush=True)
            time.sleep(wait)


def open_zip(src: str):
    if src.startswith("http"):
        from remotezip import RemoteZip
        return with_retries(lambda: RemoteZip(src))
    return zipfile.ZipFile(src)


def stem(name: str) -> str:
    return PurePosixPath(name).stem


def audio_info(data: bytes) -> dict:
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(data)) as f:
        return {"sample_rate": f.samplerate, "channels": f.channels,
                "duration_s": round(f.frames / f.samplerate, 3)}


def load_audio(data: bytes) -> np.ndarray:
    import librosa
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def midi_onsets(midi_bytes: bytes) -> tuple[np.ndarray, float]:
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    on = np.array(sorted(n.start for inst in pm.instruments for n in inst.notes))
    return on, float(pm.get_end_time())


def _raw_lag(y: np.ndarray, onsets: np.ndarray, max_lag_s: float, seconds: float) -> tuple[float, float, float]:
    import librosa
    y = y[: int(seconds * SR)]
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    env = (env - env.mean()) / (env.std() + 1e-9)
    imp = np.zeros_like(env)
    idx = np.round(onsets[onsets < seconds] * SR / HOP).astype(int)
    idx = idx[idx < len(imp)]
    np.add.at(imp, idx, 1.0)
    imp = np.convolve(imp, np.hanning(5), mode="same")
    imp = (imp - imp.mean()) / (imp.std() + 1e-9)
    m = int(max_lag_s * SR / HOP)
    lags = np.arange(-m, m + 1)
    n = len(env)
    xc = np.array([np.dot(env[max(0, k):n + min(0, k)], imp[max(0, -k):n - max(0, k)]) / n for k in lags])
    best = int(np.argmax(xc))
    far = np.abs(lags - lags[best]) * HOP / SR > 0.05   # lags more than 50 ms from the peak
    runner_up = float(xc[far].max()) if far.any() else float("nan")
    return float(lags[best] * HOP / SR), float(xc[best]), runner_up


def estimate_lag(y: np.ndarray, onsets: np.ndarray, midi_bytes: bytes | None = None,
                 max_lag_s: float = 2.0, seconds: float = 120.0) -> dict:
    """Lag (s) that best aligns the audio's onset strength with the MIDI onsets.
    Positive: the audio is late relative to the MIDI. The onset-strength
    envelope itself peaks a little after a note starts (about 20 ms with these
    settings), so when the MIDI is given the same measurement is made on a
    plain synthesis of that MIDI, which has no lag, and subtracted."""
    lag, peak, runner_up = _raw_lag(y, onsets, max_lag_s, seconds)
    out = {"lag_raw_s": round(lag, 3), "peak_corr": round(peak, 3),
           "peak_over_runner_up": round(peak / runner_up, 2) if runner_up > 0 else None}
    if midi_bytes is not None:
        import pretty_midi
        pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
        ref = pm.synthesize(fs=SR)[: int(seconds * SR)].astype("float32")
        bias, _, _ = _raw_lag(ref, onsets, max_lag_s, seconds)
        out["method_bias_s"] = round(bias, 3)
        out["lag_s"] = round(lag - bias, 3)
    return out


def check_studio(src: str, maestro_csv: Path, n_samples: int) -> dict:
    rows = list(csv.DictReader(open(maestro_csv, newline="")))
    test = [r for r in rows if r["split"] == "test"]
    root = maestro_csv.parent
    with open_zip(src) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        audio = {stem(n): n for n in names if PurePosixPath(n).suffix.lower() in AUDIO_EXT}
        out = {"archive": src, "n_files": len(names),
               "extensions": dict(Counter(PurePosixPath(n).suffix.lower() for n in names)),
               "first_names": names[:10], "n_audio": len(audio)}
        all_stems = {stem(r["audio_filename"]): r["split"] for r in rows}
        out["audio_by_maestro_split"] = dict(Counter(all_stems.get(s, "unmatched") for s in audio))
        missing = [r["audio_filename"] for r in test if stem(r["audio_filename"]) not in audio]
        out["test_pieces"] = len(test)
        out["test_covered"] = len(test) - len(missing)
        out["test_missing"] = missing[:20]
        samples = []
        for r in [r for r in test if stem(r["audio_filename"]) in audio][:n_samples]:
            data = z.read(audio[stem(r["audio_filename"])])
            mid = (root / r["midi_filename"]).read_bytes()
            on, end = midi_onsets(mid)
            info = audio_info(data)
            info.update({"name": audio[stem(r["audio_filename"])], "midi_end_s": round(end, 3),
                         "csv_duration_s": float(r["duration"]),
                         **estimate_lag(load_audio(data), on, mid)})
            samples.append(info)
        out["samples"] = samples
    return out


def check_mds(src: str, n_samples: int) -> dict:
    with open_zip(src) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        folders = Counter(str(PurePosixPath(n).parent) for n in names)
        audio = [n for n in names if PurePosixPath(n).suffix.lower() in AUDIO_EXT]
        midi = {}
        for n in names:
            if PurePosixPath(n).suffix.lower() in MIDI_EXT:
                midi.setdefault(stem(n), []).append(n)
        out = {"archive": src, "n_files": len(names), "folders": dict(folders),
               "n_audio": len(audio), "n_midi": sum(len(v) for v in midi.values()),
               "audio_without_midi": [a for a in audio if stem(a) not in midi][:20]}
        csvs = [n for n in names if n.lower().endswith(".csv")]
        out["csv_headers"] = {c: next(csv.reader(io.StringIO(z.read(c).decode("utf-8", "replace"))), [])
                              for c in csvs}
        samples = []
        by_folder: dict[str, list[str]] = {}
        for a in audio:
            by_folder.setdefault(str(PurePosixPath(a).parent), []).append(a)
        for folder in sorted(by_folder):
            for a in sorted(by_folder[folder])[:n_samples]:
                data = z.read(a)
                info = {"name": a, **audio_info(data)}
                if stem(a) in midi:
                    mid = z.read(midi[stem(a)][0])
                    on, end = midi_onsets(mid)
                    info.update({"midi_end_s": round(end, 3), **estimate_lag(load_audio(data), on, mid)})
                samples.append(info)
        out["samples"] = samples
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maestro-csv", required=True, type=Path)
    ap.add_argument("--studio-zip", default=STUDIO_URL)
    ap.add_argument("--mds-zip", default=MDS_URL)
    ap.add_argument("--samples", type=int, default=3, help="recordings to read per set (per folder for MDS)")
    ap.add_argument("--skip", choices=["studio", "mds"], action="append", default=[])
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, fn in (("studio_maestro", lambda: check_studio(a.studio_zip, a.maestro_csv, a.samples)),
                     ("mds", lambda: check_mds(a.mds_zip, a.samples))):
        if name.split("_")[0] in a.skip:
            continue
        try:
            report[name] = fn()
        except Exception as e:  # report and carry on with the other set
            report[name] = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps({name: {k: v for k, v in report[name].items() if k not in ("first_names", "samples")}}, indent=1))
        for s in report[name].get("samples", []):
            print(" ", s)
    (a.out_dir / "test_set_check.json").write_text(json.dumps(report, indent=1))
    print("wrote", a.out_dir / "test_set_check.json")


if __name__ == "__main__":
    main()
