"""
Evaluate on an external set of real recordings with aligned MIDI (e.g. MAPS
ENSTDkAm / ENSTDkCl), with and without tuning compensation.

Pairs every .wav with the .mid of the same stem under --data-dir (default
pattern picks MAPS' MUS pieces), or under --midi-dir when the MIDI files are
kept apart (e.g. PianoVAM's Audio/ and MIDI/). --stems-file keeps only the
recordings whose stems it lists, one per line. References come from the MIDI with the
repo's sustain-pedal rule (--pedal-threshold, default 64), so they follow
the same convention as the MAESTRO and SMD results.

Modes, for each system:
  none        audio as recorded
  recentre    CQT bins shifted onto the estimated tuning (our models only)
  resample    audio pitch-shifted by minus the estimated tuning before
              transcription, then note times mapped back; works for any
              model, including Kong et al.

With --maestro-csv, the pieces of one MAESTRO split (--split) are taken
from the dataset's metadata CSV instead, with audio and MIDI paths relative
to the CSV's folder.

Writes <out-dir>/<system>_<mode>.json in the robustness.py format plus
tuning_estimates.json.

Usage:
  python scripts/eval_external_set.py --data-dir MAPS_DIR --set-name maps_enstdk \
      --ckpt run4=a/best.pt --ckpt run5=b/best.pt --kong --out-dir out/maps
  python scripts/eval_external_set.py --maestro-csv MAESTRO/maestro-v3.0.0.csv --split test \
      --set-name maestro_test --ckpt run4=a/best.pt --modes none,recentre --out-dir out/maestro_test
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np

from amt.data.midi import Note, dedupe_notes, extend_notes_with_sustain_pedal, notes_to_piano_roll
from amt.evaluation.degrade import detune
from amt.evaluation.external import events_to_notes, score_external_notes
from amt.evaluation.stats import summarize
from amt.features.tuning import estimate_tuning_cents
from amt.inference import load_checkpoint, transcribe_audio


def find_pairs(data_dir: str, pattern: str, midi_dir: str | None = None) -> list[tuple[Path, Path]]:
    pairs = []
    for wav in sorted(Path(data_dir).rglob(pattern)):
        folder = Path(midi_dir) if midi_dir else wav.parent
        for ext in (".mid", ".midi"):
            mid = folder / (wav.stem + ext)
            if mid.exists():
                pairs.append((wav, mid))
                break
    return pairs


def maestro_pairs(csv_path: str, split: str) -> list[tuple[Path, Path]]:
    root = Path(csv_path).parent
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    pairs = [(root / r["audio_filename"], root / r["midi_filename"]) for r in rows]
    missing = [str(w) for w, m in pairs if not (w.exists() and m.exists())]
    if missing:
        raise SystemExit(f"{len(missing)} {split} files missing under {root}, e.g. {missing[0]}")
    return sorted(pairs)


def make_piece(stem: str, ref: list[Note], n_frames: int, fs: float):
    frame, _ = notes_to_piano_roll(ref, n_frames=n_frames, fs=fs, pitch_low=21, pitch_high=108)
    return SimpleNamespace(stem=stem, frame=frame.astype(np.uint8),
                           ref_pitches=np.array([n.pitch for n in ref]),
                           ref_onsets=np.array([n.start for n in ref]),
                           ref_offsets=np.array([n.end for n in ref]))


def rescale(notes: list[Note], factor: float) -> list[Note]:
    return [Note(n.pitch, n.start * factor, n.end * factor, n.velocity) for n in notes]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", help="folder searched for --pattern recordings")
    ap.add_argument("--midi-dir", help="folder holding the .mid files, if not next to the audio")
    ap.add_argument("--stems-file", help="text file of recording stems to keep, one per line")
    ap.add_argument("--maestro-csv", help="MAESTRO metadata CSV; use one split instead of --data-dir")
    ap.add_argument("--split", default="test", help="MAESTRO split with --maestro-csv")
    ap.add_argument("--pattern", default="MAPS_MUS-*.wav", help="glob for the recordings under --data-dir")
    ap.add_argument("--set-name", default="external")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=PATH (repeat)")
    ap.add_argument("--kong", action="store_true", help="also score Kong et al. (needs piano_transcription_inference)")
    ap.add_argument("--modes", default="none,recentre,resample")
    ap.add_argument("--pedal-threshold", type=int, default=64)
    ap.add_argument("--max-pieces", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = args.modes.split(",")
    models = {}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        models[name] = load_checkpoint(path, device=args.device)
    kong = None
    if args.kong:
        import torch
        from piano_transcription_inference import PianoTranscription
        kong = PianoTranscription(device=torch.device(args.device))
    sr, hop = 16000, 256
    fs = sr / hop

    if args.maestro_csv:
        pairs = maestro_pairs(args.maestro_csv, args.split)[: args.max_pieces]
    elif args.data_dir:
        pairs = find_pairs(args.data_dir, args.pattern, args.midi_dir)
        if args.stems_file:
            keep = {line.strip() for line in open(args.stems_file) if line.strip()}
            pairs = [(w, m) for w, m in pairs if w.stem in keep]
        pairs = pairs[: args.max_pieces]
    else:
        raise SystemExit("give --data-dir or --maestro-csv")
    if not pairs:
        raise SystemExit(f"no recordings found ({args.maestro_csv or args.data_dir})")
    print(f"{len(pairs)} recordings", flush=True)

    systems = [(n, m) for n in models for m in modes]
    if kong is not None:
        systems += [("kong", m) for m in modes if m != "recentre"]
    rows = {key: [] for key in systems}
    estimates = {}
    for i, (wav, mid) in enumerate(pairs, 1):
        x = librosa.load(wav, sr=sr, mono=True)[0]
        ref = dedupe_notes(extend_notes_with_sustain_pedal(str(mid), threshold=args.pedal_threshold))
        dur = len(x) / sr   # keep reference notes inside the recording
        n_ref = len(ref)
        ref = [Note(n.pitch, n.start, min(n.end, dur), n.velocity) for n in ref if n.start < dur]
        if len(ref) < n_ref:
            print(f"  {wav.stem}: dropped {n_ref - len(ref)} reference notes after the audio ends", flush=True)
        piece = make_piece(wav.stem, ref, n_frames=1 + len(x) // hop, fs=fs)
        est_c = estimate_tuning_cents(x, sr)
        estimates[wav.stem] = est_c
        resampled, scale = (detune(x, sr, -est_c) if "resample" in modes else (None, 1.0))
        for name, mode in systems:
            if name == "kong":
                audio = x if mode == "none" else resampled
                notes = events_to_notes(kong.transcribe(audio.astype(np.float64), None)["est_note_events"])
            else:
                model, cfg, device = models[name]
                if mode == "recentre":
                    notes = transcribe_audio(x, sr, model, cfg, device=device, tuning_cents=est_c)
                else:
                    notes = transcribe_audio(x if mode == "none" else resampled, sr, model, cfg, device=device)
            if mode == "resample":
                notes = rescale(notes, 1.0 / scale)   # resampled time -> original time
            rows[(name, mode)].append(score_external_notes(notes, piece, fs=fs))
        print(f"[{i}/{len(pairs)}] {wav.stem}  tuning {est_c:+.1f} c", flush=True)

    (out / "tuning_estimates.json").write_text(json.dumps(estimates, indent=1))
    for (name, mode), r in rows.items():
        res = {"system": name, "mode": mode, "set": args.set_name, "pedal_threshold": args.pedal_threshold,
               "n_pieces": len(r),
               "frame": {k: float(np.mean([p["frame"][k] for p in r])) for k in r[0]["frame"]},
               "note": {k: float(np.mean([p["note"][k] for p in r])) for k in r[0]["note"]},
               "ci": summarize(r), "per_piece": r}
        (out / f"{name}_{mode}.json").write_text(json.dumps(res, indent=1))
        print(f"{name:6s} {mode:9s} frame {res['frame']['f1']:.3f}  note {res['note']['onset_f1']:.3f}  "
              f"on+off {res['note']['onset_offset_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
