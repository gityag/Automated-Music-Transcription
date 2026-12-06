"""
Evaluate on an external set of real recordings with aligned MIDI (e.g. MAPS
ENSTDkAm / ENSTDkCl), with and without tuning compensation.

Pairs every .wav with the .mid of the same stem under --data-dir (default
pattern picks MAPS' MUS pieces). References come from the MIDI with the
repo's sustain-pedal rule (--pedal-threshold, default 64), so they follow
the same convention as the MAESTRO and SMD results.

Modes, for each system:
  none        audio as recorded
  recentre    CQT bins shifted onto the estimated tuning (our models only)
  resample    audio pitch-shifted by minus the estimated tuning before
              transcription, then note times mapped back; works for any
              model, including Kong et al.

Writes <out-dir>/<system>_<mode>.json in the robustness.py format plus
tuning_estimates.json.

Usage:
  python scripts/eval_external_set.py --data-dir MAPS_DIR --set-name maps_enstdk \
      --ckpt run4=a/best.pt --ckpt run5=b/best.pt --kong --out-dir out/maps
"""
from __future__ import annotations

import argparse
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


def find_pairs(data_dir: str, pattern: str) -> list[tuple[Path, Path]]:
    pairs = []
    for wav in sorted(Path(data_dir).rglob(pattern)):
        mid = wav.with_suffix(".mid")
        if mid.exists():
            pairs.append((wav, mid))
    return pairs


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
    ap.add_argument("--data-dir", required=True)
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

    pairs = find_pairs(args.data_dir, args.pattern)[: args.max_pieces]
    if not pairs:
        raise SystemExit(f"no {args.pattern} files with a matching .mid under {args.data_dir}")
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
