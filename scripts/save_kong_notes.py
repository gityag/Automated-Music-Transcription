"""
Run Kong et al.'s released transcriber on every recording in a folder and
save its notes, one .npz per recording (onsets, offsets, pitches in seconds
and MIDI numbers), so they can be re-scored later against any reference
convention (for example a different sustain-pedal threshold) without
running the model again.

Usage (needs `pip install piano_transcription_inference` and Internet for
the checkpoint on first use):
  python scripts/save_kong_notes.py --audio-dir AUDIO --out-dir out/kong_notes --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np

from amt.evaluation.external import events_to_notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    from piano_transcription_inference import PianoTranscription, sample_rate
    kong = PianoTranscription(device=torch.device(args.device))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted(Path(args.audio_dir).rglob("*.wav"))[: args.limit]
    for i, w in enumerate(wavs, 1):
        dst = out / f"{w.stem}.npz"
        if dst.exists():
            continue
        x, _ = librosa.load(w, sr=sample_rate, mono=True)
        notes = events_to_notes(kong.transcribe(x.astype(np.float64), None)["est_note_events"])
        np.savez(dst, onsets=np.array([n.start for n in notes]), offsets=np.array([n.end for n in notes]),
                 pitches=np.array([n.pitch for n in notes], dtype=np.int64))
        print(f"[{i}/{len(wavs)}] {w.stem}: {len(notes)} notes", flush=True)


if __name__ == "__main__":
    main()
