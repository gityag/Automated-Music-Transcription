"""
Test-time tuning compensation on SMD.

For each recording and each applied detuning (cents), estimate the
recording's tuning and re-centre the CQT on it before transcribing, with
no retraining. Three modes are scored for every model:

  none       standard A440 CQT (as in scripts/robustness.py)
  oracle     CQT shifted by the applied detuning only (undoes the shift we
             added; the recording's own small offset from A440 remains)
  estimated  CQT shifted by amt.features.tuning.estimate_tuning_cents on the
             audio as heard (applied shift plus the recording's own offset)

Writes one JSON per model, mode and level in the robustness.py format
(<out-dir>/<name>_<mode>_<level>.json), plus tuning_estimates.json with
every per-recording estimate.

Usage:
  python scripts/tuning_compensation.py --audio-dir AUDIO --cache-dir SMD_CACHE \
      --ckpt run4=path/best.pt --ckpt run5=path/best.pt \
      --levels -35,-25,-15,0,15,25,35 --out-dir out/tuning_comp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness import scaled_piece  # noqa: E402

from amt.data.cache import load_piece  # noqa: E402
from amt.evaluation.degrade import detune  # noqa: E402
from amt.evaluation.external import score_external_notes  # noqa: E402
from amt.evaluation.stats import summarize  # noqa: E402
from amt.features.tuning import estimate_tuning_cents  # noqa: E402
from amt.inference import load_checkpoint, transcribe_audio  # noqa: E402

MODES = ("none", "oracle", "estimated")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="NAME=PATH (repeat)")
    ap.add_argument("--levels", default="-35,-25,-15,0,15,25,35", help="applied detuning in cents")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--max-pieces", type=int, default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    levels = [int(v) for v in args.levels.split(",")]
    modes = args.modes.split(",")
    models = {}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        models[name] = load_checkpoint(path)
    cfg = next(iter(models.values()))[1]
    sr, fs = cfg.audio.sample_rate, cfg.audio.sample_rate / cfg.cqt.hop_length

    wavs = {p.stem: p for p in Path(args.audio_dir).rglob("*.wav")}
    pieces = [load_piece(p, with_notes=True) for p in sorted(Path(args.cache_dir).rglob("*.npz"))[: args.max_pieces]]
    audio = {pc.stem: librosa.load(wavs[pc.stem], sr=sr, mono=True)[0] for pc in pieces}

    est_path = out / "tuning_estimates.json"
    estimates = json.loads(est_path.read_text()) if est_path.exists() else {}
    for level in levels:
        tag = f"{level:+d}c"
        todo = [(n, m) for n in models for m in modes if not (out / f"{n}_{m}_{tag}.json").exists()]
        if not todo:
            print(f"{tag}: done already, skipping", flush=True)
            continue
        rows = {key: [] for key in todo}
        for i, pc in enumerate(pieces, 1):
            x, scale = detune(audio[pc.stem], sr, level) if level else (audio[pc.stem], 1.0)
            ref = scaled_piece(pc, scale, n_frames=1 + len(x) // cfg.cqt.hop_length, fs=fs)
            est_c = estimate_tuning_cents(x, sr)
            estimates.setdefault(tag, {})[pc.stem] = est_c
            shift = {"none": 0.0, "oracle": float(level), "estimated": est_c}
            for name, mode in todo:
                model, mcfg, device = models[name]
                notes = transcribe_audio(x, sr, model, mcfg, device=device, tuning_cents=shift[mode])
                rows[(name, mode)].append(score_external_notes(notes, ref, fs=fs))
            print(f"  {tag} [{i}/{len(pieces)}] {pc.stem}  estimated {est_c:+.1f} c", flush=True)
        est_path.write_text(json.dumps(estimates, indent=1))
        for (name, mode), r in rows.items():
            res = {"system": name, "mode": mode, "condition": f"detune_{tag}", "applied_cents": level,
                   "n_pieces": len(r),
                   "frame": {k: float(np.mean([p["frame"][k] for p in r])) for k in r[0]["frame"]},
                   "note": {k: float(np.mean([p["note"][k] for p in r])) for k in r[0]["note"]},
                   "ci": summarize(r), "per_piece": r}
            (out / f"{name}_{mode}_{tag}.json").write_text(json.dumps(res, indent=1))
            print(f"{tag:6s} {name:6s} {mode:9s} note {res['note']['onset_f1']:.3f}  "
                  f"on+off {res['note']['onset_offset_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
