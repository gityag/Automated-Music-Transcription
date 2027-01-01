"""
Train the frame CNN on cached MAESTRO features.

Examples:
  # quick smoke test (10 pieces, 2 short epochs)
  python scripts/train.py --cache /kaggle/working/maestro --out /kaggle/working/run0 \
      --max-train-hours 2 --max-val-pieces 6 --epochs 2 --steps-per-epoch 50

  # full run with the config's settings
  python scripts/train.py --cache /kaggle/working/maestro --out /kaggle/working/run1 --config configs/default.yaml

  # with reverberant copies (scripts/cache_reverb_copies.py) and a config that sets train.reverb_p
  python scripts/train.py --cache $CACHE --reverb-cache $REVERB --out /kaggle/working/s2 --config configs/s3_reverb.yaml --epochs 10

  # seed repeat of the onset-head model
  python scripts/train.py --cache $CACHE --out /kaggle/working/run2b --config configs/onset.yaml --epochs 10 --seed 22
"""
from __future__ import annotations

import argparse

from amt.config import Config
from amt.data.cache import attach_alt_copies, load_split, total_hours
from amt.training.loop import train
from amt.utils.provenance import collect_run_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="folder with train/ validation/ test/ subfolders")
    ap.add_argument("--out", required=True, help="where checkpoints and history.json go")
    ap.add_argument("--config", default=None, help="YAML config (defaults if omitted)")
    ap.add_argument("--max-train-hours", type=float, default=None)
    ap.add_argument("--max-val-pieces", type=int, default=24, help="validation pieces scored each epoch")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--reverb-cache", default=None,
                    help="folder of reverberant feature copies (copy*/train/*.npz) for train.reverb_p")
    ap.add_argument("--seed", type=int, default=None,
                    help="override train.seed (e.g. a seed repeat); the validation subset does not change")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.seed is not None:
        cfg.train.seed = args.seed
    fs = cfg.audio.sample_rate / cfg.cqt.hop_length

    # The validation subset uses a FIXED seed (the split seed), not the
    # training seed, so every run selects its checkpoint on the same pieces.
    # Reference notes are loaded so checkpoints are chosen by note F1.
    train_pieces = load_split(args.cache, "train", max_hours=args.max_train_hours, seed=cfg.train.seed, fs=fs)
    val_pieces = load_split(args.cache, "validation", max_pieces=args.max_val_pieces,
                            seed=cfg.split.seed, with_notes=True, fs=fs)
    if getattr(cfg.train, "reverb_p", 0.0) > 0:
        if not args.reverb_cache:
            raise SystemExit("train.reverb_p > 0 needs --reverb-cache")
        counts = attach_alt_copies(train_pieces, args.reverb_cache)
        print(f"reverberant copies per train piece: {dict(sorted(counts.items()))}")
    print(f"seed {cfg.train.seed}, onset_head {cfg.model.onset_head}, conv {cfg.model.conv_channels}")
    print(f"loaded {len(train_pieces)} train pieces ({total_hours(train_pieces, fs):.1f} h), "
          f"{len(val_pieces)} val pieces ({total_hours(val_pieces, fs):.1f} h)")

    train(cfg, train_pieces, val_pieces, args.out, epochs=args.epochs,
          steps_per_epoch=args.steps_per_epoch, resume=not args.no_resume,
          run_info=collect_run_info({"args": vars(args)}))


if __name__ == "__main__":
    main()
