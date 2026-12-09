"""
Collect the per-condition JSONs written by scripts/robustness.py into one
table: {condition: {name: {frame_f1, note_f1, onset_offset_f1}}}, the
format scripts/make_figures.py reads. Optionally merges into an existing
table so new models are added next to the ones already there.

Usage:
  python scripts/robustness_table.py \
      --dir run3=results/robustness_run3:ours --dir run5=results/robustness_run5:ours \
      --dir kong=results/robustness_kong:kong \
      --merge results/smd/robustness_smd.json --out results/smd/robustness_smd.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True,
                    help="NAME=FOLDER:SYSTEM, where FOLDER holds SYSTEM_<condition>.json files")
    ap.add_argument("--merge", default=None, help="existing table to add to")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    table = json.loads(Path(args.merge).read_text()) if args.merge and Path(args.merge).exists() else {}
    names = []
    for spec in args.dir:
        name, rest = spec.split("=", 1)
        folder, system = rest.rsplit(":", 1)
        names.append(name)
        files = sorted(Path(folder).glob(f"{system}_*.json"))
        if not files:
            raise SystemExit(f"no {system}_*.json files in {folder}")
        for f in files:
            d = json.loads(f.read_text())
            table.setdefault(d["condition"], {})[name] = {
                "frame_f1": d["frame"]["f1"], "note_f1": d["note"]["onset_f1"],
                "onset_offset_f1": d["note"]["onset_offset_f1"], "n_pieces": d["n_pieces"]}

    conds = list(table)
    shown = sorted({n for c in conds for n in table[c]}, key=lambda n: (n not in names, n))
    print(f"{'note F1':16s}" + "".join(f"{n:>9s}" for n in shown))
    for c in conds:
        row = "".join(f"{100 * table[c][n]['note_f1']:9.1f}" if n in table[c] else f"{'-':>9s}" for n in shown)
        print(f"{c:16s}{row}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(table, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
