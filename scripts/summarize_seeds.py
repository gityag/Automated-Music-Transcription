"""
Mean and spread over training seeds, from evaluate_model.py JSONs.

A single run's score moves by up to about a point with a different
training seed, so a difference between two models only counts if it is
larger than that spread. This prints mean +- sd (and min..max) per metric
for each group of seed runs, and where every other single run falls
relative to each group.

Usage:
  python scripts/summarize_seeds.py \
      --group run3=results/maestro_test/model_maestro_test_run3_ci.json,results/maestro_test/model_maestro_test_run3_s22_ci.json,results/maestro_test/model_maestro_test_run3_s23_ci.json \
      --single run4=results/maestro_test/model_maestro_test_run4_ci.json \
      --out results/seeds/seeds_maestro_test.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = {"frame F1": ("frame", "f1"), "note F1": ("note", "onset_f1"),
           "note+offset F1": ("note", "onset_offset_f1")}


def scores(path: str) -> dict:
    d = json.loads(Path(path).read_text())
    return {m: 100 * d[g][k] for m, (g, k) in METRICS.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="NAME=a.json,b.json,... (seed runs)")
    ap.add_argument("--single", action="append", default=[], help="NAME=x.json (one run to place)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    result = {"groups": {}, "singles": {}}
    for spec in args.group:
        name, files = spec.split("=", 1)
        runs = [scores(f) for f in files.split(",")]
        g = {}
        for m in METRICS:
            v = np.array([r[m] for r in runs])
            g[m] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    "min": float(v.min()), "max": float(v.max()), "runs": v.tolist()}
        result["groups"][name] = {"files": files.split(","), "metrics": g}
        print(f"{name} ({len(runs)} seeds)")
        for m, s in g.items():
            print(f"  {m:15s} {s['mean']:6.2f} +- {s['sd']:.2f}   (min {s['min']:.2f}, max {s['max']:.2f})")

    for spec in args.single:
        name, f = spec.split("=", 1)
        r = scores(f)
        result["singles"][name] = {"file": f, "metrics": r}
        print(f"{name} (single run)")
        for gname, g in result["groups"].items():
            for m in METRICS:
                s = g["metrics"][m]
                z = (r[m] - s["mean"]) / s["sd"] if s["sd"] > 0 else float("nan")
                inside = s["min"] <= r[m] <= s["max"]
                print(f"  {m:15s} {r[m]:6.2f}   vs {gname}: {r[m] - s['mean']:+.2f} "
                      f"({z:+.1f} sd, {'inside' if inside else 'outside'} the seed range)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
