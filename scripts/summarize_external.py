"""
Summarise an external-set evaluation (the folders eval_external_set.py
writes): mean scores per system group and mode, the paired effect of each
tuning-compensation mode against no compensation, differences between
groups without compensation, and the spread of the estimated tunings.

Groups pool seeds: `--group run4=run4_s21,run4_s23`. Intervals come from a
two-level bootstrap over seeds and pieces, so they include seed variance.
A compensation effect compares each model with itself, so seeds and pieces
are resampled as pairs; a difference between groups resamples each group's
seeds separately. A group with one member (e.g. Kong et al.'s model) is
resampled over pieces only.

With --date-from-stem, recordings whose stems start with YYYY-MM-DD (as in
PianoVAM) also get the Spearman correlation between recording date and
estimated tuning, and the median tuning per month: a piano that drifts out
of tune between tunings shows up here.

Usage:
  python scripts/summarize_external.py --dir results/maps/ENSTDkCl \\
      --group run4=run4_s21,run4_s23 --group run5=run5_s21,run5_s22,run5_s23 --group kong=kong \\
      --out results/maps/ENSTDkCl_summary.json
  python scripts/summarize_external.py --dir out/pianovam --dir out/pianovam_kong \\
      --group run4=run4_s21,run4_s23 --group kong=kong --date-from-stem --out out/pianovam_summary.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = {"frame": ("frame", "f1"), "note": ("note", "onset_f1"), "note_offset": ("note", "onset_offset_f1")}


def load_runs(dirs: list[str]) -> tuple[dict, dict]:
    """{(system, mode): {stem: per-piece dict}} and {stem: tuning estimate}."""
    runs, tuning = {}, {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            if f.name == "tuning_estimates.json":
                tuning.update(json.loads(f.read_text()))
                continue
            j = json.loads(f.read_text())
            if "per_piece" not in j:
                continue
            runs[(j["system"], j["mode"])] = {p["stem"]: p for p in j["per_piece"]}
    return runs, tuning


def score_matrix(runs: dict, members: list[str], mode: str, metric: str, stems: list[str]) -> np.ndarray:
    a, b = METRICS[metric]
    return np.array([[100.0 * runs[(m, mode)][s][a][b] for s in stems] for m in members])


def boot_diff(x: np.ndarray, y: np.ndarray | None = None, n: int = 4000, seed: int = 0) -> dict:
    """Mean of y - x (or of x alone when y is None), resampling the rows of
    each matrix (seeds) and their shared columns (pieces)."""
    rng = np.random.default_rng(seed)
    p = x.shape[1]
    out = np.empty(n)
    for i in range(n):
        cols = rng.integers(0, p, p)
        mx = x[rng.integers(0, x.shape[0], x.shape[0])][:, cols].mean()
        if y is None:
            out[i] = mx
        else:
            out[i] = y[rng.integers(0, y.shape[0], y.shape[0])][:, cols].mean() - mx
    mean = x.mean() if y is None else y.mean() - x.mean()
    lo, hi = np.quantile(out, [0.025, 0.975])
    return {"mean": round(float(mean), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3)}


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True, help="result folder (repeat)")
    ap.add_argument("--group", action="append", required=True, help="NAME=member,member,...")
    ap.add_argument("--baseline", default="none", help="mode the others are compared with")
    ap.add_argument("--date-from-stem", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs, tuning = load_runs(args.dir)
    groups = {}
    for spec in args.group:
        name, members = spec.split("=", 1)
        groups[name] = [m for m in members.split(",") if m]
    modes_of = {g: sorted({mode for (s, mode) in runs if s == ms[0]}) for g, ms in groups.items()}
    for g, ms in groups.items():
        for m in ms:
            missing = [mode for mode in modes_of[g] if (m, mode) not in runs]
            if missing:
                raise SystemExit(f"{m}: no results for modes {missing}")
    stems = sorted(set.intersection(*(set(v) for v in runs.values())))
    print(f"{len(stems)} recordings scored by every system and mode")

    res = {"n_pieces": len(stems), "groups": groups, "scores": {}, "compensation": {}, "between_groups": {}}
    for g, ms in groups.items():
        for mode in modes_of[g]:
            for metric in METRICS:
                m = score_matrix(runs, ms, mode, metric, stems)
                res["scores"][f"{g}|{mode}|{metric}"] = {
                    **boot_diff(m), "seed_sd": round(float(m.mean(1).std(ddof=1)), 3) if len(ms) > 1 else None}
                if mode != args.baseline and args.baseline in modes_of[g]:
                    base = score_matrix(runs, ms, args.baseline, metric, stems)
                    # same models in both modes: resample seeds jointly (paired by seed and piece)
                    res["compensation"][f"{g}|{mode}-{args.baseline}|{metric}"] = boot_diff(m - base)
    names = list(groups)
    for i, g1 in enumerate(names):
        for g2 in names[i + 1:]:
            if args.baseline in modes_of[g1] and args.baseline in modes_of[g2]:
                for metric in METRICS:
                    a = score_matrix(runs, groups[g1], args.baseline, metric, stems)
                    b = score_matrix(runs, groups[g2], args.baseline, metric, stems)
                    res["between_groups"][f"{g2}-{g1}|{args.baseline}|{metric}"] = boot_diff(a, b)

    t = np.array([tuning[s] for s in stems if s in tuning])
    if len(t):
        res["tuning"] = {"n": int(len(t)), "median": float(np.median(t)), "q1": float(np.percentile(t, 25)),
                         "q3": float(np.percentile(t, 75)), "min": float(t.min()), "max": float(t.max()),
                         "share_abs_ge_10": float(np.mean(np.abs(t) >= 10)),
                         "share_abs_ge_15": float(np.mean(np.abs(t) >= 15))}
    if args.date_from_stem:
        dated = [(re.match(r"(\d{4})-(\d{2})-(\d{2})", s), tuning.get(s)) for s in stems]
        dated = [(m.group(0), v) for m, v in dated if m and v is not None]
        if len(dated) > 2:
            ords = np.array([np.datetime64(d).astype(int) for d, _ in dated])
            vals = np.array([v for _, v in dated])
            by_month = defaultdict(list)
            for d, v in dated:
                by_month[d[:7]].append(v)
            res["tuning_by_date"] = {
                "spearman_date_vs_tuning": round(spearman(ords, vals), 3),
                "first": dated[0][0] if dated else None, "last": max(d for d, _ in dated),
                "median_by_month": {k: float(np.median(v)) for k, v in sorted(by_month.items())},
                "n_by_month": {k: len(v) for k, v in sorted(by_month.items())}}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    for k, v in res["compensation"].items():
        print(f"{k:40s} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    for k, v in res["between_groups"].items():
        print(f"{k:40s} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    if "tuning" in res:
        print("tuning:", res["tuning"])
    if "tuning_by_date" in res:
        print("tuning by date:", res["tuning_by_date"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
