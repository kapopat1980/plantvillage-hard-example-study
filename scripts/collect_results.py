#!/usr/bin/env python
"""
Pack ONLY the files needed for writing the paper into one small zip (a few MB instead of ~75 MB each).

Works on Kaggle (attach the Day-1 and Day-2 notebook outputs as inputs, or run in the same session) and locally.

Usage:
    python collect_results.py --day1 <folder pv_out of Day 1> --day2 <folder pv_out of Day 2> --out results_for_paper.zip
    # either folder may be given as a parent folder: the script searches for the pv_out inside it
    # --day1 or --day2 alone also works.

Included : analysis_main/, analysis_variance/, prune_report/ (tables, json, figures), split / dedup statistics,
           index.csv, classes.json, env.json, and every run's done.json + history.csv
Excluded : image cache, predictions (.npz), per-image scores, checkpoints, weights, anything else large
"""
import argparse, os, sys, zipfile
from pathlib import Path

DIRS = ["analysis_main", "analysis_variance", "prune_report"]
TOP_FILES = ["env.json", "pilot_speed.csv", "prune_seed2_selection.json"]
CACHE_FILES = ["prep_done.json", "classes.json", "dedup_stats.json", "dedup_top_clusters.csv", "index.csv"]
SPLIT_GLOBS = ["split_rule.json", "split*_per_class.csv"]
RUN_FILES = ["done.json", "history.csv"]
MAX_MB = 8          # safety: skip any single file larger than this


def find_root(p):
    p = Path(p)
    if not p.exists():
        sys.exit(f"not found: {p}")
    for cand in [p, p / "pv_out"] + [d for d in p.glob("*/pv_out")] + [d for d in p.glob("*/*/pv_out")]:
        if (cand / "runs").is_dir() or (cand / "cache").is_dir():
            return cand
    sys.exit(f"no pv_out folder (with runs/ or cache/) found under {p}")


def wanted(root):
    out = []
    for d in DIRS:
        out += [f for f in (root / d).rglob("*") if f.is_file()] if (root / d).is_dir() else []
    out += [root / f for f in TOP_FILES if (root / f).is_file()]
    out += [root / "cache" / f for f in CACHE_FILES if (root / "cache" / f).is_file()]
    for g in SPLIT_GLOBS:
        out += list((root / "splits").glob(g)) if (root / "splits").is_dir() else []
    if (root / "runs").is_dir():
        for r in sorted((root / "runs").iterdir()):
            out += [r / f for f in RUN_FILES if (r / f).is_file()]
    return [f for f in out if f.stat().st_size <= MAX_MB * 1e6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day1")
    ap.add_argument("--day2")
    ap.add_argument("--out", default="results_for_paper.zip")
    a = ap.parse_args()
    if not (a.day1 or a.day2):
        sys.exit("give --day1 and/or --day2")
    n = total = 0
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for tag, path in (("day1", a.day1), ("day2", a.day2)):
            if not path:
                continue
            root = find_root(path)
            files = wanted(root)
            print(f"{tag}: {root}  ->  {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB before compression")
            for f in files:
                z.write(f, f"{tag}/{f.relative_to(root)}")
                n += 1
                total += f.stat().st_size
    print(f"wrote {a.out}: {n} files, {os.path.getsize(a.out) / 1e6:.1f} MB (zip)")


if __name__ == "__main__":
    main()
