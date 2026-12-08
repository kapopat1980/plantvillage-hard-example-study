#!/usr/bin/env python
"""Regenerate the two self-contained Kaggle notebooks from src/pv_pipeline.py (the code is embedded in a %%writefile cell).
Usage: python scripts/build_notebooks.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
code = (ROOT / "src" / "pv_pipeline.py").read_text()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def cc(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}


META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
SETUP = cc('''!nvidia-smi -L
try:
    import timm
except ImportError:
    !pip -q install timm
    import timm
print("timm", timm.__version__)''')
SIZE = cc('''# size of what will be saved as notebook output (a few hundred MB at most)
!du -sh /kaggle/working/pv_out 2>/dev/null; du -sh /kaggle/working/pv_out/* 2>/dev/null''')

day1 = [md("""# PlantVillage study - DAY 1 (train, analyse, variance study)
Prep + duplicate clusters + class-stratified splits -> 12 main runs (4 backbones x 3 seeds) -> analysis -> variance study.

Settings: GPU **T4 x1**, Internet **ON**, PlantVillage (colour) dataset attached. Run with *Save Version -> Save & Run All (Commit)*.
Expected time about 2.5 h; the saved output is roughly 100-200 MB (the image cache lives in temporary storage).
If it stops early: attach this notebook's previous output as an input and run again (it resumes automatically)."""),
        SETUP, cc("%%writefile pv_pipeline.py\n" + code),
        cc('''# ---- Day 1 run: executes immediately ----
SMOKE_TEST = False     # True = tiny 2-epoch test into /kaggle/working/pv_smoke (about 5 min), then set back to False
HOURS = 11.0

import importlib, pv_pipeline
importlib.reload(pv_pipeline)
from pv_pipeline import main

args = ["day1", "--hours", str(HOURS), "--epochs", "15", "--restore", "auto"]
if SMOKE_TEST:
    args = ["day1", "--hours", "1", "--epochs", "2", "--restore", "auto", "--work", "/kaggle/working/pv_smoke",
            "--models", "mbv3,r50", "--seeds", "0,1", "--max-per-class", "60"]
main(args)'''),
        md("## Quick look at Day-1 results"),
        cc('''import os, json, pandas as pd
W = "/kaggle/working/pv_smoke" if SMOKE_TEST else "/kaggle/working/pv_out"
def show(rel, n=40):
    p = os.path.join(W, rel)
    if os.path.exists(p):
        print("\\n==", rel); display(pd.read_csv(p).head(n))
for f in ["cache/dedup_stats.json", "cache/prep_done.json", "splits/split_rule.json"]:
    p = os.path.join(W, f); print(f, "->", open(p).read() if os.path.exists(p) else "not yet")
show("cache/dedup_top_clusters.csv"); show("splits/split0_per_class.csv", 40)
show("analysis_main/arch_summary.csv"); show("analysis_main/difficulty_agreement_summary.csv")
show("analysis_main/error_kappa_by_arch.csv"); show("analysis_main/ensembles.csv"); show("analysis_variance/noise_summary.csv")'''),
        SIZE]

day2 = [md("""# PlantVillage study - DAY 2 (pruning transfer and report)
Create this as a **new notebook**, GPU **T4 x1**, Internet **ON**, and add two inputs:
1. the **PlantVillage dataset** (same one as Day 1; the image cache is rebuilt from it, about 10 min), and
2. the **Day-1 notebook output** (only the corrected-split version).
Then *Save Version -> Save & Run All (Commit)*. Expected time about 4 h. If it stops early, attach this notebook's previous output as an extra input and run again."""),
        SETUP, cc("%%writefile pv_pipeline.py\n" + code),
        cc('''# ---- guard: inputs must be right BEFORE spending GPU time ----
import os, json, importlib, pv_pipeline
importlib.reload(pv_pipeline)
from pathlib import Path
src = pv_pipeline.find_restore_dir()
if src is None:
    raise SystemExit("Day-1 output not found under /kaggle/input. Use + Add Input -> Notebooks/Your Work -> Day-1 notebook.")
rule_f = Path(src) / "splits" / "split_rule.json"
rule = json.load(open(rule_f))["rule"] if rule_f.exists() else "first_fit (discarded version)"
print("Day-1 output found at:", src, "| split rule:", rule)
if rule != "big_to_train":
    raise SystemExit("This Day-1 output uses the discarded first-fit splits. Attach the corrected Day-1 output instead.")
missing = [r for r in ["mbv3_s0_sp0", "r50_s0_sp0", "cnxt_s0_sp0"]
           if not ((Path(src) / "runs" / r / "done.json").exists() and (Path(src) / "runs" / r / "scores.npz").exists())]
if missing:
    raise SystemExit(f"Day-1 is incomplete, missing runs: {missing}. Re-run Day 1 (it resumes) before Day 2.")
try:
    print("PlantVillage dataset found at:", pv_pipeline.discover_dataset(None))
except Exception as e:
    raise SystemExit("PlantVillage dataset not attached (needed to rebuild the image cache). " + str(e)[:120])
print("Inputs OK")'''),
        cc('''# ---- Day 2 run: executes immediately ----
HOURS  = 11.0
TARGETS = "mbv3,r50"     # models trained on pruned data
CROSS   = "cnxt"         # source of 'cross' difficulty scores
FRACS   = "0.5,0.3,0.7"  # fractions of training data kept; order = priority if time runs out

from pv_pipeline import main
main(["day2", "--hours", str(HOURS), "--restore", "auto", "--targets", TARGETS, "--cross", CROSS, "--fracs", FRACS])'''),
        md("## Results"),
        cc('''import os, pandas as pd
W = "/kaggle/working/pv_out"
def show(rel, n=40):
    p = os.path.join(W, rel)
    if os.path.exists(p):
        print("\\n==", rel); display(pd.read_csv(p).head(n))
show("prune_report/prune_summary.csv"); show("prune_report/transfer_gap.csv")
show("prune_report/selection_overlap.csv"); show("prune_report/prune_vs_random_tests.csv")
from IPython.display import Image, display as d2
for t in ["mbv3", "r50"]:
    f = os.path.join(W, f"prune_report/fig_pruning_{t}.png")
    if os.path.exists(f): d2(Image(f))'''),
        SIZE]

out = ROOT / "notebooks"
out.mkdir(exist_ok=True)
for name, cells in (("01_day1_train_and_analyze.ipynb", day1), ("02_day2_pruning_transfer.ipynb", day2)):
    json.dump({"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}, open(out / name, "w"), indent=1)
    print("wrote", out / name)
