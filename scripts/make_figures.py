#!/usr/bin/env python
"""
Draw publication figures WITH numbers in the cells, from the saved analysis files (no GPU, no retraining).

Usage:
    python make_figures.py --day1 "<folder containing pv_out of Day 1>" --out figures

Reads   pv_out/analysis_main/*.csv, confusion_pooled.npy, tomato_confusion_pooled.csv, pv_out/cache/classes.json
Writes  fig_spearman_aum.png, fig_error_kappa.png, fig_cka.png          (12 x 12 run-by-run heatmaps, values printed)
        fig_confusion_pooled.png   (38 x 38: error counts pooled over the 12 runs, per-class recall on the diagonal)
        fig_confusion_tomato.png   (10 x 10 tomato classes, all counts printed)
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_root(p):
    p = Path(p)
    for c in [p, p / "pv_out"] + list(p.glob("*/pv_out")) + list(p.glob("*/*/pv_out")):
        if (c / "analysis_main").is_dir():
            return c
    sys.exit(f"no pv_out/analysis_main under {p}")


def pretty(name):
    crop, _, dis = name.partition("___")
    crop = re.sub(r"\(.*?\)|,_bell|_\(including_sour\)", "", crop).strip("_ ,")
    dis = dis.replace("_", " ").replace("(", "").replace(")", "")
    dis = dis.replace("Cercospora leaf spot Gray leaf spot", "Gray leaf spot").replace("Spider mites Two-spotted spider mite", "Spider mites")
    dis = dis.replace("Haunglongbing Citrus greening", "Citrus greening").replace("Tomato Yellow Leaf Curl Virus", "Yellow leaf curl")
    dis = dis.replace("Tomato mosaic virus", "Mosaic virus").replace("Esca Black Measles", "Esca").replace("Leaf blight Isariopsis Leaf Spot", "Leaf blight")
    return f"{crop.replace('_', ' ')}: {dis}"


def annotated_heatmap(M, labels, title, path, vmin=0.0, vmax=1.0, fmt="{:.2f}", cmap="viridis", fs=6.5):
    M = np.asarray(M, dtype=float)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.62 * n + 2.2, 0.58 * n + 1.6))
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    thr = vmin + 0.55 * (vmax - vmin)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fs,
                    color="white" if M[i, j] < thr else "black")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def confusion_pooled(cm, classes, path):
    n = len(classes)
    labels = [pretty(c) for c in classes]
    off = cm.astype(float).copy(); np.fill_diagonal(off, np.nan)
    recall = np.diag(cm) / cm.sum(1)
    fig, ax = plt.subplots(figsize=(15, 13.5))
    show = np.ma.masked_invalid(off)
    cmap = plt.get_cmap("Reds").copy(); cmap.set_bad("#e8e8e8")
    im = ax.imshow(show, cmap=cmap, vmin=0, vmax=np.nanmax(off))
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, f"{100 * recall[i]:.1f}", ha="center", va="center", fontsize=5.5, color="#333333")
            elif cm[i, j] > 0:
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 * np.nanmax(off) else "black")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7.5); ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Predicted class", fontsize=10); ax.set_ylabel("True class", fontsize=10)
    ax.set_title("Confusion matrix pooled over the 12 runs: error counts off the diagonal, per-class recall (%) on the diagonal", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="errors (count)")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def confusion_tomato(df, path):
    labs = [pretty(c).replace("Tomato: ", "") for c in df.index]
    M = df.values.astype(float)
    rown = M / M.sum(1, keepdims=True)
    n = len(labs)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=8, color="white" if rown[i, j] > 0.5 else "black")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=9); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title("Tomato classes, confusion counts pooled over the 12 runs (colour = row-normalised)", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day1", required=True)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    root = find_root(a.day1)
    A = root / "analysis_main"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for csv, name, title in [("difficulty_spearman_aum.csv", "fig_spearman_aum.png", "Spearman correlation of AUM hardness between runs"),
                             ("error_kappa.csv", "fig_error_kappa.png", "Error consistency (kappa) on the test set between runs"),
                             ("cka_penultimate.csv", "fig_cka.png", "Linear CKA of penultimate features between runs")]:
        d = pd.read_csv(A / csv, index_col=0)
        annotated_heatmap(d.values, list(d.index), title, out / name, vmin=0.0, vmax=1.0)
    classes = json.load(open(root / "cache" / "classes.json"))
    cm = np.load(A / "confusion_pooled.npy")
    confusion_pooled(cm, classes, out / "fig_confusion_pooled.png")
    confusion_tomato(pd.read_csv(A / "tomato_confusion_pooled.csv", index_col=0), out / "fig_confusion_tomato.png")
    print("wrote", sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()
