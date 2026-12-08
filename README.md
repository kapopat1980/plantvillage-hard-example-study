# Which Leaf Images Are Hard? Example difficulty, error consistency and pruning transfer on a duplicate-aware PlantVillage benchmark

Code, splits, per-image difficulty scores and all result tables for the paper of the same title
(*manuscript in preparation*; link/DOI to be added).

On PlantVillage, modern networks exceed 99% accuracy, so accuracy gaps are small and say little about which images are
hard, whether different architectures fail on the same images, or how much of a small gain is run-to-run noise. This
study builds a **duplicate-aware, class-stratified benchmark** and analyses four architectures (MobileNetV3-Large,
ResNet-50, ConvNeXt-Tiny, ViT-S/16; 3 seeds each; 128 px; ImageNet-pretrained) in five ways:

1. **RQ1** agreement of per-image difficulty (forgetting events, AUM, EL2N, loss, entropy) across architectures and seeds
2. **RQ2** what the consistently hard images are (classes, crops, duplicates, label-error candidates)
3. **RQ3** error consistency (Cohen's-kappa of errors), ensembles and CKA representation similarity
4. **RQ4** seed and split variance versus differences between architectures
5. **RQ5** transfer of difficulty scores between architectures for class-balanced data pruning (60 pruning runs)

## Results at a glance (test set of split 0: 10,890 images; mean ± SD over 3 seeds)

| Model | Accuracy (%) | Macro-F1 (%) | ECE (%) | Params (M) | GMACs |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3-Large | 99.49 ± 0.12 | 99.35 ± 0.18 | 0.25 ± 0.08 | 4.25 | 0.072 |
| ResNet-50 | 99.47 ± 0.09 | 99.27 ± 0.15 | 0.22 ± 0.04 | 23.59 | 1.335 |
| ConvNeXt-Tiny | 99.72 ± 0.04 | 99.59 ± 0.03 | 0.19 ± 0.03 | 27.85 | 1.455 |
| ViT-S/16 | 99.79 ± 0.03 | 99.73 ± 0.04 | 0.10 ± 0.02 | 21.63 | 1.438 |

* AUM difficulty ranks agree across architectures (Spearman 0.75 across vs 0.85 within; Kendall's W = 0.79); forgetting counts do not (W = 0.06).
* 1,091 training images (2.9%) are consistently hard; 93% are corn, tomato or potato; 74% of the Corn gray leaf spot training images are in this set; one image was misclassified by all 12 models (a label-error candidate, **not** a confirmed error).
* Error consistency (kappa) is lower across architectures (0.32) than across seeds (0.49).
* Seed/split standard deviations (0.05–0.12 points) are as large as the MobileNetV3-vs-ResNet-50 gap; 3 of 12 identically configured seed pairs differ significantly (McNemar).
* Keeping the hardest images (class-balanced) beats random pruning in all 48 paired comparisons; scores from ConvNeXt-Tiny work about as well as a model's own (mean self-minus-cross gap +0.08 points).

The full discussion, limitations and statistics are in the paper. See [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) for the file behind every table and figure.

## Repository layout

```
src/pv_pipeline.py        the whole pipeline (prep, dedup, splits, training, analysis, pruning, report); resumable
notebooks/                Kaggle notebooks: 01 Day 1 (train + analyse), 02 Day 2 (pruning transfer); self-contained
scripts/                  collect_results.py, make_figures.py, build_notebooks.py
tests/                    CPU tests that the released splits reproduce exactly and satisfy the properties in the paper
results/
  splits/                 image_index.csv.gz (file, class, crop, duplicate cluster, split 0/1/2), split*.npy, per-class counts
  environment/            env.json, dataset/dedup statistics, class list
  analysis_main/          difficulty agreement, consistent-hard images, error consistency, ensembles, CKA, per-class/crop, tests
  analysis_variance/      seed/split variance study
  prune_report/           pruning transfer tables, tests against random, selection overlap
  runs/<run_id>/          per-run done.json (config + all metrics), history.csv, per_class.csv, confusion.npy (76 runs)
  scores/                 per-image difficulty scores (AUM, forgetting, EL2N, loss, entropy) for the 12 full-data runs
  figures/                the figures used in the paper (numbers printed in the cells)
docs/                     REPRODUCE.md, RESULTS_MAP.md, PITFALLS.md
data/README.md            where to get the images (not redistributed)
```

Run IDs: `<model>_s<seed>_sp<split>` for full-data runs (`mbv3`, `r50`, `cnxt`, `vits`), and
`pr_<target>_<method>_<source>_<keep>_f<percent>_s<seed>` for pruning runs.

## Quick checks (no GPU, no images needed)

```bash
pip install -r requirements.txt
python tests/test_reproduce_splits.py      # or: python -m pytest -q
```

The tests regenerate all three splits from the released duplicate clusters and verify the properties reported in the
paper (sizes, about 20% of every class in test, no cluster spanning two partitions, alignment of the released scores).

## Reproducing the experiments

Details in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In short:

* **Kaggle (what was used):** run `notebooks/01_day1_train_and_analyze.ipynb` (about 2.5 h on a T4) and then
  `notebooks/02_day2_pruning_transfer.ipynb` (about 4 h) with Internet on (pretrained weights are downloaded).
* **Local GPU:**
  ```bash
  python src/pv_pipeline.py day1 --work ./pv_out --data /path/to/plantvillage/color
  python src/pv_pipeline.py day2 --work ./pv_out --data /path/to/plantvillage/color
  ```

GPU kernels are not bit-wise deterministic, so a rerun will give slightly different numbers than those in `results/`;
the paper reports the saved results.

## Important notes

* **Split rule.** Oversized duplicate clusters are always assigned to training so that one chained cluster cannot
  distort the test set. An earlier first-fit rule put a 3,483-image Soybean cluster entirely into the test set (29% of
  it); that version was discarded. See [`docs/PITFALLS.md`](docs/PITFALLS.md).
* **Pretrained checkpoints** are the `timm` defaults for each architecture and may differ in pretraining data; read the
  exact tag from the model's `pretrained_cfg` when reporting.
* **Label errors.** Hard images are not label errors; no label-error claim is made without expert review.

## Citation

Please cite the paper (once published) and this repository; see [`CITATION.cff`](CITATION.cff).
Software versions of the reported runs: PyTorch 2.11.0 (CUDA 13.0 build), timm 1.0.30, Tesla T4 (`results/environment/env.json`).

## Licence

Code and documentation: MIT (see `LICENSE`). The PlantVillage images are not included; follow the licence of the
source you download them from.
