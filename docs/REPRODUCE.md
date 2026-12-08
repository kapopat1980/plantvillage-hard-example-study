# Reproducing the experiments

## Requirements
* One GPU with about 16 GB memory (the study used a Kaggle Tesla T4) and Internet for the pretrained weights (timm / Hugging Face).
* Python 3.10+, `pip install -r requirements.txt`.
* The PlantVillage colour images (see `../data/README.md`).

## Kaggle (used for the paper)
1. New notebook, accelerator **GPU T4 x1**, Internet **on**, add the PlantVillage dataset as input.
2. Import `notebooks/01_day1_train_and_analyze.ipynb` and *Save & Run All (Commit)*. About 2.5 h. Optional smoke test: set `SMOKE_TEST = True` first (about 5 min).
3. New notebook for Day 2: import `notebooks/02_day2_pruning_transfer.ipynb`, add the PlantVillage dataset **and** the Day 1 notebook output as inputs, commit. About 4 h.
4. If a run stops (time limit or crash), attach that notebook's previous output as an extra input and run again: finished runs are skipped and the interrupted run resumes from its last epoch checkpoint.

The 128 px image cache (about 2.7 GB) is kept in temporary storage and rebuilt from the dataset when needed, so saved outputs stay small (about 100 MB).

## Command line
```bash
python src/pv_pipeline.py pilot --work ./pv_out --data /path/to/color      # speed check, about 3 min
python src/pv_pipeline.py day1  --work ./pv_out --data /path/to/color      # prep -> train -> analysis -> variance study
python src/pv_pipeline.py day2  --work ./pv_out --data /path/to/color      # pruning grid -> second seed -> report
```
Single stages: `prep`, `train_main`, `analyze_main`, `train_var`, `analyze_var`, `prune`, `prune_seed2`, `report`.
Useful options: `--hours` (clean stop after this many hours, default 11), `--restore <folder or auto>`, `--epochs`, `--models`, `--seeds`, `--scratch` (no pretrained weights), `--save-weights`, `--targets`, `--cross`, `--fracs`.

## Stages, in the order they run
| Stage | What it does | Main outputs |
| --- | --- | --- |
| prep | 128 px cache, dihedral-invariant pHash duplicate clusters (Hamming <= 6), class-stratified cluster-aware splits | `cache/`, `splits/` |
| train_main | 4 architectures x 3 seeds, per-image logging of correctness, margin, loss, EL2N, entropy | `runs/<id>/` |
| analyze_main | difficulty agreement, consistently hard images, error consistency, ensembles, CKA, per-class/crop, McNemar tests | `analysis_main/` |
| train_var / analyze_var | two extra splits for MobileNetV3 and ResNet-50; seed vs split variance | `analysis_variance/` |
| prune / prune_seed2 | class-balanced pruning (30/50/70% kept; AUM, forgetting, EL2N, random; self vs cross scores); second seed on selected cells | `runs/pr_*` |
| report | pruning tables, tests against random, selection overlap, figures | `prune_report/` |

## Packaging and figures
* `scripts/collect_results.py` packs only the paper-relevant files of a run into a small zip.
* `scripts/make_figures.py` redraws the heatmaps and confusion matrices with numbers in the cells from saved results.
* `scripts/build_notebooks.py` regenerates the two notebooks from `src/pv_pipeline.py`.
