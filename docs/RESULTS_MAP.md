# Where each table and figure of the paper comes from

Paths are relative to `results/`.

| Paper item | Content | Files |
| --- | --- | --- |
| Table 1 | split sizes, duplicate-cluster shares | `splits/split*_per_class.csv`, `splits/image_index.csv.gz`, `environment/dedup_stats.json`, `environment/dedup_top_clusters.csv` |
| Table 2 | single-model performance | `analysis_main/arch_summary.csv`, `analysis_main/runs_summary.csv`, `runs/*/done.json` |
| Table 3 | agreement of difficulty scores | `analysis_main/difficulty_agreement_summary.csv`, `topk_jaccard_summary.csv`, `difficulty_spearman_*_by_arch.csv` |
| Table 4 | consistently hard images by class and crop | `analysis_main/consistent_hard_by_class.csv`, `consistent_hard_by_crop.csv`, `consistent_hard_summary.json`, `consistent_hard_images.csv` |
| Table 5 | error consistency (kappa) with CIs | `analysis_main/error_kappa_ci_all_test.csv`, `error_kappa_ci_tomato_only.csv`, `error_P_rowwrong_given_colwrong_by_arch.csv`, `error_same_wrong_class_rate_by_arch.csv` |
| Text 4.5 | ensembles, CKA, architecture tests | `analysis_main/ensembles.csv`, `cka_by_arch.csv`, `arch_pair_tests.csv` |
| Table 6 | seed and split variance | `analysis_variance/noise_summary.csv`, `variance_runs.csv`, `spurious_gap_probability.csv`, `rank_flip_table.csv`, `same_arch_seed_pairs.csv` |
| Table 7 | pruning transfer | `prune_report/prune_summary.csv`, `prune_all_runs.csv`, `transfer_gap.csv`, `selection_overlap.csv`, `prune_vs_random_tests.csv`, `prune_seed2_selection.json` |
| Figure 1 | Spearman of AUM hardness between runs | `figures/fig_spearman_aum.png` |
| Figure 2 | 30 hardest training images | `figures/fig_hardest_images.jpg` |
| Figures 3-4 | pooled and tomato confusion matrices | `figures/fig_confusion_pooled.png`, `fig_confusion_tomato.png` (from `analysis_main/confusion_pooled.npy`) |
| Figures 5-6 | error consistency; CKA | `figures/fig_error_kappa.png`, `figures/fig_cka.png` |
| Figures 7-8 | pruning transfer curves | `figures/fig_pruning_mbv3.png`, `figures/fig_pruning_r50.png` |

Per-image difficulty scores for the 12 full-data runs are in `scores/` (`train_idx` indexes `splits/image_index.csv.gz`).
Each `scores/<run>.scores.npz` holds `aum`, `forget`, `el2n`, `loss`, `entropy` (higher = harder, AUM already sign-flipped).
