# Results

Summary tables of the experiment reported in the paper (protocol
`ARRAY_R3_FINAL18_NATIVE_MATCHEDK_AUDITED_V2_20261114`). Scores are fractions in [0, 1]
(the paper shows macro-F1, balanced accuracy and micro-AP in percent). `native` is the
native-budget arm; `matched` is the matched-*k* arm with `requested_k` encoded columns.

## Raw files

The task-level scores (one row per task, 14,040 rows) and the saved feature subsets (one
record per selector run, 1,170 records) are not included. They are written by
`python final_runner.py --export` after a full run and can be provided on request.

## aggregates/

`AGGREGATES_COMPLETE_5FOLD_ONLY.csv`: mean and SD over the five outer folds for each
(dataset, method, arm, *k*, classifier). Only groups with all five folds completed are used
in the statistics (`status = COMPLETE_5_OF_5`).

## statistics/  (`scripts/compute_statistics.py`)

* `DATASET_LEVEL_VALUES.csv`: dataset-level score = mean of the KNN, SVM and RF 5-fold means,
  rounded to 12 decimals. Panels: `native`, `matched_primary` (primary *k* of each dataset),
  and `matched_k=<k>`.
* `AVERAGE_RANKS.csv`: average ranks (1 = best) on complete 13-method panels.
* `FRIEDMAN_NEMENYI.csv`: Friedman test and Nemenyi critical difference (alpha = 0.05).
* `PAIRED_WILCOXON_HOLM.csv`: two-sided Wilcoxon signed-rank tests of CS-FJMI-DRV against
  each baseline with Holm-adjusted p-values; Cliff's delta is descriptive only.

## fold_level/  (`scripts/compute_fold_sd.py`)

* `NATIVE_<metric>_mean_18x13.csv`, `NATIVE_<metric>_sd_18x13.csv`: mean and sample SD
  (ddof = 1) over the five outer folds of the per-fold score averaged over KNN, SVM and RF
  (native-budget tables of the paper).
* `FOLD_LEVEL_ALL_CELLS.csv`: the same for all native and matched-*k* cells, including the
  five per-fold values.

## quality/

* `STABILITY_KI_MPO_JACCARD_ALL_ARMS.csv`: mean pairwise overlap (MPO), mean pairwise
  Jaccard and Kuncheva index (KI) across the five outer folds. `KI_status`:
  `VALID_EQUAL_K`, `DESCRIPTIVE_VARIABLE_K` (subset size differs between folds) or
  `NOT_COMPARABLE_DIFFERENT_FEATURE_UNIVERSE`.
* `NATIVE_KUNCHEVA_INDEX_18x13.csv`, `NATIVE_MPO_18x13.csv`, `NATIVE_FOLD_JACCARD_18x13.csv`:
  native-arm tables. In the KI table, `*` marks `DESCRIPTIVE_VARIABLE_K` and `NA_*` marks an
  undefined or non-comparable value.
* `CFS_STYLE_MERIT_ALL_ARMS.csv`, `NATIVE_CFS_MERIT_18x13.csv`,
  `NATIVE_CFS_MERIT_LONG_mean_sd.csv`: CFS-style merit,
  k * mean(MI feature-class) / sqrt(k + k(k-1) * mean signed Pearson r), computed on the outer
  training data only. Descriptive; it grows with subset size.
* `CSFJMIDRV_CLASS_SUBSET_JACCARD_18.csv`: Jaccard overlap between the class-specific
  subsets of CS-FJMI-DRV (native arm).
* `NATIVE_RUNTIME_18x13_long.csv`: mean selection, classifier and component-summed pipeline
  time per outer fold (seconds), native arm. A small number of tasks were executed more than
  once; their scores and subsets are identical, while their run times differ slightly. This
  table contains the run times reported in the paper.

## ablation/  (`ablation/`)

* `dataset_level_values.csv`: dataset-level scores of every ablation variant.
* `summary_per_variant.csv`, `friedman_per_factor.csv`, `wtl_wilcoxon_holm_vs_REF.csv`:
  means, Friedman tests and win/tie/loss with Wilcoxon-Holm tests against the default
  configuration (`REF`) within each factor (A1 update rule, A2 t-norm, A3 stopping rule,
  A4 gamma).
* `approximation_per_fold.csv`, `approximation_per_dataset.csv`: agreement between
  first-feature relevance scores from representative vectors and from full pairwise
  relations (Spearman correlation, top-10/top-20 overlap, run time). Training folds with
  more than 2,000 samples are skipped.
