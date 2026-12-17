# CS-FJMI-DRV

Code, data and results for the paper

> Krisyesika, Joko Lianto Buliali, Ahmad Saikhu.
> **Class-Specific Fuzzy Joint Mutual Information with Dynamic Representative Vectors for Scalable Feature Selection.**
> *Array* (Elsevier), under review.

CS-FJMI-DRV is a class-specific feature selection method for continuous and mixed data.
Under a one-vs-rest decomposition, class-conditional Mini-Batch *k*-Means produces positive
and negative representative vectors for each class. Fuzzy relations are computed between
samples and representatives (an *N* x *K_c* matrix) instead of between all pairs of
samples (*N* x *N*). Candidate features are scored with fuzzy joint mutual information using
the minimum t-norm, the accumulated representative matrix is updated as a running average,
and the class subsets are merged by union.

This repository contains everything needed to reproduce the experiments of the paper:
the implementation of CS-FJMI-DRV and of the 12 baseline methods, the frozen experimental
protocol, the 18 benchmark datasets, the outer cross-validation splits, the summary tables
of results, and the scripts that produce them.

## Repository structure

```
CS-FJMI-DRV/
|-- methods/                    feature selection methods
|   |-- csfjmi_drv.py           CS-FJMI-DRV (proposed method)
|   |-- legacy_selectors.py     CMIM, FH, FJMI, FJMI-IV, FJMI-UR, JMI, MIFS, MIM, mRMR
|   |-- csfitfs.py              CSFITFS (Ma et al., 2024)
|   |-- csmrmrmc.py             CSMRmRMC (Ma & Ju, 2025)
|   `-- csrrwfs.py              CSRRWFS (Ma & Lu, 2024)
|-- arraybench/                 selector adapters and the class-wise exact-k adapter
|-- corrected_fjmiur.py         multiclass instance-selection step of FJMI-UR
|-- final_data.py               dataset loading and rare-class pruning
|-- final_preprocessing.py      outer-train imputation, one-hot encoding, scaling, variance filter
|-- final_runner.py             experiment controller (all methods, datasets, folds, classifiers)
|-- final_analysis.py           stability, CFS-style merit and statistical tests
|-- final_verify.py             read-only verification of the run checkpoints
|-- test_final_protocol.py      unit tests (protocol, folds, leakage safeguards)
|-- FINAL_PROTOCOL.json         frozen experimental protocol (seed, folds, k budgets, settings)
|-- SOURCE_MANIFEST_SHA256.json SHA-256 of protocol, code and data, checked before every run
|-- requirements.txt            pinned Python packages
|-- environment.yml             conda environment (Python 3.13.5)
|-- dataset/                    the 18 benchmark datasets (see dataset/README.md)
|-- splits/                     outer 5-fold splits, one JSON file per dataset
|-- scripts/                    scripts that rebuild the result tables
|-- ablation/                   ablation study and approximation-quality study
`-- results/                    all results reported in the paper (see results/README.md)
```

## Installation

The experiments were run with Python 3.13.5 and the exact package versions in
`requirements.txt`. `final_runner.py` checks these versions and stops if they differ.

With conda:

```bash
conda env create -f environment.yml
conda activate cs-fjmi-drv
```

With venv (Python 3.13.5 must be installed):

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick check

Run all commands from the repository root.

```bash
python -m unittest test_final_protocol -v     # unit tests
python final_runner.py --preflight            # loads all 18 datasets and checks every outer fold
python final_runner.py --smoke                # one fold, KNN only, all 13 methods (test namespace)
```

`--preflight` writes `outputs/<protocol_id>/PREFLIGHT.json`. Its fold hashes are identical
to the `fold_hash` values in `splits/`.

## Reproducing the full benchmark

```bash
python final_runner.py --run-all     # 18 datasets x 13 methods x 5 folds, native + 3 matched-k budgets
python final_runner.py --export      # task-level and aggregated CSV files
python final_verify.py               # read-only check of all completed tasks
python final_analysis.py --quality-all
python final_analysis.py --summarize
```

The run evaluates 1,170 selector runs (18 x 13 x 5) and up to 14,040 classifier tasks
(native budget plus three predeclared matched-*k* budgets, three classifiers). Each selector
run is executed in a separate process, checkpointed, and resumed automatically after an
interruption. The full run is computationally long; the pairwise fuzzy methods on the
largest datasets dominate the run time. Outputs are written to
`outputs/ARRAY_R3_FINAL18_NATIVE_MATCHEDK_AUDITED_V2_20261114/`.

A single unit can be run directly, for example:

```bash
python final_runner.py --worker Heart CS-FJMI-DRV 1
```

### Agreement with the reported results

The reported results were computed on Windows (64-bit) with the package versions above.
The outer folds and the preprocessing are deterministic: a rerun on Linux gave the same
hashes for all 90 outer folds. In the same rerun, the smoke test reproduced 65 of 66 saved
feature subsets exactly. Classifier scores can differ slightly between operating systems
and numerical libraries, mainly through tied scores in the inner grid search. The saved
summary tables in `results/` are the ones reported in the paper.

## Reproducing the tables from the saved results

The summary tables of the run used in the paper are stored in `results/`. The statistics
script below recomputes the ranks and tests from the aggregated scores without rerunning any
selector or classifier. Its output is identical to the corresponding files in `results/`.

```bash
# Friedman, Nemenyi, Wilcoxon-Holm and average ranks
python scripts/compute_statistics.py results/aggregates/AGGREGATES_COMPLETE_5FOLD_ONLY.csv FINAL_PROTOCOL.json results/statistics
```

The task-level scores (14,040 rows) and the saved feature subsets (1,170 selector runs) are
not included in this repository. They are written by `python final_runner.py --export` after
a full run. Three scripts read them and are provided for completeness:
`scripts/compute_fold_sd.py` (mean and SD over the five outer folds),
`scripts/compute_subset_quality.py` (stability and CFS-style merit of the selected subsets)
and `scripts/compute_class_jaccard.py` (overlap between the class-specific subsets). Their
outputs are the files in `results/fold_level/` and `results/quality/`. The raw files can be
provided on request.

The outer-fold splits in `splits/` can be regenerated with:

```bash
# outer-fold splits
python scripts/export_fold_splits.py
```

## Ablation study

The ablation study varies one component of CS-FJMI-DRV at a time under the same folds,
preprocessing and classifiers as the main benchmark: the update rule of the accumulated
representative matrix, the t-norm used for candidate evaluation, the stopping rule, and the
kernel width gamma.

```bash
python ablation/run_ablation.py ablation_out REF          # default configuration
python ablation/run_ablation.py ablation_out RM_minimum   # see VARIANTS in run_ablation.py
python ablation/ablation_statistics.py ablation_out results/ablation
python ablation/run_approximation.py results/ablation     # representative vs full pairwise relations
```

## Experimental protocol (summary)

All settings are fixed in `FINAL_PROTOCOL.json`.

* Classes with fewer than five samples are removed before cross-validation. Identifier
  columns are removed (Hayes, Leaf, Ecoli).
* Outer evaluation: stratified 5-fold cross-validation, `random_state = 42` (`splits/`).
* Imputation, one-hot encoding of nominal attributes, min-max scaling and the zero-variance
  filter are fitted on the outer training fold only. All methods use the same encoded columns.
* Feature selection is fitted once on the outer training fold.
* Classifiers: KNN, SVM (RBF) and Random Forest, tuned by 3-fold GridSearchCV on macro-F1,
  followed by sigmoid calibration (`CalibratedClassifierCV`, cv = 3).
* Native budget: each method uses its own selection and stopping rule.
  Matched-*k*: exactly *k* distinct encoded columns per method, three predeclared values of
  *k* per dataset. When a method returns fewer than *k* features the task is recorded as
  `INFEASIBLE_STOPPING`; no padding and no score is imputed.
* Metrics: macro-F1, balanced accuracy, Matthews correlation coefficient and micro-averaged
  average precision, computed on the outer test fold.
* Dataset-level score: mean of the 5-fold means of KNN, SVM and RF. Statistical tests use
  these dataset-level scores (Friedman with Nemenyi critical difference, alpha = 0.05;
  two-sided Wilcoxon signed-rank tests of CS-FJMI-DRV against each baseline with Holm
  correction).

## Baseline implementations

CMIM, FH, FJMI, FJMI-IV, FJMI-UR, JMI, MIFS, MIM and mRMR are implemented in
`methods/legacy_selectors.py`. CSFITFS, CSMRmRMC and CSRRWFS are independent
reimplementations from the equations and algorithms of the original papers; they are not
the authors' code. Credit for all baseline algorithms belongs to their original authors.

## Citation

If you use this code or the results, please cite the paper (see also `CITATION.cff`):

```bibtex
@article{Krisyesika2026CSFJMIDRV,
  author  = {Krisyesika and Buliali, Joko Lianto and Saikhu, Ahmad},
  title   = {Class-Specific Fuzzy Joint Mutual Information with Dynamic Representative Vectors for Scalable Feature Selection},
  journal = {Array},
  year    = {2026},
  note    = {Under review}
}
```

Please also cite the original sources of the datasets (see `dataset/README.md`).

## License

The source code is released under the MIT License (see `LICENSE`). The datasets in
`dataset/` are third-party data distributed under the terms of their original sources.

## Contact

Joko Lianto Buliali (corresponding author), Department of Informatics,
Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia. jlb@its.ac.id
