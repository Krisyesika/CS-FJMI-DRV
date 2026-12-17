# Outer cross-validation splits

One file per dataset, `<Dataset>_outer_folds.json`, created by
`python scripts/export_fold_splits.py`.

* Splitter: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` applied to the
  dataset after removal of classes with fewer than five samples.
* `test_indices` are row positions (0-based) in the dataset as loaded by
  `final_data.load_dataset`; the training rows of a fold are all remaining rows.
* `fold_hash` is the SHA-256 of the train/test indices and labels. It equals the
  `fold_hash` column of `results/task_level/ALL_TASKS_14040.csv.gz`.

All methods, classifiers and budgets use the same five outer folds of a dataset.
