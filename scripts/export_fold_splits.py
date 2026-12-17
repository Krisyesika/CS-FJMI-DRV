"""Export the outer 5-fold stratified splits (seed 42) used in all experiments.

Writes splits/<Dataset>_outer_folds.json with the test-row indices of each fold.
Indices refer to the rows of the dataset as loaded by final_data.load_dataset,
i.e. after removal of classes with fewer than five samples. The SHA-256 fold hash
is identical to the fold_hash column of the result files.
    python scripts/export_fold_splits.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from final_runner import CFG, load, outer_folds, foldhash  # noqa: E402


def main():
    out = ROOT / "splits"
    out.mkdir(exist_ok=True)
    for name in CFG["dataset_order"]:
        ds = load(name)
        folds = []
        for i, (tr, te) in enumerate(outer_folds(ds), 1):
            folds.append({"fold": i, "n_train": int(len(tr)), "n_test": int(len(te)),
                          "fold_hash": foldhash(ds, tr, te),
                          "test_indices": [int(j) for j in te]})
        rec = {"dataset": name, "file": CFG["datasets"][name]["file"],
               "n_samples_after_pruning": int(len(ds.y)),
               "removed_classes": {str(k): int(v) for k, v in ds.dropped_classes.items()},
               "splitter": "sklearn.model_selection.StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
               "folds": folds}
        (out / f"{name}_outer_folds.json").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        print(name, [f["n_test"] for f in folds])


if __name__ == "__main__":
    main()
