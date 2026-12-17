"""Overlap between the class-specific subsets of CS-FJMI-DRV (native arm).

For every outer fold, the Jaccard index is computed for each pair of class subsets
(per_class in results/selections). Output per dataset: mean of the fold means, SD over
the five folds, and the smallest and largest class-pair Jaccard of each fold, averaged
over the five folds.
    python scripts/compute_class_jaccard.py results/selections/SELECTIONS_1170.jsonl.gz FINAL_PROTOCOL.json results/quality/CSFJMIDRV_CLASS_SUBSET_JACCARD_18.csv
"""
import csv, gzip, itertools, json, sys
import numpy as np

SEL, PROT, OUT = sys.argv[1:4]
order = json.load(open(PROT, encoding="utf-8"))["dataset_order"]
recs = [json.loads(line) for line in gzip.open(SEL)]
rows = []
for ds in order:
    fold_means, n_classes, fold_min, fold_max = [], [], [], []
    for r in recs:
        sg = r["signature"]
        if sg["dataset"] != ds or sg["method"] != "CS-FJMI-DRV":
            continue
        pc = {c: set(v) for c, v in r["per_class"].items()}
        n_classes.append(len(pc))
        vals = []
        for a, b in itertools.combinations(sorted(pc), 2):
            j = len(pc[a] & pc[b]) / len(pc[a] | pc[b])
            vals.append(j)
        fold_means.append(np.mean(vals))
        fold_min.append(min(vals))
        fold_max.append(max(vals))
    rows.append([ds, np.mean(n_classes), f"{np.mean(fold_means):.4f}", f"{np.std(fold_means, ddof=1):.4f}",
                 f"{np.mean(fold_min):.4f}", f"{np.mean(fold_max):.4f}"])
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Dataset", "classes_mean", "mean_pairwise_class_jaccard", "sd_over_folds", "min_pair", "max_pair"])
    w.writerows(rows)
print("written", OUT)
