"""Stability (MPO, Jaccard, Kuncheva index) and CFS-style merit of the selected subsets.

The saved selections (results/selections/SELECTIONS_1170.jsonl.gz) are unpacked into
WORKDIR/runs/<dataset>/<method>/fold<k>/selection.json, the layout written by
final_runner.py. The tables are then computed with final_analysis.py:
  stability  -> WORKDIR/quality/STABILITY_KI_MPO_JACCARD_18DATASETS.csv
  merit      -> WORKDIR/quality/CFS_STYLE_MERIT_COMPLETE5.csv (uses outer-training data only)
Usage (from the repository root):
  python scripts/compute_subset_quality.py WORKDIR stability
  python scripts/compute_subset_quality.py WORKDIR merit [--datasets Heart,Wine]
"""
import argparse, gzip, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import final_analysis as A  # noqa: E402


def unpack(work):
    n = 0
    for line in gzip.open(ROOT / "results" / "selections" / "SELECTIONS_1170.jsonl.gz"):
        rec = json.loads(line)
        sg = rec["signature"]
        p = work / "runs" / sg["dataset"] / sg["method"] / f"fold{sg['fold']}" / "selection.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec), encoding="utf-8")
        n += 1
    print("selections unpacked:", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("task", choices=["stability", "merit"])
    ap.add_argument("--datasets", default="")
    a = ap.parse_args()
    work = Path(a.workdir).resolve()
    unpack(work)
    if a.task == "stability":
        A.stability_tables(work)
    else:
        names = a.datasets.split(",") if a.datasets else A.CFG["dataset_order"]
        for ds in names:
            for fold in range(1, 6):
                A.quality_fold(ds, fold, root=work)
        A.aggregate_quality(work)
    print("done:", work / "quality")


if __name__ == "__main__":
    main()
