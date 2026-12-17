"""Mean and standard deviation over the five outer folds (Tables 8-10 of the paper).

For each (arm, dataset, method[, k]) cell with complete 5-fold results for KNN, SVM and RF:
  fold value v_f = (KNN_f + SVM_f + RF_f) / 3, f = 1..5 (same outer fold, checked by fold_hash)
  mean = mean(v_1..v_5)  (equal to the dataset value in results/statistics/DATASET_LEVEL_VALUES.csv)
  SD   = sample standard deviation of v_1..v_5 (ddof = 1)
Usage:
  python scripts/compute_fold_sd.py results/task_level/ALL_TASKS_14040.csv.gz \
      results/statistics/DATASET_LEVEL_VALUES.csv FINAL_PROTOCOL.json results/fold_level
"""
import sys, os, json
import numpy as np
import pandas as pd

TASKS, OFF, PROT, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
CLF = ['KNN', 'SVM', 'RF']
MET = ['macro_f1', 'balanced_accuracy', 'mcc']
cfg = json.load(open(PROT, encoding='utf-8'))
ORDER = cfg['dataset_order']
METHODS = cfg['methods']

m = pd.read_csv(TASKS, low_memory=False)
m['k'] = m.requested_k.fillna(-1).astype(int)
assert len(m) == 14040 and (m.status == 'NOT_RUN').sum() == 0
cm = m[m.status == 'COMPLETED']
assert cm.groupby(['dataset', 'method', 'arm', 'k', 'fold']).fold_hash.nunique().max() == 1
assert cm.groupby(['dataset', 'fold']).fold_hash.nunique().max() == 1

rows = []
for (ds, me, arm, k), g in m.groupby(['dataset', 'method', 'arm', 'k']):
    st = g.status.value_counts().to_dict()
    complete = all(((g.classifier == c) & (g.status == 'COMPLETED')).sum() == 5 for c in CLF) and len(g) == 15
    rec = dict(dataset=ds, method=me, arm=arm, k=(None if k < 0 else k), n_tasks=len(g),
               statuses=json.dumps(st, sort_keys=True), complete_5fold_3clf=complete)
    if complete:
        for met in MET:
            P = g.pivot(index='fold', columns='classifier', values=met)[CLF].sort_index()
            v = (P['KNN'] + P['SVM'] + P['RF']) / 3.0
            rec[met + '_mean'] = float(v.mean())
            rec[met + '_sd'] = float(v.std(ddof=1))
            rec[met + '_mean_3clfmeans'] = round(float((P['KNN'].mean() + P['SVM'].mean() + P['RF'].mean()) / 3.0), 12)
            for f in range(1, 6):
                rec[f'{met}_fold{f}'] = float(v.loc[f])
        rec['feature_count_mean'] = float(g[g.classifier == 'KNN'].feature_count.mean())
    else:
        rec['reason'] = 'INFEASIBLE_STOPPING' if 'INFEASIBLE_STOPPING' in st else 'INCOMPLETE'
    rows.append(rec)
R = pd.DataFrame(rows)

# Check: the 5-fold mean equals the dataset-level value used in the statistical tests.
O = pd.read_csv(OFF, encoding='utf-8-sig')
O['k'] = O.k.fillna(-1).astype(int)
chk = []
for met in MET:
    for panel, g in O[O.metric == met].groupby('panel'):
        arm = 'native' if panel == 'native' else 'matched'
        j = g.merge(R.assign(k=R.k.fillna(-1).astype(int)), on=['dataset', 'method', 'k'], how='left')
        j = j[j.arm == arm]
        diff = (j[met + '_mean'].round(12) - j.value_3clf_mean_round12).abs()
        chk.append(dict(panel=panel, metric=met, cells=len(g), matched_cells=len(j),
                        max_abs_diff_round12=float(diff.max()), cells_not_equal_at_12dp=int((diff > 0).sum())))
C = pd.DataFrame(chk)
print(C.to_string())
assert (C.cells_not_equal_at_12dp == 0).all()

R.to_csv(os.path.join(OUT, 'FOLD_LEVEL_ALL_CELLS.csv'), index=False)
for met in MET:
    n = R[R.arm == 'native']
    for stat in ('mean', 'sd'):
        T = n.pivot(index='dataset', columns='method', values=f'{met}_{stat}').reindex(index=ORDER, columns=METHODS)
        T.to_csv(os.path.join(OUT, f'NATIVE_{met}_{stat}_18x13.csv'))
print('written to', OUT)
