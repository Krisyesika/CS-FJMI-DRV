"""Approximation quality of the representative vectors (ablation A5).

For each outer training fold (N_train <= 2000, at most 500 features), the first-feature
scores obtained with the full pairwise fuzzy relation are compared with the scores obtained
with representative vectors: Spearman correlation, top-10/top-20 overlap and run time.
Usage (from the repository root):
  python ablation/run_approximation.py results/ablation
"""
import sys, json, time, importlib.util
from pathlib import Path
import numpy as np
from scipy import stats
SRC=Path(__file__).resolve().parents[1]; OUT=Path(sys.argv[1]); OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('pairwise_reference',Path(__file__).resolve().parent/'pairwise_reference.py')
O=importlib.util.module_from_spec(spec); spec.loader.exec_module(O); O.BASE_PATH=str(SRC/'dataset')
sys.path.insert(0,str(SRC)); import final_runner as F
rows=[]
for dsn in F.CFG['dataset_order']:
    ds=F.load(dsn); folds=F.outer_folds(ds)
    for fold in range(1,6):
        tr,te=folds[fold-1]; trans=F.fit_fold(ds,tr,te); F.quality_gate(ds,fold,trans)
        X=trans.train_scaled; y=ds.y[tr]; N,d=X.shape; max_f=min(d,500)
        r={'dataset':dsn,'fold':fold,'N_train':N,'D_total':d,'D_used':max_f,'fold_hash':F.foldhash(ds,tr,te)}
        if N>2000: r['note']='Skipped (N_train > 2000)'; rows.append(r); print(r,flush=True); continue
        t=time.perf_counter(); sf=O.full_pairwise_feature_scores(X,y,gamma=O.DEFAULT_GAMMA,max_features=max_f); tf=time.perf_counter()-t
        t=time.perf_counter(); sd=O.drv_feature_scores(X,y,gamma=O.DEFAULT_GAMMA,max_features=max_f); td=time.perf_counter()-t
        rho,p=stats.spearmanr(sf,sd); rf=np.argsort(-sf); rd=np.argsort(-sd)
        r.update(spearman_rho=float(rho),spearman_p=float(p),top10_overlap=len(set(rf[:10])&set(rd[:10]))/10.0,
                 top20_overlap=len(set(rf[:20])&set(rd[:20]))/20.0,time_full_s=tf,time_drv_s=td,note='')
        rows.append(r); print(dsn,fold,round(rho,4),r['top10_overlap'],round(tf,2),round(td,2),flush=True)
import pandas as pd
df=pd.DataFrame(rows); df.to_csv(OUT/'approximation_per_fold.csv',index=False)
ok=df[df.note=='']
g=ok.groupby('dataset',sort=False).agg(N_train_mean=('N_train','mean'),D_used=('D_used','first'),rho_mean=('spearman_rho','mean'),rho_sd=('spearman_rho','std'),
   top10_mean=('top10_overlap','mean'),top20_mean=('top20_overlap','mean'),time_full_mean=('time_full_s','mean'),time_drv_mean=('time_drv_s','mean'),folds=('fold','count')).reset_index()
g.to_csv(OUT/'approximation_per_dataset.csv',index=False); print(g.to_string()); print('A5_DONE')
