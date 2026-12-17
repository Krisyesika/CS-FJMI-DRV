"""Statistics of the ablation study (results/ablation).

Dataset value: per classifier mean of 5 folds, then (KNN+SVM+RF)/3 rounded to 12 decimals.
Win/tie/loss and two-sided Wilcoxon signed-rank test (zero_method='wilcox') of each variant
against REF, Holm correction within factor; Friedman test and average ranks within factor.
Usage (from the repository root):
  python ablation/ablation_statistics.py OUT results/ablation
OUT is the output folder of run_ablation.py.
"""
import json,sys,numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon,friedmanchisquare,rankdata
OUT=Path(sys.argv[1]); SRC=Path(__file__).resolve().parents[1]; RES=Path(sys.argv[2]); RES.mkdir(parents=True,exist_ok=True)
ORDER=json.load(open(SRC/'FINAL_PROTOCOL.json'))['dataset_order']; CLF=['KNN','SVM','RF']; MET=['macro_f1','balanced_accuracy','mcc']
FACT={'A1_RM':['REF','RM_minimum','RM_product'],'A2_TNORM':['REF','TNORM_product','TNORM_lukasiewicz'],
 'A3_STOP':['REF','STOP_classic','STOP_adaptive_0.005','STOP_adaptive_0.01','STOP_adaptive_0.02'],
 'A4_GAMMA':['GAMMA_0.1','GAMMA_0.5','REF','GAMMA_2.0','GAMMA_5.0']}
def holm(p):
    o=np.argsort(p);r=[0.0]*len(p);run=0.0
    for i,j in enumerate(o):run=max(run,min(1.0,p[j]*(len(p)-i)));r[j]=run
    return r
rows=[];missing=[]
for v in sorted({x for l in FACT.values() for x in l}):
    for ds in ORDER:
        rec={'variant':v,'dataset':ds}; ok=True
        for met in MET:
            per=[]
            for c in CLF:
                fs=[OUT/v/ds/f'fold{f}'/f'{c}.json' for f in range(1,6)]
                if not all(p.exists() for p in fs): ok=False; break
                per.append(float(np.mean([json.load(open(p))[met] for p in fs])))
            if not ok: break
            rec[met]=round((per[0]+per[1]+per[2])/3.0,12)
        if not ok: missing.append((v,ds)); continue
        rec['n_features_mean']=float(np.mean([json.load(open(OUT/v/ds/f'fold{f}'/'selection.json'))['native_count'] for f in range(1,6)]))
        rec['sel_seconds_mean']=float(np.mean([json.load(open(OUT/v/ds/f'fold{f}'/'selection.json'))['selection_seconds'] for f in range(1,6)]))
        rows.append(rec)
L=pd.DataFrame(rows); L.to_csv(RES/'dataset_level_values.csv',index=False)
if missing: print('MISSING',missing[:10],len(missing))
summ=[];tests=[];fried=[]
for fac,vs in FACT.items():
    for met in MET:
        P=L.pivot(index='dataset',columns='variant',values=met).reindex(ORDER)
        full=P.reindex(columns=vs).dropna(); N=len(full)
        if N==0: continue
        for v in vs:
            nf=L[L.variant==v].set_index('dataset')['n_features_mean'].reindex(full.index)
            summ.append({'factor':fac,'metric':met,'variant':v,'N':N,'mean':full[v].mean(),'sd':full[v].std(ddof=1),'mean_n_features':nf.mean()})
        R=np.array([rankdata(-r,method='average') for r in full[vs].to_numpy()]).mean(0)
        f=friedmanchisquare(*full[vs].to_numpy().T) if len(vs)>=3 else None
        fried.append({'factor':fac,'metric':met,'N':N,'k':len(vs),**{f'rank_{v}':r for v,r in zip(vs,R)},'friedman_chi2':f.statistic,'friedman_p':f.pvalue})
        tt=[]
        for v in vs:
            if v=='REF': continue
            a=full[v].to_numpy();b=full['REF'].to_numpy()
            r={'factor':fac,'metric':met,'variant':v,'N':N,'W':int((a>b).sum()),'T':int((a==b).sum()),'L':int((a<b).sum()),'mean_diff_vs_REF':float((a-b).mean())}
            try: r['wilcoxon_p']=float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox').pvalue)
            except ValueError: r['wilcoxon_p']=np.nan
            tt.append(r)
        ok=[r for r in tt if np.isfinite(r['wilcoxon_p'])]
        for r,h in zip(ok,holm([r['wilcoxon_p'] for r in ok])): r['holm_p']=h
        tests+=tt
pd.DataFrame(summ).to_csv(RES/'summary_per_variant.csv',index=False)
pd.DataFrame(tests).to_csv(RES/'wtl_wilcoxon_holm_vs_REF.csv',index=False)
pd.DataFrame(fried).to_csv(RES/'friedman_per_factor.csv',index=False)
pd.set_option('display.width',250)
print(pd.DataFrame(tests).query("metric=='macro_f1'").round(4).to_string())
print(pd.DataFrame(fried).query("metric=='macro_f1'").round(4).to_string())
print(pd.DataFrame(summ).query("metric=='macro_f1'").round(4).to_string())
