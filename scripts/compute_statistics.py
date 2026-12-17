"""Dataset-level statistics reported in the paper (Friedman, Nemenyi, Wilcoxon-Holm).

Input: results/aggregates/AGGREGATES_COMPLETE_5FOLD_ONLY.csv (per-classifier 5-fold means).
Dataset value = mean of the three complete classifier means (KNN, SVM, RF), summed in this
fixed order and rounded to 12 decimals so that exactly equal scores remain tied.
Panels:
  native                   : all methods, native budget
  matched_primary          : each dataset at its predeclared primary k (FINAL_PROTOCOL.json, datasets[*].matched_k)
  matched_k=<value>        : sensitivity panels grouped by absolute k
Friedman test only on complete 13-method panels; Nemenyi critical difference at alpha = 0.05;
two-sided Wilcoxon signed-rank test (zero_method='wilcox') of CS-FJMI-DRV against each of the
12 baselines on common complete datasets, Holm correction within panel x metric; Cliff's delta
is descriptive only.
Usage:
  python scripts/compute_statistics.py results/aggregates/AGGREGATES_COMPLETE_5FOLD_ONLY.csv FINAL_PROTOCOL.json results/statistics
"""
import sys,json,csv,collections
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,friedmanchisquare,wilcoxon,studentized_range
agg,proto,out=sys.argv[1:4];out=Path(out);out.mkdir(parents=True,exist_ok=True)
CFG=json.load(open(proto,encoding='utf-8'));ORDER=CFG['dataset_order'];METHODS=CFG['methods'];CLF=['KNN','SVM','RF']
METRICS=['macro_f1','balanced_accuracy','mcc']
df=pd.read_csv(agg);df=df[df.status=='COMPLETE_5_OF_5']
val={}
for (ds,m,arm,k),g in df.groupby(['dataset','method','arm','requested_k'],dropna=False):
    if sorted(g.classifier)!=sorted(CLF):continue
    g=g.set_index('classifier').loc[CLF]
    kk=None if pd.isna(k) else int(k)
    for met in METRICS:
        v=g[met+'_mean'].to_numpy(float)
        if np.isfinite(v).all(): val[(ds,m,arm,kk,met)]=round(float((v[0]+v[1]+v[2])/3.0),12)
def holm(p):
    o=np.argsort(p);r=[0.0]*len(p);run=0.0
    for i,j in enumerate(o):run=max(run,min(1.0,p[j]*(len(p)-i)));r[j]=run
    return r
def cliff(a,b):return float(((a[:,None]>b[None,:]).sum()-(a[:,None]<b[None,:]).sum())/(len(a)*len(b)))
panels=[('native',lambda ds:('native',None))]
panels.append(('matched_primary',lambda ds:('matched',CFG['datasets'][ds]['matched_k'])))
for k in sorted({j for d in CFG['datasets'].values() for j in d['matched_k_grid']}):
    panels.append((f'matched_k={k}',lambda ds,k=k:('matched',k)))
tests=[];ranks=[];pairs=[];level=[]
for name,sel in panels:
    for met in METRICS:
        by=collections.defaultdict(dict)
        for ds in ORDER:
            arm,k=sel(ds)
            for m in METHODS:
                x=val.get((ds,m,arm,k,met))
                if x is not None:by[ds][m]=x;level.append({'panel':name,'metric':met,'dataset':ds,'k':k,'method':m,'value_3clf_mean_round12':x})
        full=[d for d in ORDER if len(by[d])==len(METHODS)]
        t={'panel':name,'metric':met,'N_complete_13_method_panel':len(full),'datasets':';'.join(full),'status':'NOT_TESTABLE','Friedman_chisquare':None,'Friedman_p':None,'Nemenyi_CD_alpha_0_05':None}
        if len(full)>=2:
            X=np.array([[by[d][m] for m in METHODS] for d in full]);R=np.array([rankdata(-r,method='average') for r in X]).mean(0)
            for m,r in zip(METHODS,R):ranks.append({'panel':name,'metric':met,'N':len(full),'method':m,'average_rank':float(r)})
            f=friedmanchisquare(*X.T);cd=float(studentized_range.ppf(.95,len(METHODS),np.inf)/np.sqrt(2)*np.sqrt(len(METHODS)*(len(METHODS)+1)/(6*len(full))))
            t.update(status='COMPUTED',Friedman_chisquare=float(f.statistic),Friedman_p=float(f.pvalue),Nemenyi_CD_alpha_0_05=cd)
        tests.append(t);rows=[]
        for o in METHODS:
            if o=='CS-FJMI-DRV':continue
            common=[d for d in ORDER if 'CS-FJMI-DRV' in by[d] and o in by[d]]
            r={'panel':name,'metric':met,'comparator':o,'N_paired_datasets':len(common),'datasets':';'.join(common),'status':'NOT_TESTABLE','paired_mean_difference_proposed_minus_baseline':None,'n_nonzero_differences':None,'Wilcoxon_two_sided_p':None,'Holm_adjusted_p':None,'Cliffs_delta_unpaired_descriptive':None}
            if len(common)>=2:
                a=np.array([by[d]['CS-FJMI-DRV'] for d in common]);b=np.array([by[d][o] for d in common])
                r.update(paired_mean_difference_proposed_minus_baseline=float(np.mean(a-b)),n_nonzero_differences=int(np.sum(a!=b)),Cliffs_delta_unpaired_descriptive=cliff(a,b))
                try:r.update(status='COMPUTED',Wilcoxon_two_sided_p=float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox').pvalue))
                except ValueError:r.update(status='NO_NONZERO_DIFFERENCES',Wilcoxon_two_sided_p=1.0)
            rows.append(r)
        ok=[r for r in rows if r['Wilcoxon_two_sided_p'] is not None]
        for r,h in zip(ok,holm([r['Wilcoxon_two_sided_p'] for r in ok])):r['Holm_adjusted_p']=h
        pairs+=rows
def w(name,rows):
    with open(out/name,'w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
w('FRIEDMAN_NEMENYI.csv',tests);w('AVERAGE_RANKS.csv',ranks);w('PAIRED_WILCOXON_HOLM.csv',pairs);w('DATASET_LEVEL_VALUES.csv',level)
print('done',len(tests),len(ranks),len(pairs))
