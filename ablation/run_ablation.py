"""Ablation study of CS-FJMI-DRV under the same protocol as the main benchmark.

Same outer folds, preprocessing and calibrated classifiers as final_runner.py; only the
CS-FJMI-DRV selector parameters change per variant (RM update, t-norm, stopping rule, gamma).
Usage (from the repository root):
  python ablation/run_ablation.py OUT VARIANT [--select-only] [--datasets Heart,Wine]
VARIANT is one of the keys of VARIANTS below; REF is the default configuration.
"""
import sys, os, json, time, hashlib, tempfile, argparse
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('variant')
ap.add_argument('--select-only',action='store_true'); ap.add_argument('--datasets',default='')
a=ap.parse_args()
SRC=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(SRC)); sys.path.insert(0,str(Path(__file__).resolve().parent))
import final_runner as F
from arraybench.selectors import fit_selector
import csfjmi_drv_tnorm as T
VARIANTS={
 'REF':{},
 'RM_minimum':{'rm_mode':'minimum'}, 'RM_product':{'rm_mode':'product'},
 'TNORM_product':{'tnorm':'product'}, 'TNORM_lukasiewicz':{'tnorm':'lukasiewicz'},
 'TNORM_minimum_copy':{'tnorm':'minimum'},
 'STOP_classic':{'stop_mode':'classic'},
 'STOP_adaptive_0.005':{'stop_mode':'adaptive','delta':0.005},
 'STOP_adaptive_0.01':{'stop_mode':'adaptive','delta':0.01},
 'STOP_adaptive_0.02':{'stop_mode':'adaptive','delta':0.02},
 'GAMMA_0.1':{'gamma':0.1},'GAMMA_0.5':{'gamma':0.5},'GAMMA_2.0':{'gamma':2.0},'GAMMA_5.0':{'gamma':5.0},
}
var=VARIANTS[a.variant]
base=dict(F.CFG['selector_config']['selectors'])
P={k:base[k] for k in ('per_class_budget','gamma','rm_mode','stop_mode','delta')}
P.update({k:v for k,v in var.items() if k!='tnorm'})
OUT=Path(a.out)/a.variant; OUT.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def atomic_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,t=tempfile.mkstemp(dir=p.parent,suffix='.part'); os.close(fd)
    open(t,'w').write(json.dumps(obj,indent=1,default=float)); os.replace(t,p)
def select(X,y,trans):
    if 'tnorm' in var:
        T.TNORM=T.TNORMS[var['tnorm']]
        d=X.shape[1]; budget=min(int(P['per_class_budget']),d)
        u,per,stop=T.cs_fjmi_drv_select(X,y,n_feats_per_class=budget,gamma=float(P['gamma']),
              rm_mode=P['rm_mode'],stop_mode=P['stop_mode'],delta=float(P['delta']))
        per={str(int(k)):[int(v) for v in np.asarray(s).tolist()] for k,s in per.items()}
        return sorted(set(v for s in per.values() for v in s)),per,stop
    cfg={'selectors':dict(base,**P)}
    f=fit_selector('CS-FJMI-DRV',X,y,trans.categorical_idx,trans.numerical_idx,cfg,target_k=None)
    return [int(x) for x in f['native_union']],f['per_class'],f['diagnostics'].get('stop_info')
# Reference: the fold hash of the main benchmark (splits/).
REF_SEL={}
for _p in sorted((SRC/'splits').glob('*_outer_folds.json')):
    _d=json.load(open(_p))
    for _f in _d['folds']:
        REF_SEL[(_d['dataset'],int(_f['fold']))]={'fold_hash':_f['fold_hash']}
dsets=a.datasets.split(',') if a.datasets else F.CFG['dataset_order']
for dsn in dsets:
    ds=F.load(dsn); folds=F.outer_folds(ds)
    for fold in range(1,6):
        tr,te=folds[fold-1]; trans=F.fit_fold(ds,tr,te); F.quality_gate(ds,fold,trans)
        ref=REF_SEL[(dsn,fold)]
        fh=F.foldhash(ds,tr,te)
        if fh!=ref['fold_hash']: raise SystemExit(f'FOLD_HASH_MISMATCH {dsn} {fold}')
        sp=OUT/dsn/f'fold{fold}'/'selection.json'
        if sp.exists(): sel=json.load(open(sp))
        else:
            t=time.perf_counter(); idx,per,stop=select(trans.train_scaled,ds.y[tr],trans)
            sel={'dataset':dsn,'fold':fold,'variant':a.variant,'params':P,'tnorm':var.get('tnorm','minimum'),
                 'native_indices':idx,'native_count':len(idx),'per_class':per,'stop_info':stop,
                 'selection_seconds':time.perf_counter()-t,'fold_hash':fh}
            atomic_json(sp,sel)
        print('SEL',a.variant,dsn,fold,sel['native_count'],flush=True)
        if a.select_only: continue
        for clf in F.CLASSIFIERS:
            jp=OUT/dsn/f'fold{fold}'/f'{clf}.json'
            if jp.exists(): continue
            m,arr=F.evaluate_classifier(trans.train_scaled,ds.y[tr],trans.test_scaled,ds.y[te],sel['native_indices'],clf)
            npz=jp.with_suffix('.npz'); fd,t=tempfile.mkstemp(dir=npz.parent,suffix='.part'); os.close(fd)
            with open(t,'wb') as h: np.savez_compressed(h,**arr)
            os.replace(t,npz)
            m.update(dataset=dsn,fold=fold,classifier=clf,variant=a.variant,n_features=sel['native_count'],npz_sha256=sha(npz))
            atomic_json(jp,m); print('CLF',a.variant,dsn,fold,clf,round(m['macro_f1'],4),flush=True)
print('VARIANT_DONE',a.variant,flush=True)
