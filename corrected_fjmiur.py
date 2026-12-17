"""Source-paper-described FJMIUR multiclass ISUR, native fuzzy ranking unchanged.

Implemented as described in the source FJMI-UR paper.
The only override is ISUR, not `_fjmi_logic`, scoring, or native stopping.
This creates a new FJMIUR variant and is NOT the pooled historical FJMIUR.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from methods.legacy_selectors import FJMIURFeatureSelector

VARIANT_ID = 'FJMIUR_ISUR_PAPER_MULTICLASS_V1_20261111'

class FJMIURPaperMulticlassV1(FJMIURFeatureSelector):
    def _ISUR(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y).reshape(-1)
        if X.ndim!=2 or len(X)!=len(y) or len(y)==0:
            raise ValueError('FJMIUR ISUR: invalid training shape')
        if not np.isfinite(X).all():
            raise ValueError('FJMIUR ISUR: nonfinite data')
        labels,counts=np.unique(y,return_counts=True)
        if len(labels)<2:return X.copy(),y.copy()
        minority=labels[int(np.argmin(counts))]
        Xminor=X[y==minority]; k=len(Xminor)
        xs=[Xminor];ys=[y[y==minority]]
        for lab in labels:
            if lab==minority:continue
            mask=y==lab;Xother=X[mask]
            if len(Xother)<k:raise ValueError('ISUR class smaller than global minority')
            D=cdist(Xminor,Xother,metric='euclidean')
            chosen=[]
            for i in range(k):
                j=int(np.argmin(D[i,:]))
                if not np.isfinite(D[i,j]):raise ValueError('ISUR cannot select k distinct neighbors')
                chosen.append(j)
                D[:,j]=np.inf
            xs.append(Xother[chosen]);ys.append(y[mask][chosen])
        xnew,ynew=np.vstack(xs),np.concatenate(ys)
        histogram=Counter(ynew.tolist())
        if len(xnew)!=len(labels)*k or set(histogram.values())!={k}:
            raise AssertionError('Multiclass ISUR failed balanced selection')
        return xnew,ynew

def assert_isur_contract():
    rng=np.random.default_rng(11)
    X=rng.random((46,5));y=np.array([0]*6+[1]*11+[2]*14+[3]*15)
    model=FJMIURPaperMulticlassV1();a,b=model._ISUR(X,y)
    assert a.shape==(24,5) and Counter(b.tolist())=={0:6,1:6,2:6,3:6}
    # 2 classes => same cardinality as pooled; still require unique instances.
    X2=np.array([[0.,0.],[1.,0.],[.1,0.],[1.1,0.]])
    Y2=np.array([0,0,1,1])
    _,w=model._ISUR(X2,Y2)
    assert Counter(w.tolist())=={0:2,1:2}
    model.fit(X,y)
    ix=list(map(int,model.selected_indices_))
    assert ix and len(ix)==len(set(ix))
    return {'ISUR':'PASS','output_instances':len(b),'native_selected_count':len(ix)}
