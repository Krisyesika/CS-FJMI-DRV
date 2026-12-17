"""Read-only verification of the task JSON checkpoints produced by final_runner.py.

No fitted model, selected subset or score is changed. An invalid completed task
raises an error; missing results are counted and reported.
"""
from __future__ import annotations
import csv,json,math,collections
from pathlib import Path
import numpy as np
from final_runner import CFG,OUT,DATASETS,METHODS,CLASSIFIERS,read_json,save_json,verify_files,sha256,CFG_SHA

def verify(root=OUT):
    root=Path(root)
    manifest=verify_files(full=True)
    bad=[];slots=collections.Counter();numeric=0;k_issues=0
    method_data=[]
    expect=len(DATASETS)*len(METHODS)*5*4*3
    for ds in CFG['dataset_order']:
        grid=DATASETS[ds]['matched_k_grid']
        for method in METHODS:
            for fold in range(1,6):
                sel_file=root/'runs'/ds/method/f'fold{fold}'/'selection.json'
                sel=read_json(sel_file) if sel_file.exists() else None
                if sel and sel.get('signature',{}).get('protocol_sha256')!=CFG_SHA:
                    bad.append(str(sel_file)+': protocol hash mismatch')
                for arm,k in [('native',None)]+[('matched',t) for t in grid]:
                    tag='native' if arm=='native' else f'matched_k{k}'
                    for clf in CLASSIFIERS:
                        f=root/'runs'/ds/method/f'fold{fold}'/(tag+'_'+clf+'.json')
                        if not f.exists():slots['NOT_RUN']+=1;continue
                        try:
                            r=read_json(f);status=r['status']
                            slots[status]+=1
                            if r.get('signature',{}).get('protocol_sha256')!=CFG_SHA:
                                raise ValueError('PROTOCOL_HASH_MISMATCH')
                            if r.get('arm')!=arm or r.get('requested_k')!=k:
                                raise ValueError('ARM_OR_K_MISMATCH')
                            if status!='COMPLETED':continue
                            indices=r['selected_feature_indices'];d=r['number_eligible_features']
                            if len(indices)!=len(set(indices)) or any(i<0 or i>=d for i in indices):
                                raise ValueError('INVALID_SELECTED_INDEX_SET')
                            if len(indices)!=r['feature_count'] or (k is not None and len(indices)!=k):
                                raise ValueError('WRONG_EXACT_K')
                            for field,lo,hi in [('macro_f1',0,1),('balanced_accuracy',0,1),
                                                 ('mcc',-1,1),('micro_pr_auc',0,1)]:
                                v=r.get(field)
                                if v is None or not math.isfinite(v) or not lo-1e-10 <=v<=hi+1e-10:
                                    raise ValueError('INVALID_METRIC_'+field)
                            name=r['probability_artifact'];art=f.parent/name
                            if not art.is_file() or sha256(art)!=r['probability_sha256']:
                                raise ValueError('PROBABILITY_CACHE_MISSING_OR_SHA_MISMATCH')
                            with np.load(art) as z:
                                y,pred,prob,labels=(z['y_true'],z['y_pred'],z['y_probability'],z['class_labels'])
                                if not (len(y)==len(pred)==len(prob) and prob.shape[1]==len(labels)):
                                    raise ValueError('PREDICTION_SHAPE_MISMATCH')
                                if np.any(~np.isfinite(prob)) or not np.allclose(prob.sum(axis=1),1,atol=2e-6):
                                    raise ValueError('BAD_PROBABILITY_SIMPLEX')
                            numeric+=1
                        except Exception as exc:bad.append(str(f)+': '+type(exc).__name__+' '+str(exc))
    total=sum(slots.values())
    if total!=expect:bad.append(f'WRONG_SLOT_COUNT {total} != {expect}')
    # A scientifically valid incomplete run can be summarized; only structural
    # inconsistencies in a completed task are fatal.
    report={'protocol_id':CFG['protocol_id'],'expected_slots':expect,'observed_slots':total,
            'complete_numeric_slots':numeric,'status_counts':dict(slots),
            'invalid_checkpoint_count':len(bad),'invalid_checkpoint_examples':bad[:30],
            'result_lock_status':'HOLD_INVALID_CHECKPOINTS' if bad else
                  'HOLD_INCOMPLETE' if slots.get('NOT_RUN',0) or slots.get('FAILED_TECHNICAL',0) else
                  'CONDITIONAL_REVIEW_REQUIRED',
            'scientific_caveat':'Even all terminal statuses do not prove statistical complete-case panel or author-code equivalence. Review feasibility and statistics separately.'}
    save_json(root/'FINAL_READONLY_AUDIT_REPORT.json',report)
    print('AUDIT',json.dumps(report,ensure_ascii=False),flush=True)
    if bad:raise RuntimeError('POSTRUN_AUDIT_FAILED: '+str(bad[:3]))
    return report

if __name__=='__main__':verify()
