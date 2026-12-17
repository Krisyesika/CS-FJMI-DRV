"""Experiment controller: 18 datasets x 13 methods, native and matched-k arms.

Attribution of the baseline algorithms remains with their original authors;
methods/ contains the pinned implementations used in the paper. The runner
does not change any selection formula.

CLI:
 python final_runner.py --preflight
 python final_runner.py --smoke  # isolated test, never production results
 python final_runner.py --worker Heart MIM 1 [--result-root output_path]
 python final_runner.py --export
 python final_runner.py --run-all
"""
from __future__ import annotations
import argparse,collections,csv,datetime,hashlib,json,os,platform,statistics,subprocess,sys,time,traceback
from pathlib import Path
import tempfile
import numpy as np
from sklearn.model_selection import StratifiedKFold,GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.metrics import f1_score,balanced_accuracy_score,matthews_corrcoef,average_precision_score

ROOT=Path(__file__).resolve().parent
CFG_PATH=ROOT/'FINAL_PROTOCOL.json'
CFG=json.loads(CFG_PATH.read_text(encoding='utf-8'))
CFG_SHA=hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()
MANIFEST=ROOT/'SOURCE_MANIFEST_SHA256.json'
OUT=ROOT/'outputs'/CFG['protocol_id']
from final_data import sha256,load_dataset
from final_preprocessing import fit_fold
from arraybench.selectors import fit_selector
from arraybench.minrank_equal_class import minrank_equal_class_1_0
from arraybench.selectors import round_robin_exact_k
from methods import legacy_selectors as legacy
from corrected_fjmiur import FJMIURPaperMulticlassV1,assert_isur_contract,VARIANT_ID
legacy.FJMIURFeatureSelector=FJMIURPaperMulticlassV1

METHODS=CFG['methods']; DATASETS=CFG['datasets']; CLASSIFIERS=CFG['classifiers']
assert len(METHODS)==13 and len(DATASETS)==18 and len(CLASSIFIERS)==3
assert CFG['min_class_count']==CFG['outer_folds']==5
assert CFG['fjmiur_variant']==VARIANT_ID

def jsonhash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()

def save_json(path,payload):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')
    os.replace(tmp,p)

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def verify_environment():
    import importlib.metadata as m
    e=CFG['run_environment']
    versions={'python':'.'.join(map(str,sys.version_info[:3]))}
    for k in e:
        if k!='python':versions[k]=m.version(k)
    diffs={k:{'required':v,'actual':versions.get(k)} for k,v in e.items() if versions.get(k)!=v}
    if diffs:raise RuntimeError('ENVIRONMENT_NOT_FROZEN: '+json.dumps(diffs))
    return versions

def verify_files(full=False,dataset=None):
    if not MANIFEST.exists():raise RuntimeError('MISSING_SOURCE_MANIFEST')
    m=read_json(MANIFEST)
    for f,digest in m['files'].items():
        if f.startswith('dataset/') and not full and f != 'dataset/'+str(dataset):continue
        p=ROOT/f
        if not p.is_file() or sha256(p)!=digest:raise RuntimeError('SOURCE_OR_DATA_SHA_MISMATCH: '+f)
    if m['protocol_sha256']!=CFG_SHA:raise RuntimeError('PROTOCOL_SHA_MISMATCH')
    return m['package_build_id']

def load(name):
    spec=DATASETS[name]
    return load_dataset(name,spec,ROOT/'dataset',min_count=CFG['min_class_count'])

def outer_folds(ds):
    return list(StratifiedKFold(n_splits=5,shuffle=True,random_state=CFG['seed']).split(ds.X,ds.y))

def foldhash(ds,tr,te):
    return jsonhash({'train':tr.tolist(),'test':te.tolist(),'y_train':ds.y[tr].tolist(),'y_test':ds.y[te].tolist()})

def quality_gate(ds,fold,transformed):
    if transformed.train_scaled.shape[1]!=len(transformed.names):raise RuntimeError('PREPROCESS_SCHEMA_MISMATCH')
    if transformed.train_scaled.shape[1]!=len(set(transformed.names)):raise RuntimeError('DUPLICATE_FEATURE_NAMES')
    if transformed.train_scaled.shape[0]==0:raise RuntimeError('NO_TRAINING_SAMPLES')
    if not np.isfinite(transformed.train_scaled).all() or not np.isfinite(transformed.test_scaled).all():
        raise RuntimeError('NONFINITE_TRANSFORMED_FEATURES')
    if np.any(np.ptp(transformed.train_scaled,axis=0)<=0):
        raise RuntimeError('CONSTANT_COLUMN_AFTER_VARIANCE_FILTER')
    if ds.name in ('Hayes','Leaf','Ecoli') and any(z in transformed.names for z in ('a','SequenceName')):
        raise RuntimeError('IDENTIFIER_SURVIVED')


def k_adapter(per,k):
    # All methods share the SAME FROZEN native selection result per fold.
    # For global ranking, use prefix. For class-specific rankings, symmetric
    # minrank equal-class aggregate, never padding/reselection/test-based tuning.
    if set(per)=={'global'}:return round_robin_exact_k(per,k)
    return minrank_equal_class_1_0(per,k)

def select_method(ds,m,fold,tr,te,transformed,base,sig,do_save=True):
    result=base/'selection.json'
    if do_save and result.exists():
        old=read_json(result)
        if old['signature']!=sig:raise RuntimeError('SELECTION_CHECKPOINT_SIGNATURE_MISMATCH')
        if old['status']!='FAILED_TECHNICAL' or old.get('attempts',0)>CFG['max_retries_technical']:
            return old
        attempt=old.get('attempts',0)+1
    else:attempt=1
    z={'signature':sig,'status':'FAILED_TECHNICAL','attempts':attempt,
       'native_indices':[],'matched_by_k':{},'native_count':None,'k_grid':DATASETS[ds.name]['matched_k_grid'],
       'feature_names':transformed.names,'preprocessing':transformed.details,
       'per_class':{},'selector_time_seconds':None}
    start=time.perf_counter()
    try:
        # Pairwise fuzzy selectors have dense n*n relations. Guard using a
        # conservative overestimate of ~32 float64 work matrices.
        pairwise={'FH','FJMI','FJMIIV','CSFITFS','CSRRWFS'}
        if m in pairwise or m=='FJMIUR':
            import psutil
            n=len(tr)
            if m=='FJMIUR':
                counts=np.bincount(ds.y[tr])
                n=int(counts.min())*len(counts)
            estimated=int(CFG['pairwise_working_matrix_multiplier']*n*n*8)
            available=int(psutil.virtual_memory().available)
            z['resource_guard']={'estimated_workspace_bytes':estimated,'available_memory_bytes':available}
            if estimated>CFG['resource_guard_fraction']*available:
                raise MemoryError(f'RESOURCE_GUARD_PAIRWISE estimated={estimated}, available={available}')
        X=transformed.train_unscaled if m=='FJMIIV' else transformed.train_scaled
        f=fit_selector(m,X,ds.y[tr],transformed.categorical_idx,
                       transformed.numerical_idx,CFG['selector_config'],target_k=None)
        native=[int(x) for x in f['selected']]
        if len(native)!=len(set(native)) or not native or min(native)<0 or max(native)>=len(transformed.names):
            raise RuntimeError('INVALID_NATIVE_SELECTED_INDICES')
        z.update(status='COMPLETED',native_indices=native,native_count=len(native),
                 per_class=f.get('per_class',{}),selector_diagnostics=f.get('diagnostics',{}),
                 native_feature_names=[transformed.names[i] for i in native])
        for kval in z['k_grid']:
            kkey=str(kval)
            try:
                matched=[int(x) for x in k_adapter(f['per_class'],kval)]
                if len(matched)!=kval or len(set(matched))!=kval or min(matched)<0 or max(matched)>=len(transformed.names):
                    raise RuntimeError('INVALID_EXACT_K_SELECTION')
                z['matched_by_k'][kkey]={'status':'COMPLETED','indices':matched,
                       'names':[transformed.names[i] for i in matched]}
            except ValueError as exc:
                # An exact-k shortfall is an honest scientific outcome, not a failed worker.
                if ('Only ' in str(exc) or 'only ' in str(exc) or 'Exact-k adapter found only' in str(exc)):
                    z['matched_by_k'][kkey]={'status':'INFEASIBLE_STOPPING','reason':str(exc),'indices':[]}
                else: raise
    except MemoryError as exc:
        z.update(status='RESOURCE_GUARD',matched_status='RESOURCE_GUARD',reason=str(exc))
    except Exception as exc:
        msg=str(exc);category=('INFEASIBLE_FORMULA' if 'undefined' in msg.lower() or
                  'Eq. (4)' in msg or 'Eq. 26' in msg or type(exc).__name__=='UndefinedRRWError' else
                  'INFEASIBLE_STOPPING' if 'selected zero features' in msg or 'no features selected' in msg else 'FAILED_TECHNICAL')
        z.update(status=category,matched_status=category,reason=f'{type(exc).__name__}: {exc}',
                 traceback=traceback.format_exc()[-4500:])
    z['selector_time_seconds']=time.perf_counter()-start
    if z['status']!='COMPLETED':
        z['matched_by_k']={str(k):{'status':z['status'],'reason':z.get('reason'),'indices':[]} for k in z['k_grid']}
    if do_save:save_json(result,z)
    return z


def classifier_and_grid(name):
    if name=='KNN':
        return KNeighborsClassifier(),{'n_neighbors':[3,5,7],'weights':['uniform','distance']}
    if name=='SVM':
        return SVC(kernel='rbf',probability=False,random_state=42),{'C':[1,10],'class_weight':[None,'balanced']}
    if name=='RF':
        return RandomForestClassifier(random_state=42,n_jobs=1),{'n_estimators':[100,500],'class_weight':[None,'balanced']}
    raise KeyError(name)


def evaluate_classifier(xtr,ytr,xte,yte,selected,clf):
    ts=time.perf_counter()
    if not selected:raise ValueError('No selected features')
    a=xtr[:,selected]; b=xte[:,selected]
    cv=StratifiedKFold(3,shuffle=True,random_state=CFG['seed'])
    base,grid=classifier_and_grid(clf)
    gs=GridSearchCV(base,grid,cv=cv,scoring='f1_macro',n_jobs=1,
                    error_score='raise',refit=True)
    gs.fit(a,ytr)
    calibrator=CalibratedClassifierCV(estimator=clone(gs.best_estimator_),method='sigmoid',
                                       cv=StratifiedKFold(3,shuffle=True,random_state=CFG['seed']),
                                       ensemble=False)
    calibrator.fit(a,ytr)
    probs=calibrator.predict_proba(b)
    classes=np.asarray(calibrator.classes_,dtype=int)
    pred=calibrator.predict(b)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1.0,rtol=1e-6,atol=1e-6):
        raise ValueError('INVALID_CLASS_PROBABILITIES')
    yhot=(np.asarray(yte)[:,None]==classes[None,:]).astype(int)
    ap=float(average_precision_score(yhot,probs,average='micro'))
    return ({'macro_f1':float(f1_score(yte,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(yte,pred)),
            'mcc':float(matthews_corrcoef(yte,pred)),
            'micro_pr_auc':ap,
            'best_params':gs.best_params_,
            'inner_best_macro_f1':float(gs.best_score_),
            'classifier_seconds':time.perf_counter()-ts,
            'calibration_protocol':'sigmoid_crossvalidated_outer_train_3fold_ensemble_false',
            'pr_auc_definition':'micro_average_precision_score_one_hot_test_and_class_probabilities'},
            {'y_true':np.asarray(yte,dtype=np.int32),
             'y_pred':np.asarray(pred,dtype=np.int32),
             'class_labels':np.asarray(classes,dtype=np.int32),
             'y_probability':np.asarray(probs,dtype=np.float32)})


def save_probability_cache(path,arrays):
    """Atomic compressed predictions with checksum for future independent metric audits."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz',delete=False) as h:
        temp=Path(h.name)
    try:
        np.savez_compressed(temp,**arrays)
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
    return sha256(path)


def worker(dsname,method,fold,result_root=None,smoke_classifier=None):
    if dsname not in DATASETS or method not in METHODS or fold not in range(1,6):raise ValueError('UNKNOWN_TASK')
    verify_environment()
    verify_files(full=False,dataset=DATASETS[dsname]['file'])
    ds=load(dsname)
    tr,te=outer_folds(ds)[fold-1]
    ts=time.perf_counter()
    trans=fit_fold(ds,tr,te)
    quality_gate(ds,fold,trans)
    preprocessing_seconds=time.perf_counter()-ts
    root=Path(result_root) if result_root else OUT
    folder=root/'runs'/dsname/method/f'fold{fold}'
    folder.mkdir(parents=True,exist_ok=True)
    sig={'protocol_sha256':CFG_SHA,'manifest_sha256':sha256(MANIFEST),
         'dataset_sha256':ds.source_sha256,'dataset':dsname,'method':method,'fold':fold,
         'fold_hash':foldhash(ds,tr,te),'feature_space_hash':jsonhash({'names':trans.names,'details':trans.details}),
         'selected_k_grid':DATASETS[dsname]['matched_k_grid'],'fjmiur_version':VARIANT_ID}
    selector=select_method(ds,method,fold,tr,te,trans,folder,sig,True)
    choices=[('native',None,{'status':selector['status'],'indices':selector['native_indices']})]
    choices += [('matched',k,selector['matched_by_k'][str(k)]) for k in DATASETS[dsname]['matched_k_grid']]
    clfs=[smoke_classifier] if smoke_classifier else CLASSIFIERS
    for classifier in clfs:
        for arm,k,choice in choices:
            tag='native' if arm=='native' else f'matched_k{k}'
            path=folder/(tag+'_'+classifier+'.json')
            state=choice['status'];indices=choice['indices']
            if path.exists():
                prev=read_json(path)
                if prev['signature']!=sig:raise RuntimeError('TASK_CHECKPOINT_SIGNATURE_MISMATCH')
                if prev['status']=='COMPLETED':
                    artifact=folder/prev.get('probability_artifact','')
                    if not artifact.is_file() or sha256(artifact)!=prev.get('probability_sha256'):
                        raise RuntimeError('COMPLETED_TASK_MISSING_OR_CORRUPT_PROBABILITY_CACHE')
                if prev['status']!='FAILED_TECHNICAL' or prev.get('attempts',0)>CFG['max_retries_technical']:
                    print('REUSE',dsname,method,fold,tag,classifier,prev['status'],flush=True)
                    continue
                attempts=prev['attempts']+1
            else:attempts=1
            selected_name_set={trans.names[i] for i in indices} if state=='COMPLETED' else set()
            original_groups=[orig for orig,encoded in trans.details['source_column_to_encoded_features'].items() if selected_name_set.intersection(encoded)]
            record={'dataset':dsname,'method':method,'fold':fold,'arm':arm,'requested_k':k,
                    'classifier':classifier,'signature':sig,'attempts':attempts,'status':state,
                    'feature_count':len(indices) if state=='COMPLETED' else None,
                    'selected_feature_indices':indices if state=='COMPLETED' else [],
                    'selected_feature_names':[trans.names[i] for i in indices] if state=='COMPLETED' else [],
                    'number_eligible_features':len(trans.names),
                    'selected_original_variable_count':len(original_groups) if state=='COMPLETED' else None,
                    'original_variable_names':original_groups if state=='COMPLETED' else [],
                    'feature_reduction_original_variables_pct':(100*(1-len(original_groups)/ds.X.shape[1])) if state=='COMPLETED' else None,
                    'feature_reduction_pct':(100*(1-len(indices)/len(trans.names))) if state=='COMPLETED' else None,
                    'outer_train_count':len(tr),'outer_test_count':len(te),
                    'outer_test_classes':len(np.unique(ds.y[te])),
                    'outer_preprocessing_seconds':preprocessing_seconds,
                    'selection_seconds':selector.get('selector_time_seconds'),
                    'reason':choice.get('reason') or selector.get('reason') if state!='COMPLETED' else None}
            if state=='COMPLETED':
                try:
                    # Selection is fitted only once; evaluate each exact-k subset under
                    # the same calibrated classifier/tuning. Identical subsets reuse
                    # the exact same prediction cache and scores.
                    prior=None
                    if arm=='matched':
                        for prior_tag in ['native'] + [f'matched_k{kk}' for kk in DATASETS[dsname]['matched_k_grid'] if kk<k]:
                            f=folder/(prior_tag+'_'+classifier+'.json')
                            if f.exists():
                                old=read_json(f)
                                if old['signature']==sig and old.get('status')=='COMPLETED' and old.get('selected_feature_indices')==indices:
                                    prior=old;break
                    if prior is not None:
                        record.update({key:prior[key] for key in ('macro_f1','balanced_accuracy','mcc','micro_pr_auc',
                                          'best_params','inner_best_macro_f1','calibration_protocol','pr_auc_definition',
                                          'probability_artifact','probability_sha256')})
                        record.update(classifier_seconds=prior['classifier_seconds'],provenance='IDENTICAL_SUBSET_REUSED_PREDICTIONS',
                            classifier_seconds_shared_from=str(prior.get('arm'))+':'+str(prior.get('requested_k')))
                    else:
                        metrics,arrays=evaluate_classifier(trans.train_scaled,ds.y[tr],trans.test_scaled,ds.y[te],indices,classifier)
                        prob_name=tag+'_'+classifier+'_PREDICTIONS.npz'
                        digest=save_probability_cache(folder/prob_name,arrays)
                        record.update(metrics)
                        record.update(probability_artifact=prob_name,probability_sha256=digest,
                                      provenance='MODEL_FIT_AND_PREDICTION_CACHE_SAVED')
                    record['pipeline_component_sum_seconds']=(preprocessing_seconds+
                        float(selector.get('selector_time_seconds') or 0)+float(record.get('classifier_seconds') or 0))
                    if not all(np.isfinite(record[key]) for key in ('macro_f1','balanced_accuracy','mcc','micro_pr_auc')):
                        raise ValueError('NONFINITE_METRIC')
                except Exception as exc:
                    record['status']='FAILED_TECHNICAL';record['reason']=f'{type(exc).__name__}: {exc}'
                    record['traceback']=traceback.format_exc()[-4500:]
            save_json(path,record)
            print('TASK',dsname,method,fold,tag,classifier,record['status'],
                  f"F1={record.get('macro_f1','-')} PR={record.get('micro_pr_auc','-')}",flush=True)
    return folder


def preflight(output=None):
    env=verify_environment();built=verify_files(full=True)
    assert_isur_contract()
    probe={'status':'PASS','protocol_id':CFG['protocol_id'],'source_build_id':built,
           'environment':env,'dataset_count':len(DATASETS),
           'method_count':len(METHODS),'dataset':{},
           'expected_unique_selection_contexts':len(DATASETS)*len(METHODS)*5,
           'expected_classifier_slots':len(DATASETS)*len(METHODS)*5*3*4,
           'calibration_uses_crossvalidated_sigmoid':True}
    for name in CFG['dataset_order']:
        ds=load(name);cv=outer_folds(ds)
        record={'raw_samples':ds.before_count,'retained_samples':len(ds.y),
                'removed_classes':ds.dropped_classes,
                'raw_classes':ds.before_nclasses,'retained_classes':len(np.unique(ds.y)),
                'raw_predictors_after_id_drop':ds.X.shape[1],
                'excluded_identifiers':ds.excluded,'numeric_columns':len(ds.numerical),
                'categorical_columns':ds.categorical,'matched_k_grid':DATASETS[name]['matched_k_grid'],
                'dataset_sha256':ds.source_sha256,'folds':[]}
        for i,(tr,te) in enumerate(cv,1):
            if len(set(tr)&set(te))>0:raise RuntimeError(f'{name} fold {i}: overlap')
            if np.min(np.bincount(ds.y[tr]))<3:raise RuntimeError(f'{name} fold {i}: inner 3 folds impossible')
            record['folds'].append({'fold':i,'train':len(tr),'test':len(te),
                                    'hash':foldhash(ds,tr,te)})
        # All folds, not just first: k must be feasible within every preprocessed schema.
        for ix,(tr,te) in enumerate(cv,1):
            x=fit_fold(ds,tr,te)
            quality_gate(ds,ix,x)
            if ix==1:record.update(transformed_features_fold1=len(x.names), filter_details_fold1=x.details)
            record['folds'][ix-1]['transformed_features']=len(x.names)
            if max(DATASETS[name]['matched_k_grid'])>len(x.names):
                raise RuntimeError(f'{name}: maximum predeclared k exceeds eligible features at fold{ix}')
        probe['dataset'][name]=record
        print('PREFLIGHT',name,len(ds.y),'classes',len(np.unique(ds.y)),
              'feature_orig',ds.X.shape[1],'encoded_fold1',len(x.names),flush=True)
    target=Path(output) if output else OUT/'PREFLIGHT.json'
    save_json(target,probe)
    print('PREFLIGHT_PASS',len(DATASETS),'datasets',len(METHODS),'methods',
          probe['expected_classifier_slots'],'slots',flush=True)
    return probe


def all_units():
    return [(ds,method,fold) for ds in CFG['dataset_order'] for method in METHODS for fold in range(1,6)]

def export(result_root=None):
    root=Path(result_root) if result_root else OUT
    exports=root/'exports';exports.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ds,m,fold in all_units():
        for arm,k in [('native',None)]+[('matched',n) for n in DATASETS[ds]['matched_k_grid']]:
            tag='native' if arm=='native' else f'matched_k{k}'
            for c in CLASSIFIERS:
                f=root/'runs'/ds/m/f'fold{fold}'/(tag+'_'+c+'.json')
                r=read_json(f) if f.exists() else {'status':'NOT_RUN','reason':'No checkpoint'}
                rows.append({'dataset':ds,'method':m,'fold':fold,'arm':arm,'requested_k':k,
                             'classifier':c,'status':r['status'],'reason':r.get('reason'),
                             'feature_count':r.get('feature_count'),
                             'number_eligible_features':r.get('number_eligible_features'),
                             'feature_reduction_pct':r.get('feature_reduction_pct'),
                             'selected_original_variable_count':r.get('selected_original_variable_count'),
                             'original_variable_names':json.dumps(r.get('original_variable_names',[])),
                             'feature_reduction_original_variables_pct':r.get('feature_reduction_original_variables_pct'),
                             'macro_f1':r.get('macro_f1'), 'balanced_accuracy':r.get('balanced_accuracy'),
                             'mcc':r.get('mcc'),'micro_pr_auc':r.get('micro_pr_auc'),
                             'outer_train_count':r.get('outer_train_count'),
                             'outer_test_count':r.get('outer_test_count'),
                             'selected_feature_indices':json.dumps(r.get('selected_feature_indices',[])),
                             'selected_feature_names':json.dumps(r.get('selected_feature_names',[])),
                             'selection_seconds':r.get('selection_seconds'),
                             'outer_preprocessing_seconds':r.get('outer_preprocessing_seconds'),
                             'classifier_seconds':r.get('classifier_seconds'),
                             'pipeline_component_sum_seconds':r.get('pipeline_component_sum_seconds'),
                             'best_params':json.dumps(r.get('best_params',{})),
                             'fold_hash':r.get('signature',{}).get('fold_hash'),
                             'probability_artifact':r.get('probability_artifact'),
                             'probability_sha256':r.get('probability_sha256'),
                             'provenance':r.get('provenance')})
    assert len(rows)==len(DATASETS)*len(METHODS)*5*4*3
    def write_csv(name,data,fields):
        with (exports/name).open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
    cols=list(rows[0]);write_csv('ALL_14040_NATIVE_AND_MATCHED_TASKS.csv',rows,cols)
    for arm in ('native','matched'):
        write_csv('ALL_'+arm.upper()+('_3510' if arm=='native' else '_10530')+'_TASKS.csv',
                  [x for x in rows if x['arm']==arm],cols)
    group=collections.defaultdict(list)
    for r in rows:group[(r['dataset'],r['method'],r['arm'],r['requested_k'],r['classifier'])].append(r)
    aggregate=[]
    metrics=['macro_f1','balanced_accuracy','mcc','micro_pr_auc','feature_count',
             'selected_original_variable_count','feature_reduction_original_variables_pct',
             'feature_reduction_pct','selection_seconds','classifier_seconds','pipeline_component_sum_seconds']
    for (ds,m,arm,k,clf),v in sorted(group.items(),key=lambda a: str(a[0])):
        complete=[r for r in v if r['status']=='COMPLETED']
        record={'dataset':ds,'method':m,'arm':arm,'requested_k':k,'classifier':clf,
                'folds_completed':len(complete),'folds_expected':5,
                'status':'COMPLETE_5_OF_5' if len(complete)==5 else 'INCOMPLETE_NOT_FOR_FIVEFOLD_STATISTICS',
                'statuses':json.dumps(dict(collections.Counter(r['status'] for r in v))),
                'feature_counts':json.dumps([r['feature_count'] for r in v])}
        for metric in metrics:
            vals=[float(r[metric]) for r in complete if r[metric] is not None]
            record[metric+'_mean']=float(np.mean(vals)) if len(vals)==5 else None
            record[metric+'_sd']=float(np.std(vals,ddof=1)) if len(vals)==5 else None
        aggregate.append(record)
    write_csv('AGGREGATES_COMPLETE_5FOLD_ONLY.csv',aggregate,list(aggregate[0]))
    ct=dict(collections.Counter(r['status'] for r in rows))
    summary={'protocol_id':CFG['protocol_id'],'status_counts':ct,'slots':len(rows),
             'unique_selection_contexts':len(all_units()),
             'complete_5fold_classifier_arm_groups':sum(x['status']=='COMPLETE_5_OF_5' for x in aggregate),
             'total_classifier_arm_groups':len(aggregate),'k_grid_per_dataset':{n:DATASETS[n]['matched_k_grid'] for n in DATASETS},
             'warning':'No numerical values for INFEASIBLE/NOT_RUN. Never splice historical results into this protocol.'}
    save_json(exports/'RUN_SUMMARY.json',summary)
    print('EXPORT',summary,flush=True)
    return summary


SMOKE_UNITS = [('Heart',m) for m in METHODS] + [
    ('Hayes','MIM'),('Abalone','MIM'),('SRBCT','MIM'),
    ('Leaf','MIM'),('Ecoli','CSFITFS')]

def smoke():
    # Runs exactly one outer fold and one KNN classifier, including ALL 13
    # selectors. Distinct namespace; smoke results never enter publication data.
    root=ROOT/'_SMOKE_TEST_ONLY_DO_NOT_PUBLISH'
    for ds,m in SMOKE_UNITS:
        worker(ds,m,1,result_root=root,smoke_classifier='KNN')
    summary=export_smoke(root)
    save_json(root/'SMOKE_PASS.json',summary)
    print('SMOKE_PASS',summary,flush=True)
    return summary

def export_smoke(root):
    items=[]
    for ds,m in SMOKE_UNITS:
        for arm,k in [('native',None)]+[('matched',val) for val in DATASETS[ds]['matched_k_grid']]:
            tag='native' if arm=='native' else f'matched_k{k}'
            f=root/'runs'/ds/m/'fold1'/(tag+'_KNN.json')
            x=read_json(f) if f.exists() else {'status':'NOT_RUN'}
            items.append({'dataset':ds,'method':m,'arm':arm,'requested_k':k,
                          'status':x['status'],'feature_count':x.get('feature_count'),
                          'macro_f1':x.get('macro_f1'), 'micro_pr_auc':x.get('micro_pr_auc')})
    status=collections.Counter(x['status'] for x in items)
    if any(x['status'] in ('FAILED_TECHNICAL','NOT_RUN') for x in items):
        raise RuntimeError('SMOKE_TECHNICAL_FAILURE: '+str([x for x in items if x['status'] in ('FAILED_TECHNICAL','NOT_RUN')]))
    return {'status_counts':dict(status),'tasks':items}


def controller():
    preflight()
    alljobs=all_units();N=len(alljobs)
    print('START_NATIVE_PLUS_MATCHED',N,'selector contexts,',N*12,'classifier slots',flush=True)
    logpath=OUT/'CONTROLLER_WORKER_OUTCOMES.csv';logpath.parent.mkdir(parents=True,exist_ok=True)
    if not logpath.exists():
        with logpath.open('w',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow(['utc','dataset','method','fold','status','duration_seconds','detail'])
    for i,(ds,m,fold) in enumerate(alljobs,1):
        folder=OUT/'runs'/ds/m/f'fold{fold}'
        # Completed selection/classifier state is signature-validated inside
        # worker. The worker is still invoked on resume so it can fill missing.
        t0=time.perf_counter();output=folder/'worker_stdout.log';folder.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-u',str(ROOT/'final_runner.py'),'--worker',ds,m,str(fold)]
        print(f'[{i}/{N}]',ds,m,fold,flush=True)
        try:
            with output.open('a',encoding='utf-8') as f:
                f.write('\n--- WORKER START '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' ---\n')
                proc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                                    timeout=CFG['worker_timeout_seconds'])
            status='EXIT_OK' if proc.returncode==0 else 'EXIT_ERROR'
            detail='exit_code='+str(proc.returncode)
        except subprocess.TimeoutExpired:
            status='WORKER_TIMEOUT';detail='Time limit reached (no fabricated scores)'
        except Exception as e:
            status='CONTROLLER_ERROR';detail=f'{type(e).__name__}: {e}'
        with logpath.open('a',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),ds,m,fold,status,
                                    round(time.perf_counter()-t0,3),detail])
        if status!='EXIT_OK':print('WARNING',ds,m,fold,status,detail,flush=True)
        if i%13==0 or i==N:export()
    print('CONTROLLER_DONE all units scheduled. Numeric completion needs independent audit.',flush=True)


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--smoke',action='store_true')
    g.add_argument('--worker',nargs=3,metavar=('DATASET','METHOD','FOLD'))
    g.add_argument('--export',action='store_true')
    g.add_argument('--run-all',action='store_true')
    a=p.parse_args()
    if a.preflight:preflight()
    elif a.smoke:smoke()
    elif a.worker:worker(a.worker[0],a.worker[1],int(a.worker[2]))
    elif a.export:export()
    elif a.run_all:controller()

if __name__=='__main__':main()
