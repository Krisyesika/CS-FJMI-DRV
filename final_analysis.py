"""Post-run statistical, stability and CFS merit analysis for ARRAY v2.

No feature selection or classifier fitting. Derives tables only from completed
checkpoints. CFS-style Merit recomputes fold-train feature-class MI and Pearson
feature-feature correlation from ORIGINAL unchanged training data, never test.
"""
from __future__ import annotations
import argparse,csv,json,math,os,subprocess,sys,time,collections,itertools,traceback,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,friedmanchisquare,wilcoxon,studentized_range
from sklearn.feature_selection import mutual_info_classif
from final_runner import ROOT,CFG,OUT,DATASETS,METHODS,CLASSIFIERS,read_json,save_json,verify_files,verify_environment,load,outer_folds,quality_gate
from final_preprocessing import fit_fold

METRICS=['macro_f1','balanced_accuracy','mcc','micro_pr_auc']
P=Path(__file__).resolve().parent

def write_table(path,records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not records:
        path.write_text('NO_ROWS\n',encoding='utf-8');return
    fields=list(records[0].keys())
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fields,extrasaction='ignore');w.writeheader();w.writerows(records)

def selection_folds(root,ds,method):
    return [read_json(root/'runs'/ds/method/f'fold{fold}'/'selection.json')
            if (root/'runs'/ds/method/f'fold{fold}'/'selection.json').exists() else None
            for fold in range(1,6)]

def feature_sets_for_arm(selections,arm,k):
    out=[];universe=[]
    for sl in selections:
        if not sl or sl.get('status')!='COMPLETED':return None,None
        names=sl['feature_names'];universe.append(set(names))
        if arm=='native':idx=sl['native_indices']
        else:
            entry=sl['matched_by_k'][str(k)]
            if entry['status']!='COMPLETED':return None,None
            idx=entry['indices']
        out.append({names[j] for j in idx})
    return out,universe

def stability_tables(root=OUT):
    rows=[]; quality_dir=Path(root)/'quality'
    for ds in CFG['dataset_order']:
        for method in METHODS:
            selections=selection_folds(root,ds,method)
            for arm,k in [('native',None)]+[('matched',t) for t in DATASETS[ds]['matched_k_grid']]:
                sets,universes=feature_sets_for_arm(selections,arm,k)
                row={'dataset':ds,'method':method,'arm':arm,'requested_k':k,
                     'status':'INCOMPLETE_SELECTION','MPO':None,'mean_pairwise_jaccard':None,
                     'Kuncheva_index':None,'KI_status':'NOT_COMPUTED',
                     'mean_selected_count':None,'mean_feature_reduction_pct':None,
                     'all_universes_identical':None}
                if sets is not None:
                    pairs=list(itertools.combinations(range(5),2))
                    intersection=[len(sets[a]&sets[b]) for a,b in pairs]
                    jaccard=[len(sets[a]&sets[b])/len(sets[a]|sets[b]) if sets[a]|sets[b] else 1.0 for a,b in pairs]
                    m_overlap=float(np.mean(intersection))
                    k_avg=float(np.mean([len(x) for x in sets]))
                    dims=np.array([len(x) for x in universes],dtype=int)
                    red=float(np.mean([100*(1-len(s)/len(u)) for s,u in zip(sets,universes)]))
                    equal=all(u==universes[0] for u in universes[1:])
                    row.update(status='COMPLETE_5_OF_5',MPO=m_overlap,
                               mean_pairwise_jaccard=float(np.mean(jaccard)),mean_selected_count=k_avg,
                               mean_feature_reduction_pct=red,all_universes_identical=equal)
                    if not equal:row['KI_status']='NOT_COMPARABLE_DIFFERENT_FEATURE_UNIVERSE'
                    else:
                        d=int(dims[0]);den=k_avg-k_avg*k_avg/d
                        if abs(den)<1e-12:row['KI_status']='UNDEFINED_ZERO_DENOMINATOR'
                        else:
                            ki=(m_overlap-k_avg*k_avg/d)/den
                            row['Kuncheva_index']=float(ki)
                            row['KI_status']='DESCRIPTIVE_VARIABLE_K' if any(len(s)!=len(sets[0]) for s in sets) else 'VALID_EQUAL_K'
                rows.append(row)
    write_table(quality_dir/'STABILITY_KI_MPO_JACCARD_18DATASETS.csv',rows)
    return rows

def quality_fold(dsname,fold,root=OUT):
    """Quality compute reuses selector indices and TRAINING data, never test."""
    out=Path(root)/'quality'/'folds'/dsname/f'fold{fold}.json'
    h=hashlib.sha256()
    for method in METHODS:
        selector=Path(root)/'runs'/dsname/method/f'fold{fold}'/'selection.json'
        h.update(method.encode('utf-8'))
        h.update(selector.read_bytes() if selector.exists() else b'NOT_RUN')
    selection_state_sha=h.hexdigest()
    if out.exists():
        old=read_json(out)
        if (old.get('protocol_id')==CFG['protocol_id'] and old.get('status')=='COMPLETE'
                and old.get('selection_state_sha256')==selection_state_sha):
            print('QUALITY_REUSE',dsname,fold,flush=True);return old
        print('QUALITY_REFRESH_SELECTION_CHANGED',dsname,fold,flush=True)
    ds=load(dsname);tr,te=outer_folds(ds)[fold-1]
    pr=fit_fold(ds,tr,te);quality_gate(ds,fold,pr)
    X=pr.train_scaled
    selected={};universe=set()
    for method in METHODS:
        file=Path(root)/'runs'/dsname/method/f'fold{fold}'/'selection.json'
        if not file.exists():continue
        obj=read_json(file)
        if obj.get('status')!='COMPLETED':continue
        selected[(method,'native',None)]=list(obj['native_indices'])
        for k in DATASETS[dsname]['matched_k_grid']:
            node=obj.get('matched_by_k',{}).get(str(k),{})
            if node.get('status')=='COMPLETED':selected[(method,'matched',k)]=list(node['indices'])
        for val in selected.values():universe.update(val)
    res={'protocol_id':CFG['protocol_id'],'selection_state_sha256':selection_state_sha,'dataset':dsname,'fold':fold,'status':'COMPLETE',
         'CFS_definition':'k*mean_mutual_info_classif / sqrt(k+k*(k-1)*mean_signed_Pearson_r)',
         'items':[]}
    if universe:
        dimensions=sorted(universe)
        discrete=[i in pr.categorical_idx for i in dimensions]
        mi=mutual_info_classif(X[:,dimensions],ds.y[tr],discrete_features=discrete,
                               n_neighbors=3,random_state=CFG['seed'],n_jobs=1)
        relevance={feature:float(score) for feature,score in zip(dimensions,mi)}
    else:relevance={}
    for (method,arm,k),indices in sorted(selected.items(),key=lambda v:str(v[0])):
        idx=np.array(indices,dtype=int);n=len(idx)
        record={'method':method,'arm':arm,'requested_k':k,'n_selected':n,
                'status':'NOT_COMPUTED','CFS_style_merit':None,'mean_feature_class_mi':None,
                'mean_signed_Pearson_correlation':None}
        try:
            if n<1:raise ValueError('EMPTY_SUBSET')
            favg=float(np.mean([relevance[i] for i in idx]))
            if n==1:ff=0.0
            else:
                # Correlation across selected FEATURES, computed on outer-train.
                corr=np.corrcoef(X[:,idx],rowvar=False)
                off=corr[np.triu_indices(n,1)]
                if not np.isfinite(off).all():raise ValueError('UNDEFINED_PEARSON')
                ff=float(np.mean(off))
            den=n+n*(n-1)*ff
            record.update(mean_feature_class_mi=favg,mean_signed_Pearson_correlation=ff)
            if den<=0 or not np.isfinite(den):
                record.update(status='UNDEFINED_CFS_DENOMINATOR')
            else:
                record.update(status='COMPLETED',CFS_style_merit=float(n*favg/math.sqrt(den)))
        except Exception as e:record.update(status='CFS_ERROR',reason=f'{type(e).__name__}: {e}')
        res['items'].append(record)
    save_json(out,res);print('QUALITY_DONE',dsname,fold,len(res['items']),flush=True)
    return res

def quality_all(root=OUT):
    verify_environment();verify_files(full=True)
    log=Path(root)/'quality'/'QUALITY_WORKER_OUTCOMES.csv';log.parent.mkdir(parents=True,exist_ok=True)
    if not log.exists():write_table(log,[{'dataset':'','fold':'','status':'','exit_code':'','log_file':''}])
    for ds in CFG['dataset_order']:
        for f in range(1,6):
            destination=Path(root)/'quality'/'folds'/ds/f'fold{f}.json'
            # Revalidate each fold cache against the current selector checkpoint set.
            logname=Path(root)/'quality'/'logs'/f'{ds}__fold{f}.log'
            logname.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u',str(P/'final_analysis.py'),'--quality-fold',ds,str(f)]
            try:
                with logname.open('a',encoding='utf-8') as logfile:
                    r=subprocess.run(cmd,cwd=P,stdout=logfile,stderr=subprocess.STDOUT,timeout=4*3600)
                status='DONE' if r.returncode==0 else 'FAILED'
            except subprocess.TimeoutExpired:status='TIMEOUT'
            with log.open('a',encoding='utf-8',newline='') as h:
                csv.writer(h).writerow([ds,f,status,0 if status=='DONE' else 1,str(logname)])
            print('QUALITY_STAGE',ds,f,status,flush=True)
    aggregate_quality(root)

def aggregate_quality(root=OUT):
    records=collections.defaultdict(list)
    for ds in CFG['dataset_order']:
        for fold in range(1,6):
            f=Path(root)/'quality'/'folds'/ds/f'fold{fold}.json'
            if not f.exists():continue
            obj=read_json(f)
            if obj.get('protocol_id')!=CFG['protocol_id']:raise RuntimeError('QUALITY_PROTOCOL_MISMATCH')
            for r in obj.get('items',[]):
                records[(ds,r['method'],r['arm'],r['requested_k'])].append(r)
    out=[]
    for (ds,m,arm,k),items in sorted(records.items(),key=lambda x:str(x[0])):
        valid=[x for x in items if x['status']=='COMPLETED']
        vals=[x['CFS_style_merit'] for x in valid]
        out.append({'dataset':ds,'method':m,'arm':arm,'requested_k':k,
                    'folds_valid':len(valid),'folds_expected':5,
                    'status':'COMPLETE_5_OF_5' if len(valid)==5 else 'INCOMPLETE_NOT_PUBLISHABLE',
                    'CFS_merit_mean':float(np.mean(vals)) if len(vals)==5 else None,
                    'CFS_merit_sd':float(np.std(vals,ddof=1)) if len(vals)==5 else None,
                    'status_distribution':json.dumps(dict(collections.Counter(x['status'] for x in items)))})
    write_table(Path(root)/'quality'/'CFS_STYLE_MERIT_COMPLETE5.csv',out)
    return out

def holm(pvals):
    n=len(pvals);order=np.argsort(pvals);out=[0.0]*n
    running=0.0
    for rank,i in enumerate(order):
        running=max(running,min(1.0,float(pvals[i])*(n-rank)))
        out[i]=running
    return out

def cliffs_delta(a,b):
    """Descriptive non-paired Cliff's delta (separate from paired Wilcoxon)."""
    a=np.asarray(a);b=np.asarray(b)
    return float(((a[:,None]>b[None,:]).sum()-(a[:,None]<b[None,:]).sum())/(len(a)*len(b)))

def statistical_tables(root=OUT):
    p=Path(root)/'exports'/'AGGREGATES_COMPLETE_5FOLD_ONLY.csv'
    if not p.exists():raise RuntimeError('Missing aggregates. Run export first.')
    import pandas as pd
    df=pd.read_csv(p)
    df=df[df.status=='COMPLETE_5_OF_5']
    records=[]
    for (ds,method,arm,k),g in df.groupby(['dataset','method','arm','requested_k'],dropna=False):
        if set(g['classifier'])!=set(CLASSIFIERS) or len(g)!=3:continue
        row={'dataset':ds,'method':method,'arm':arm,'requested_k':None if pd.isna(k) else int(k)}
        for metric in METRICS:
            val=g[metric+'_mean'].to_numpy(dtype=float)
            if not np.isfinite(val).all():break
            row[metric+'_dataset_average_over_3_classifiers']=float(np.mean(val))
        else:records.append(row)
    dir=Path(root)/'statistics';dir.mkdir(parents=True,exist_ok=True)
    write_table(dir/'DATASET_LEVEL_ALL_3_CLASSIFIERS_COMPLETE.csv',records)
    rank_rows=[];tests=[];paired=[]
    # Group by experimental arm and requested k; native has None.
    situations=[('native',None)]+[('matched',k) for k in sorted({j for x in DATASETS.values() for j in x['matched_k_grid']})]
    for arm,k in situations:
        x=[r for r in records if r['arm']==arm and r['requested_k']==k]
        for metric in METRICS:
            field=metric+'_dataset_average_over_3_classifiers'
            by_ds=collections.defaultdict(dict)
            for rec in x:by_ds[rec['dataset']][rec['method']]=rec[field]
            valid=[d for d in CFG['dataset_order'] if len(by_ds[d])==len(METHODS)]
            stat={'arm':arm,'requested_k':k,'metric':metric,'N_complete_panel':len(valid),
                  'all_13_methods':len(METHODS),'status':'NOT_TESTABLE',
                  'Friedman_chisquare':None,'Friedman_p':None,'Nemenyi_CD_alpha_0_05':None}
            if len(valid)>=2:
                vals=np.array([[by_ds[d][m] for m in METHODS] for d in valid])
                rank=np.array([rankdata(-row,method='average') for row in vals])
                for m,rr in zip(METHODS,np.mean(rank,axis=0)):
                    rank_rows.append({'arm':arm,'requested_k':k,'metric':metric,
                                      'N_complete_panel':len(valid),'method':m,'average_rank':float(rr)})
                try:
                    test=friedmanchisquare(*[vals[:,j] for j in range(len(METHODS))])
                    cd=float((studentized_range.ppf(.95,len(METHODS),np.inf)/np.sqrt(2))*
                             np.sqrt(len(METHODS)*(len(METHODS)+1)/(6*len(valid))))
                    stat.update(status='COMPUTED',Friedman_chisquare=float(test.statistic),
                                Friedman_p=float(test.pvalue),Nemenyi_CD_alpha_0_05=cd)
                except Exception as e:stat.update(status='TEST_ERROR',reason=str(e))
            tests.append(stat)
            # paired testing is strictly N matching dataset for each pair.
            ps=[];pair_rows=[]
            for other in METHODS:
                if other=='CS-FJMI-DRV':continue
                common=[ds for ds in CFG['dataset_order'] if 'CS-FJMI-DRV' in by_ds[ds] and other in by_ds[ds]]
                record={'arm':arm,'requested_k':k,'metric':metric,'comparator':other,
                        'N_paired_datasets':len(common),'status':'NOT_TESTABLE',
                        'Wilcoxon_two_sided_p':None,'Cliffs_delta_unpaired_descriptive':None,
                        'paired_mean_difference_proposed_minus_baseline':None,'Holm_adjusted_p':None}
                if len(common)>=2:
                    a=np.array([by_ds[d]['CS-FJMI-DRV'] for d in common]);b=np.array([by_ds[d][other] for d in common])
                    record['paired_mean_difference_proposed_minus_baseline']=float(np.mean(a-b))
                    record['Cliffs_delta_unpaired_descriptive']=cliffs_delta(a,b)
                    try:
                        z=wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto')
                        record.update(status='COMPUTED',Wilcoxon_two_sided_p=float(z.pvalue))
                    except ValueError as ex:record.update(status='NO_NONZERO_DIFFERENCES',reason=str(ex),Wilcoxon_two_sided_p=1.0)
                pair_rows.append(record)
            okay=[r for r in pair_rows if r['Wilcoxon_two_sided_p'] is not None]
            if okay:
                adj=holm([r['Wilcoxon_two_sided_p'] for r in okay])
                for r,padj in zip(okay,adj):r['Holm_adjusted_p']=padj
            paired.extend(pair_rows)
    write_table(dir/'FRIEDMAN_NEMENYI_COMPLETE_PANEL.jsonlines.csv',tests)
    write_table(dir/'AVERAGE_RANKS_COMPLETE_PANEL.csv',rank_rows)
    write_table(dir/'PAIRED_PROPOSED_VS_12_WILCOXON_HOLM_CLIFF.csv',paired)
    summary={'protocol_id':CFG['protocol_id'],'rules':'Per dataset average over three complete 5-fold classifier results; Friedman full 13-method complete panel; pairwise per method common complete datasets',
             'global_tests_count':len(tests),'computed_full_panel_tests':sum(r['status']=='COMPUTED' for r in tests),
             'paired_test_count':len(paired),'computed_pairwise':sum(r['status']=='COMPUTED' for r in paired),
             'caution':'Exploratory 2-sided Wilcoxon Holm; Cliffs delta descriptive independent distribution effect size, NOT a paired estimate.'}
    save_json(dir/'STATISTICS_AUDIT_SUMMARY.json',summary)
    print('STATS_DONE',summary,flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--quality-fold',nargs=2,metavar=('DATASET','FOLD'))
    g.add_argument('--quality-all',action='store_true')
    g.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.quality_fold:quality_fold(a.quality_fold[0],int(a.quality_fold[1]))
    if a.quality_all:quality_all()
    if a.summarize:
        stability_tables();aggregate_quality();statistical_tables()
