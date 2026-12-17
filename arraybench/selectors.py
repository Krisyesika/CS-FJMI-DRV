"""Selector adapters for the 13 feature selection methods used in the benchmark.

Native class subsets and the optional round-robin exact-union-k evaluation
adapter are documented separately. No baseline scoring formula is modified.
"""
from __future__ import annotations
import numpy as np
from methods.csfitfs import CSFITFS
from methods.csmrmrmc import CSMRmRMC
from methods.csrrwfs import CSRRWFS
from methods.csfjmi_drv import cs_fjmi_drv_select
from arraybench.minrank_equal_class import minrank_equal_class_1_0

METHODS = ('CS-FJMI-DRV','CSFITFS','CSMRmRMC','CSRRWFS','CMIM','FH','FJMI','FJMIIV','FJMIUR','JMI','MIFS','MIM','mRMR')


def _to_int(x):
    return int(x.item() if hasattr(x,'item') else x)


def _class_lists(d):
    return {str(_to_int(k)): [int(v) for v in np.asarray(seq).tolist()] for k,seq in d.items()}


def round_robin_exact_k(per_class: dict, k: int) -> list[int]:
    """Documented evaluation adapter; NOT a native selection algorithm.

    Iterates class ordered prefixes in ascending class order, collecting each
    previously unseen feature until exactly k unique features are reached.
    """
    if k < 1: raise ValueError('k must be positive')
    # Compatibility for the nine ORIGINAL global selector rankings.
    # This changes only how their native ranking is truncated for an
    # ADAPTED exact-k benchmark, never their native fit or stopping rule.
    if set(per_class)=={'global'}:
        ranked=[int(v) for v in per_class['global']]
        if len(set(ranked))!=len(ranked):
            raise ValueError('Global native ranking contains duplicate features')
        if len(ranked)<k:
            raise ValueError(f'Exact-k adapter found only {len(ranked)} unique features, requested {k}')
        return sorted(ranked[:k])
    ordered_classes=sorted(per_class, key=lambda s: int(s))
    pools=[list(per_class[c]) for c in ordered_classes]
    picked=[]; seen=set()
    depth=0
    while len(picked) < k and any(depth < len(z) for z in pools):
        for z in pools:
            if depth < len(z) and z[depth] not in seen:
                seen.add(z[depth]); picked.append(int(z[depth]))
                if len(picked)==k: break
        depth+=1
    if len(picked) != k:
        raise ValueError(f'Exact-k adapter found only {len(picked)} unique features, requested {k}')
    return sorted(picked)


def fit_selector(method: str, Xtr: np.ndarray, ytr: np.ndarray,
                 categorical_indices: list[int], numerical_indices: list[int],
                 config: dict, target_k: int|None=None) -> dict:
    d=Xtr.shape[1]
    params=config.get('selectors',{})
    native_budget=min(int(params.get('per_class_budget', 10)), d)
    # The experimental exact-k request must NOT enlarge the underlying per-class
    # native budget. A shortfall is an honest infeasible task, not a reason to
    # alter CS-FJMI-DRV, CSFITFS, CSMRmRMC or CSRRWFS.
    fit_budget = native_budget
    if method == 'CS-FJMI-DRV':
        # Core functions of the CS-FJMI-DRV v2.1 implementation (methods/csfjmi_drv.py).
        # Preserve the configured original native stop mode (none in manuscript arm, adaptive only in ablation).
        # The exact-k adapter only truncates the resulting classwise ranking.
        u, per, stop = cs_fjmi_drv_select(Xtr,ytr,n_feats_per_class=fit_budget,
                    gamma=float(params.get('gamma',1.0)),rm_mode=params.get('rm_mode','average'),
                    stop_mode=params.get('stop_mode','adaptive'),
                    delta=float(params.get('delta',.01)))
        per = _class_lists(per)
        native = sorted(set(int(v) for c in per.values() for v in c))
        diag={'stop_info':stop, 'source':'notebook_v2.1_core'}
    elif method == 'CSFITFS':
        model = CSFITFS(n_features=fit_budget,categorical_features=categorical_indices,
                        constant_policy=params.get('csfitfs_constant_policy','error'))
        model.fit(Xtr,ytr)
        per = _class_lists(model.select()); native=sorted(set(int(v) for c in per.values() for v in c))
        diag={'source':'branch_A','diagnostics': model.diagnostics_}
    elif method == 'CSMRmRMC':
        model = CSMRmRMC(n_features=fit_budget,discretization='quantile',
                         n_bins=int(params.get('csmrmrmc_bins',5)),continuous_features=numerical_indices)
        model.fit(Xtr,ytr)
        per=_class_lists(model.select()); native=sorted(set(int(v) for c in per.values() for v in c))
        diag={'source':'branch_B','discretization':'train-only quantile for continuous columns'}
    elif method == 'CSRRWFS':
        model = CSRRWFS(n_features=fit_budget,radius=float(params.get('csrrwfs_radius',.15)),
                        scale=bool(params.get('csrrwfs_internal_scale', True)),rrw_zero_policy=params.get('rrw_zero_policy','raise'))
        model.fit(Xtr,ytr)
        per=_class_lists(model.select()); native=sorted(set(int(v) for c in per.values() for v in c))
        diag={'source':'branch_C','diagnostics': model.diagnostics_}
    elif method in ('CMIM','FH','FJMI','FJMIIV','FJMIUR','JMI','MIFS','MIM','mRMR'):
        # Adapter only; the actual baseline class is verbatim from the notebook.
        from methods import legacy_selectors as L
        classes={'CMIM':L.CMIMFeatureSelector,'FH':L.FHFeatureSelector,
                 'FJMI':L.FJMIFeatureSelector,'FJMIIV':L.FJMIIVFeatureSelector,
                 'FJMIUR':L.FJMIURFeatureSelector,'JMI':L.JMIFeatureSelector,
                 'MIFS':L.MIFSFeatureSelector,'MIM':L.MIMFeatureSelector,
                 'mRMR':L.MRMRFeatureSelector}
        # Historical original ratio=0.5 for classic k-based filters.
        # Warning: on 2308-dimensional SRBCT this is ~1154 features, costly.
        # Never silently substitute a 10-feature cap.
        if method in ('CMIM','FH','JMI','MIFS','MIM','mRMR'):
            max_keep=int(np.ceil(d * float(params.get('legacy_ratio', 0.5)))) if target_k is None else int(target_k)
            model=classes[method](ratio=min(1.0,max(1,max_keep)/d))
        else:
            model=classes[method]()
        model.fit(Xtr,ytr)
        native=[int(i) for i in np.asarray(model.selected_indices_).reshape(-1).tolist()]
        # Native FJMI variants do not guarantee exact k; preserve that fact.
        if len(native)==0:raise ValueError(f'{method} selected zero features')
        if len(set(native))!=len(native):raise ValueError(f'{method} selected duplicate features')
        per={'global':list(native)}
        diag={'source':'original_notebook_class','budget_note':
              ('historical 50% selection ratio from original notebooks' if method in ('CMIM','FH','JMI','MIFS','MIM','mRMR')
               else 'native self-termination of original notebook class')}
    else:
        raise KeyError(f'Unknown method: {method}; supported {METHODS}')
    result={'per_class':per, 'native_union':native,'native_count':len(native),'diagnostics':diag}
    if target_k is not None:
        if target_k > d: raise ValueError(f'target_k={target_k} exceeds d={d}')
        adapter=config.get('exact_k_adapter','round_robin_exact_k_from_existing_arraybench_selectors')
        if adapter=='minrank_equal_class_1.0':
            if set(per)=={'global'}:
                # Original globally ranked methods: their prefix has no class list.
                result['selected']=round_robin_exact_k(per,target_k)
                result['selection_policy']='matched_global_native_ranking_prefix'
            else:
                try:
                    result['selected']=minrank_equal_class_1_0(per,target_k)
                except ValueError as exc:
                    if str(exc).startswith('Only ') and ' unique classwise ranking candidates' in str(exc):
                        raise ValueError('Exact-k adapter found only '+str(exc)[5:]) from exc
                    raise
                result['selection_policy']='matched_minrank_equal_class_1.0'
        elif adapter=='round_robin_exact_k_from_existing_arraybench_selectors':
            result['selected']=round_robin_exact_k(per,target_k)
            result['selection_policy']='matched_round_robin_evaluation_adapter'
        else:
            raise ValueError(f'Unrecognized versioned adapter: {adapter}')
    else:
        result['selected']=native
        result['selection_policy']='native_union_evaluation_adapter'
    if not result['selected']:
        raise ValueError('Selector returned zero features')
    if min(result['selected']) < 0 or max(result['selected']) >= d:
        raise ValueError('Invalid selected feature index')
    return result
