"""Manifest-led dataset ingestion for ARRAY final harmonized 18-dataset benchmark.

No dataset-specific silent fallbacks. Original feature identities and categorical
roles are verified before any train/test split. Rare class pruning is performed
once on the full labelled dataset before outer CV (label-only criterion).
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.preprocessing import LabelEncoder

@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    source_sha256: str
    missing: list[str]
    excluded: list[str]
    categorical: list[str]
    numerical: list[str]
    dropped_classes: dict[str,int]
    before_count: int
    before_nclasses: int
    expected_raw_features: int

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<21),b''):h.update(chunk)
    return h.hexdigest()

def load_dataset(name,spec,base,min_count=5):
    p=Path(base)/spec['file']
    if not p.is_file():raise FileNotFoundError(f'Missing {name}: {p}')
    if p.suffix.lower()=='.mat':
        mat=loadmat(p)
        xkey=next((x for x in mat if x.lower()==spec.get('mat_x','X').lower()),None)
        ykey=next((x for x in mat if x.lower()==spec.get('mat_y','Y').lower()),None)
        if xkey is None or ykey is None:raise ValueError(f'MAT keys not found: {p}')
        Xraw=mat[xkey]
        if hasattr(Xraw,'toarray'):Xraw=Xraw.toarray()
        Xraw=np.asarray(Xraw)
        y=np.asarray(mat[ykey]).reshape(-1)
        if Xraw.ndim!=2 or len(y)!=Xraw.shape[0]:raise ValueError(f'{name} MAT shape mismatch')
        X=pd.DataFrame(Xraw,columns=[f'Gene_{i}' for i in range(Xraw.shape[1])])
    else:
        df=pd.read_excel(p) if p.suffix.lower() in ('.xlsx','.xls') else pd.read_csv(p)
        df.columns=df.columns.map(str)
        target=spec.get('target','class')
        if target not in df:raise ValueError(f'{name}: target absent {target}')
        y=df[target].to_numpy()
        X=df.drop(columns=[target]).copy()
    X.columns=X.columns.map(str)
    X=X.replace('?',np.nan)
    excluded=list(map(str,spec.get('drop_columns',[])))
    unknown=set(excluded)-set(X.columns)
    if unknown:raise ValueError(f'{name}: identifier columns absent: {unknown}')
    X=X.drop(columns=excluded)
    if X.columns.duplicated().any():raise ValueError(f'{name}: duplicate feature columns')
    if X.shape[1]!=int(spec['expected_raw_features']):raise ValueError(f'{name}: expected raw feature count {spec["expected_raw_features"]}, got {X.shape[1]}')
    valid=~pd.isna(y)
    X=X.loc[valid].reset_index(drop=True)
    y=np.asarray(y)[valid]
    # Explicit roles; no data-dependent heuristic that silently treats integer-coded
    # continuous features as categorical. A single explicit '*' means all nominal.
    cat_cfg=list(map(str,spec.get('categorical_columns',[])))
    if cat_cfg==['*']:cat=list(X.columns)
    else:
        if not set(cat_cfg).issubset(set(X.columns)):
            raise ValueError(f'{name}: configured categorical feature absent: {set(cat_cfg)-set(X.columns)}')
        cat=cat_cfg + [c for c in X.columns if c not in cat_cfg and
                       (pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c]))]
    cat=list(dict.fromkeys(cat))
    num=[c for c in X.columns if c not in cat]
    if not num and not cat:raise ValueError(f'{name} empty X')
    for c in num:
        if pd.api.types.is_numeric_dtype(X[c]):
            continue
        z=pd.to_numeric(X[c],errors='coerce')
        # 'coerce' allowed only documented missing markers, not unknown text.
        if (X[c].notna() & z.isna()).any():
            bad=X.loc[X[c].notna()&z.isna(),c].drop_duplicates().head(3).tolist()
            raise ValueError(f'{name}: unrecognized numeric tokens {c}: {bad}')
        X[c]=z.astype(float)
    for c in cat:
        X[c]=X[c].astype(object)
    orig_classes=int(pd.Series(y).nunique())
    original_n=len(y)
    labs,counts=np.unique(y,return_counts=True)
    dropped={str(a):int(n) for a,n in zip(labs,counts) if n<min_count}
    permitted=set(x for x,n in zip(labs,counts) if n>=min_count)
    keep=np.array([label in permitted for label in y],dtype=bool)
    X=X.loc[keep].reset_index(drop=True)
    y=LabelEncoder().fit_transform(np.asarray(y)[keep].astype(str))
    if len(np.unique(y))<2 or np.min(np.bincount(y))<5:
        raise ValueError(f'{name}: not compatible with 5 folds after class pruning')
    return Dataset(name,X,y,sha256(p),list(X.columns[X.isna().all()]),excluded,
                   cat,num,dropped,original_n,orig_classes,X.shape[1])
