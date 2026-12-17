"""Fit one shared, auditable outer-train preprocessing and feature mask.

Ordinal labels are never inferred via numeric unique-count heuristics.
Nominal columns explicitly declared by dataset manifest are one-hot encoded.
For CS methods, one-hot columns count individually as selected features.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder

@dataclass
class ProcessedFold:
    train_scaled: np.ndarray
    test_scaled: np.ndarray
    train_unscaled: np.ndarray
    names: list[str]
    categorical_idx: list[int]
    numerical_idx: list[int]
    details: dict


def fit_fold(dataset,train_idx,test_idx,variant='common'):
    Xtr=dataset.X.iloc[train_idx]
    Xte=dataset.X.iloc[test_idx]
    # Deterministic order: numerical columns (original source order), then
    # categorical columns in original source order, one-hot lexical categories.
    catset=set(dataset.categorical)
    cat=[c for c in dataset.X.columns if c in catset]
    num=[c for c in dataset.X.columns if c not in catset]
    # Vectorised all-missing detection is vital on 11,340-feature CLL.
    missing_cols=list(Xtr.columns[Xtr.isna().all(axis=0)])
    num=[c for c in num if c not in missing_cols]
    cat=[c for c in cat if c not in missing_cols]
    numeric_train=[];numeric_test=[];names=[];num_idx=[];cat_idx=[]
    categorical_vocab={}
    if num:
        # Impute thousands of gene-expression columns as one matrix. Fitting
        # thousands of separate sklearn imputers is prohibitively expensive.
        num_imp=SimpleImputer(strategy='median',keep_empty_features=True)
        nt=num_imp.fit_transform(Xtr[num])
        nv=num_imp.transform(Xte[num])
        if nt.shape[1]!=len(num):raise ValueError('Numeric imputer changed column schema')
        numeric_train.append(nt);numeric_test.append(nv)
        names.extend(num)
        num_idx.extend(range(len(num)))
    for c in cat:
        imp=SimpleImputer(strategy='most_frequent',keep_empty_features=True)
        # Canonicalize category type to string to prevent mixed-type sorting errors,
        # using a unique token for missing values only inside an imputer.
        tr=Xtr[[c]].copy().astype('object')
        te=Xte[[c]].copy().astype('object')
        tr[c]=tr[c].map(lambda x: str(x) if pd.notna(x) else np.nan)
        te[c]=te[c].map(lambda x: str(x) if pd.notna(x) else np.nan)
        # sklearn's most_frequent fails when all values missing; already excluded.
        tr_imp=imp.fit_transform(tr)
        te_imp=imp.transform(te)
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64)
        xa=enc.fit_transform(tr_imp)
        xb=enc.transform(te_imp)
        classes=[str(v) for v in enc.categories_[0]]
        categorical_vocab[c]=classes
        if xa.shape[1]!=len(classes):raise ValueError(f'{c}: category dimension mismatch')
        for value in classes:
            names.append(f'{c}=={value}')
            cat_idx.append(len(names)-1)
        numeric_train.append(xa);numeric_test.append(xb)
    if not numeric_train:raise ValueError('No feature remains after empty filtering')
    Xt=np.concatenate(numeric_train,axis=1).astype(np.float64)
    Xv=np.concatenate(numeric_test,axis=1).astype(np.float64)
    if Xt.shape[1]!=len(names):raise ValueError('Name count mismatch')
    if not np.isfinite(Xt).all() or not np.isfinite(Xv).all():raise ValueError('Nonfinite post-imputation')
    # Zero-variance computed on outer TRAIN only. Do not remove near-constant
    # features with an undocumented epsilon or dataset-level global transform.
    mask=(Xt.max(axis=0)>Xt.min(axis=0))
    if not mask.any():raise ValueError('ALL_CONSTANT_OUTER_TRAIN')
    deleted=[names[i] for i in range(len(names)) if not mask[i]]
    remap={j:i for i,j in enumerate(np.flatnonzero(mask))}
    kept=[names[i] for i in np.flatnonzero(mask)]
    cat_idx=[remap[i] for i in cat_idx if i in remap]
    num_idx=[remap[i] for i in num_idx if i in remap]
    Xt=Xt[:,mask]; Xv=Xv[:,mask]
    scaler=MinMaxScaler(clip=False)
    Xscaled=scaler.fit_transform(Xt)
    Xtest=scaler.transform(Xv)
    if not (np.isfinite(Xscaled).all() and np.isfinite(Xtest).all()):
        raise ValueError('Nonfinite after MinMax scaling')
    column_map={c:[] for c in dataset.X.columns}
    for n in kept:
        if n in column_map:column_map[n].append(n)
        else:
            base=n.split('==',1)[0]
            if base not in column_map:raise ValueError('Unrecognized transformed feature '+n)
            column_map[base].append(n)
    details={'original_raw_features':dataset.X.shape[1],'original_columns':list(dataset.X.columns),
             'discarded_all_missing_outer_train':missing_cols,
             'discarded_constant_after_encoding_outer_train':deleted,
             'nominal_onehot_vocabulary_outer_train':categorical_vocab,
             'pre_filter_encoded_dim':len(names),'post_filter_encoded_dim':len(kept),
             'representation':'each one-hot dummy column counts as 1 selected feature',
             'source_column_to_encoded_features':column_map}
    return ProcessedFold(Xscaled,Xtest,Xt,kept,cat_idx,num_idx,details)
