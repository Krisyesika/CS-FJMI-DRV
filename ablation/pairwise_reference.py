#!/usr/bin/env python3
# CS-FJMI-DRV: reference implementation of the full pairwise fuzzy relation
# Used by ablation/run_approximation.py (approximation-quality study) through
# two functions only:
#   full_pairwise_feature_scores(X, y, ...)  first-feature scores, full n x n relation
#   drv_feature_scores(X, y, ...)            the same scores with representative vectors
# The data loading and evaluation pipeline in the rest of this file belongs to the
# earlier ablation protocol and is not used for the results in this repository.

import os
import time
import warnings
import json
from datetime import datetime
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.io
from scipy import sparse, stats

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import (
    OrdinalEncoder, MinMaxScaler, LabelEncoder, label_binarize
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings("ignore")

# CONFIGURATION

RANDOM_STATE = 42
OUTER_FOLDS  = 5
INNER_FOLDS  = 3

# Default method parameters (varied per ablation)
DEFAULT_GAMMA       = 1.0
DEFAULT_RM_MODE     = 'average'
DEFAULT_TNORM       = 'minimum'
DEFAULT_STOP_MODE   = 'none'
DEFAULT_DELTA       = 0.01
DRV_RATIO           = 0.05
DRV_MIN_K           = 5
DRV_MAX_K           = 50
T_MAX               = 10

TIMESTAMP   = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE = f"Ablation_CS_FJMI_DRV_{TIMESTAMP}.xlsx"
BASE_PATH   = r"dataset"

_EPS = 1e-12
np.random.seed(RANDOM_STATE)

# Dataset map
FILE_MAP = {
    'Lymphoma'  : 'lymphoma.mat',
    'CLL'       : 'CLL-SUB-111.mat',
    'Arrhythmia': 'Arrhythmia2.xlsx',
    'Dermatology': 'dermatology.xlsx',
    'Libras'    : 'LibrasMovement.xlsx',
    'Landsat'   : 'landsatsatellite.xlsx',
    'DryBean'   : 'Dry_Bean_Dataset.xlsx',
    'Optical'   : 'optical_recognition.xlsx',
    'Epileptic' : 'Epileptic_Seizure_Recognition.xlsx',
    'Soybean'   : 'soybeanlarge.xlsx',
    'Wine'      : 'winequality_white.xlsx',
    'Abalone'   : 'abalone.xlsx',
    'Ecoli'     : 'ecoli.xlsx',
    'Hayes'     : 'hayes.xlsx',
    'Leaf'      : 'leaf.xlsx',
    'Heart'     : 'heart_disease.xlsx',
    'Statlog'   : 'statlog.xlsx',
}
TARGET_COLUMNS = {ds: 'class' for ds in FILE_MAP}


# CORE FUZZY FUNCTIONS

def fuzzy_relation_gaussian(feat_vec, reps_vec, gamma=1.0):
    """Per-feature Gaussian fuzzy relation: R_f(x_i, r_j) = exp(-gamma(x_i^f - r_j^f)^2)"""
    diff = feat_vec[:, np.newaxis] - reps_vec[np.newaxis, :]
    return np.exp(-gamma * (diff ** 2))


def fuzzy_entropy(relation_matrix):
    """H(R) = (1/N) sum_i log2(K / |[x_i]_R|)"""
    N, K = relation_matrix.shape
    equiv_sizes = np.clip(np.sum(relation_matrix, axis=1), _EPS, None)
    return max(0.0, float((1.0 / N) * np.sum(np.log2(K / equiv_sizes))))


def fuzzy_mi(rel_f, rel_c, tnorm='minimum'):
    """
    I(F; C) = H(F) + H(C) - H(F,C)
    Joint relation via specified t-norm for combining feature and class relations.
    """
    H_f = fuzzy_entropy(rel_f)
    H_c = fuzzy_entropy(rel_c)
    joint = apply_tnorm(rel_f, rel_c, tnorm)
    H_fc = fuzzy_entropy(joint)
    return max(0.0, H_f + H_c - H_fc)


def apply_tnorm(A, B, tnorm='minimum'):
    """
    Apply t-norm element-wise.
      minimum    : min(a, b)                - Goedel t-norm (largest, conservative)
      product    : a * b                    - product t-norm
      lukasiewicz: max(0, a + b - 1)       - Lukasiewicz t-norm (smallest)
    """
    if tnorm == 'minimum':
        return np.minimum(A, B)
    elif tnorm == 'product':
        return A * B
    elif tnorm == 'lukasiewicz':
        return np.maximum(0.0, A + B - 1.0)
    else:
        raise ValueError(f"Unknown t-norm: {tnorm}")


def update_rm(RM, rel_new, iteration, mode='average'):
    """Update accumulated representative matrix."""
    if mode == 'minimum':
        return np.minimum(RM, rel_new)
    elif mode == 'average':
        return (RM * (iteration - 1) + rel_new) / iteration
    elif mode == 'product':
        return RM * rel_new
    else:
        raise ValueError(f"Unknown RM mode: {mode}")


def should_stop(best_score, prev_score, stop_mode='none', delta=0.01):
    """Evaluate stopping condition."""
    if stop_mode == 'none':
        return False
    elif stop_mode == 'classic':
        return best_score <= prev_score
    elif stop_mode == 'adaptive':
        if prev_score < _EPS:
            return best_score < _EPS
        return best_score < prev_score * (1.0 - delta)
    else:
        raise ValueError(f"Unknown stop mode: {stop_mode}")


# DRV GENERATION

def generate_drv(X, y, target_class, ratio=0.05, min_k=5, max_k=50):
    """Generate class-conditional Dynamic Representative Vectors."""
    X_pos = X[y == target_class]
    X_neg = X[y != target_class]

    def cluster(X_sub, mk):
        n = len(X_sub)
        k = max(min_k, min(int(n * ratio), mk))
        if n <= k:
            return X_sub
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE,
                             n_init='auto', batch_size=min(256, n))
        km.fit(X_sub)
        return km.cluster_centers_

    reps_pos = cluster(X_pos, max_k)
    reps_neg = cluster(X_neg, max_k)
    R   = np.vstack([reps_pos, reps_neg])
    y_R = np.concatenate([np.ones(len(reps_pos)), np.zeros(len(reps_neg))])
    return R, y_R


# CS-FJMI-DRV SELECTOR (parameterized for ablation)

def cs_fjmi_drv_select(X_train, y_train,
                       t_max=10, gamma=1.0,
                       rm_mode='average', tnorm_eval='minimum',
                       stop_mode='none', delta=0.01):
    """
    Full CS-FJMI-DRV with parameterized:
      - gamma:      kernel bandwidth
      - rm_mode:    RM update strategy (minimum/average/product)
      - tnorm_eval: t-norm for candidate evaluation (minimum/product/lukasiewicz)
      - stop_mode:  stopping rule (none/classic/adaptive)
      - delta:      relative improvement threshold for adaptive stopping
    
    Returns: (selected_features_list, n_features_selected)
    """
    X = np.nan_to_num(np.asarray(X_train, dtype=float))
    y = np.asarray(y_train, dtype=int)

    valid_mask    = np.var(X, axis=0) > 1e-9
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return [0], 1

    X_clean    = X[:, valid_indices]
    n_features = X_clean.shape[1]
    classes    = np.unique(y)

    selected_per_class = {}

    for c in classes:
        n_c = np.sum(y == c)
        if n_c < DRV_MIN_K:
            top3 = np.argsort(np.var(X_clean, axis=0))[-min(3, n_features):]
            selected_per_class[int(c)] = [valid_indices[i] for i in top3]
            continue

        # DRV
        R, y_R = generate_drv(X_clean, y, c,
                              ratio=DRV_RATIO, min_k=DRV_MIN_K, max_k=DRV_MAX_K)
        K = R.shape[0]

        # Class relation (binary OVR)
        y_binary = (y == c).astype(float)
        Rel_C = np.zeros((len(X_clean), K))
        for j, lj in enumerate(y_R):
            Rel_C[:, j] = (y_binary == lj).astype(float)

        # Precompute feature relations
        Rel_F = [fuzzy_relation_gaussian(X_clean[:, i], R[:, i], gamma=gamma)
                 for i in range(n_features)]

        # First feature: argmax I(F; C) using the EVALUATION t-norm
        first_scores = np.array([
            fuzzy_mi(Rel_F[i], Rel_C, tnorm=tnorm_eval)
            for i in range(n_features)
        ])
        best_idx = int(np.argmax(first_scores))
        S      = [best_idx]
        S_mask = np.zeros(n_features, dtype=bool)
        S_mask[best_idx] = True
        RM = Rel_F[best_idx].copy()
        prev_score = first_scores[best_idx]

        # Iterative selection
        target_k = min(t_max, n_features)
        for iteration in range(2, target_k + 1):
            best_score = -np.inf
            best_cand  = -1

            for i in range(n_features):
                if S_mask[i]:
                    continue
                # Candidate evaluation: t-norm between candidate and RM
                Rel_joint = apply_tnorm(Rel_F[i], RM, tnorm=tnorm_eval)
                score     = fuzzy_mi(Rel_joint, Rel_C, tnorm=tnorm_eval)
                if score > best_score:
                    best_score = score
                    best_cand  = i

            if best_cand == -1:
                break

            if should_stop(best_score, prev_score,
                           stop_mode=stop_mode, delta=delta):
                break

            S.append(best_cand)
            S_mask[best_cand] = True
            RM = update_rm(RM, Rel_F[best_cand], iteration=iteration, mode=rm_mode)
            prev_score = best_score

        selected_per_class[int(c)] = [valid_indices[i] for i in S]

    selected_union = sorted(set(
        f for fs in selected_per_class.values() for f in fs
    ))
    if not selected_union:
        selected_union = [int(valid_indices[0])]

    return selected_union, len(selected_union)


# FULL PAIRWISE FJMI (for Ablation 5: Approximation Quality)

def full_pairwise_feature_scores(X, y, gamma=1.0, max_features=None):
    """
    Compute I(f; C) for each feature using FULL NxN pairwise relations.
    Used as ground truth for Spearman rank correlation in Ablation 5.
    
    WARNING: O(N^2) per feature - only feasible for small datasets.
    Skips datasets with N > 2000 to avoid timeout.
    
    Returns: array of MI scores per feature, or None if skipped.
    """
    X = np.nan_to_num(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=int)
    N, d = X.shape

    if N > 2000:
        return None  # Skip large datasets

    if max_features is not None:
        d = min(d, max_features)

    # Full NxN class relation
    Rel_C_full = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            Rel_C_full[i, j] = 1.0 if y[i] == y[j] else 0.0

    scores = np.zeros(d)
    for f_idx in range(d):
        # Full NxN feature relation
        diff = X[:, f_idx][:, np.newaxis] - X[:, f_idx][np.newaxis, :]
        Rel_F_full = np.exp(-gamma * (diff ** 2))

        H_f  = fuzzy_entropy(Rel_F_full)
        H_c  = fuzzy_entropy(Rel_C_full)
        H_fc = fuzzy_entropy(np.minimum(Rel_F_full, Rel_C_full))
        scores[f_idx] = max(0.0, H_f + H_c - H_fc)

    return scores


def drv_feature_scores(X, y, gamma=1.0, max_features=None):
    """
    Compute I(f; C) for each feature using DRV-based relations (prototype-induced).
    Uses global DRV (not class-specific) for fair comparison with full pairwise.
    """
    X = np.nan_to_num(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=int)
    N, d = X.shape

    if max_features is not None:
        d = min(d, max_features)

    # Generate global DRV (all classes combined, then per-class reps)
    classes = np.unique(y)
    reps_list, y_reps_list = [], []
    for c in classes:
        X_c = X[y == c]
        n_c = len(X_c)
        k = max(DRV_MIN_K, min(int(n_c * DRV_RATIO), DRV_MAX_K))
        if n_c <= k:
            reps_list.append(X_c)
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE,
                                 n_init='auto', batch_size=min(256, n_c))
            km.fit(X_c)
            reps_list.append(km.cluster_centers_)
        y_reps_list.append(np.full(len(reps_list[-1]), c))

    R   = np.vstack(reps_list)
    y_R = np.concatenate(y_reps_list)
    K   = len(R)

    # Class relation NxK
    Rel_C = np.zeros((N, K))
    for j in range(K):
        Rel_C[:, j] = (y == y_R[j]).astype(float)

    scores = np.zeros(d)
    for f_idx in range(d):
        Rel_F = fuzzy_relation_gaussian(X[:, f_idx], R[:, f_idx], gamma=gamma)
        scores[f_idx] = fuzzy_mi(Rel_F, Rel_C, tnorm='minimum')

    return scores


# LIGHTWEIGHT CLASSIFIER EVALUATION

class FixedColumnSelector(TransformerMixin, BaseEstimator):
    def __init__(self, idx=None): self.idx = idx
    def fit(self, X, y=None): return self
    def transform(self, X):
        if self.idx is None or len(self.idx) == 0:
            return np.empty((len(X), 0))
        return X[:, self.idx]


def detect_column_roles(X_df):
    cat_cols = X_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = []
    for c in X_df.columns:
        if c in cat_cols:
            continue
        is_int = False
        if pd.api.types.is_integer_dtype(X_df[c]):
            is_int = True
        elif pd.api.types.is_float_dtype(X_df[c]):
            v = X_df[c].dropna()
            if len(v) > 0 and np.all(np.mod(v, 1) == 0):
                is_int = True
        if is_int and X_df[c].nunique() < 20:
            cat_cols.append(c)
        else:
            num_cols.append(c)
    return num_cols, cat_cols


def evaluate_features(X_df, y, selected_indices, outer_folds=5, inner_folds=3):
    """
    Evaluate selected features using Random Forest only (ablation uses 1 classifier).
    Returns: dict with macro-F1, balanced accuracy, MCC (mean +/- std).
    """
    cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=RANDOM_STATE)
    f1s, bas, mccs = [], [], []

    for train_idx, test_idx in cv.split(X_df, y):
        X_tr, X_te = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        num_cols, cat_cols = detect_column_roles(X_tr)
        transformers = [('num', Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('scl', MinMaxScaler())
        ]), num_cols)]
        if cat_cols:
            transformers.append(('cat', Pipeline([
                ('imp', SimpleImputer(strategy='most_frequent')),
                ('ord', OrdinalEncoder(handle_unknown='use_encoded_value',
                                       unknown_value=-1))
            ]), cat_cols))
        preprocessor = ColumnTransformer(transformers, remainder='drop')

        pipe = Pipeline([
            ('pre', preprocessor),
            ('sel', FixedColumnSelector(selected_indices)),
            ('clf', RandomForestClassifier(
                n_estimators=100, class_weight='balanced',
                random_state=RANDOM_STATE, n_jobs=-1
            ))
        ])

        try:
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            f1s.append(f1_score(y_te, y_pred, average='macro', zero_division=0))
            bas.append(balanced_accuracy_score(y_te, y_pred))
            mccs.append(matthews_corrcoef(y_te, y_pred))
        except Exception:
            f1s.append(np.nan)
            bas.append(np.nan)
            mccs.append(np.nan)

    def safe_stats(arr):
        clean = [x for x in arr if not np.isnan(x)]
        if not clean:
            return np.nan, np.nan
        return np.mean(clean), np.std(clean)

    f1_m, f1_s   = safe_stats(f1s)
    ba_m, ba_s   = safe_stats(bas)
    mcc_m, mcc_s = safe_stats(mccs)

    return {
        'F1_mean': f1_m, 'F1_std': f1_s,
        'BA_mean': ba_m, 'BA_std': ba_s,
        'MCC_mean': mcc_m, 'MCC_std': mcc_s,
    }


# DATA LOADING

def prune_rare_classes(X_df, y, min_count=2):
    counts = Counter(y)
    valid  = {c for c, n in counts.items() if n >= min_count}
    mask   = np.isin(y, list(valid))
    return X_df.loc[mask].reset_index(drop=True), y[mask]


def load_dataset(ds_name, filename):
    filepath = os.path.join(BASE_PATH, filename)
    if not os.path.exists(filepath):
        return None, None

    if filename.endswith('.mat'):
        try:
            mat = scipy.io.loadmat(filepath)
        except Exception:
            return None, None
        X_raw, y_raw = None, None
        for key in mat:
            if key.upper() == 'X': X_raw = mat[key]
            if key.upper() == 'Y': y_raw = mat[key]
        if X_raw is None:
            keys = [k for k in mat if not k.startswith('__')]
            if len(keys) >= 2:
                X_raw, y_raw = mat[keys[0]], mat[keys[1]]
        if X_raw is None or y_raw is None:
            return None, None
        if y_raw.ndim > 1:
            y_raw = y_raw.flatten()
        X_df = pd.DataFrame(X_raw, columns=[f"Gene_{i}" for i in range(X_raw.shape[1])])
        if not np.issubdtype(y_raw.dtype, np.number):
            y_raw = LabelEncoder().fit_transform(y_raw)
    else:
        df = pd.read_excel(filepath)
        df.columns = df.columns.astype(str)
        target = TARGET_COLUMNS.get(ds_name, 'class')
        if target not in df.columns:
            return None, None
        df = df.replace('?', np.nan).dropna(subset=[target])
        y_raw = df[target].values
        X_df  = df.drop(columns=[target]).apply(pd.to_numeric, errors='coerce')
        if not np.issubdtype(y_raw.dtype, np.number):
            y_raw = LabelEncoder().fit_transform(y_raw.astype(str))

    X_df, y_raw = prune_rare_classes(X_df, y_raw)
    if len(np.unique(y_raw)) < 2:
        return None, None

    return X_df, y_raw


def preprocess_for_fs(X_df, y):
    """Preprocess: impute + scale, return numpy array ready for feature selection."""
    num_cols, cat_cols = detect_column_roles(X_df)
    transformers = [('num', Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', MinMaxScaler())
    ]), num_cols)]
    if cat_cols:
        transformers.append(('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ord', OrdinalEncoder(handle_unknown='use_encoded_value',
                                   unknown_value=-1))
        ]), cat_cols))
    preprocessor = ColumnTransformer(transformers, remainder='drop')
    X_trans = preprocessor.fit_transform(X_df, y)
    if sparse.issparse(X_trans):
        X_trans = X_trans.toarray()
    return X_trans


# ABLATION 1: RM UPDATE STRATEGY

def run_ablation_rm_mode(datasets):
    """Compare RM update strategies: minimum, average, product."""
    print("\n" + "=" * 70)
    print("  ABLATION 1: RM Update Strategy (minimum / average / product)")
    print("=" * 70)

    rm_modes = ['minimum', 'average', 'product']
    results = []

    for ds_name, (X_df, y) in datasets.items():
        print(f"\n  [{ds_name}]")
        X_trans = preprocess_for_fs(X_df, y)

        for mode in rm_modes:
            t0 = time.time()
            sel, n_sel = cs_fjmi_drv_select(
                X_trans, y, t_max=T_MAX, gamma=DEFAULT_GAMMA,
                rm_mode=mode, tnorm_eval=DEFAULT_TNORM,
                stop_mode=DEFAULT_STOP_MODE, delta=DEFAULT_DELTA
            )
            fs_time = time.time() - t0

            metrics = evaluate_features(X_df, y, sel)
            row = {
                'Dataset': ds_name,
                'RM_Mode': mode,
                'N_Features': n_sel,
                'FS_Time_s': round(fs_time, 3),
                **metrics
            }
            results.append(row)
            print(f"    {mode:10s} | F1={metrics['F1_mean']*100:.2f}+/-{metrics['F1_std']*100:.2f} "
                  f"| #feat={n_sel} | {fs_time:.1f}s")

    return pd.DataFrame(results)


# ABLATION 2: T-NORM FOR CANDIDATE EVALUATION

def run_ablation_tnorm(datasets):
    """Compare t-norms for candidate evaluation: minimum, product, lukasiewicz."""
    print("\n" + "=" * 70)
    print("  ABLATION 2: T-norm Candidate Evaluation (min / product / lukasiewicz)")
    print("=" * 70)

    tnorms = ['minimum', 'product', 'lukasiewicz']
    results = []

    for ds_name, (X_df, y) in datasets.items():
        print(f"\n  [{ds_name}]")
        X_trans = preprocess_for_fs(X_df, y)

        for tn in tnorms:
            t0 = time.time()
            sel, n_sel = cs_fjmi_drv_select(
                X_trans, y, t_max=T_MAX, gamma=DEFAULT_GAMMA,
                rm_mode=DEFAULT_RM_MODE, tnorm_eval=tn,
                stop_mode=DEFAULT_STOP_MODE, delta=DEFAULT_DELTA
            )
            fs_time = time.time() - t0

            metrics = evaluate_features(X_df, y, sel)
            row = {
                'Dataset': ds_name,
                'T_norm': tn,
                'N_Features': n_sel,
                'FS_Time_s': round(fs_time, 3),
                **metrics
            }
            results.append(row)
            print(f"    {tn:13s} | F1={metrics['F1_mean']*100:.2f}+/-{metrics['F1_std']*100:.2f} "
                  f"| #feat={n_sel} | {fs_time:.1f}s")

    return pd.DataFrame(results)


# ABLATION 3: STOPPING RULE

def run_ablation_stopping(datasets):
    """Compare stopping rules: none, classic, adaptive (delta=0.01)."""
    print("\n" + "=" * 70)
    print("  ABLATION 3: Stopping Rule (none / classic / adaptive)")
    print("=" * 70)

    stop_configs = [
        ('none',     0.0),
        ('classic',  0.0),
        ('adaptive', 0.005),
        ('adaptive', 0.01),
        ('adaptive', 0.02),
    ]
    results = []

    for ds_name, (X_df, y) in datasets.items():
        print(f"\n  [{ds_name}]")
        X_trans = preprocess_for_fs(X_df, y)

        for smode, sdelta in stop_configs:
            label = smode if smode != 'adaptive' else f"adaptive(delta={sdelta})"

            t0 = time.time()
            sel, n_sel = cs_fjmi_drv_select(
                X_trans, y, t_max=T_MAX, gamma=DEFAULT_GAMMA,
                rm_mode=DEFAULT_RM_MODE, tnorm_eval=DEFAULT_TNORM,
                stop_mode=smode, delta=sdelta
            )
            fs_time = time.time() - t0

            metrics = evaluate_features(X_df, y, sel)
            row = {
                'Dataset': ds_name,
                'Stop_Mode': label,
                'N_Features': n_sel,
                'FS_Time_s': round(fs_time, 3),
                **metrics
            }
            results.append(row)
            print(f"    {label:20s} | F1={metrics['F1_mean']*100:.2f}+/-{metrics['F1_std']*100:.2f} "
                  f"| #feat={n_sel} | {fs_time:.1f}s")

    return pd.DataFrame(results)


# ABLATION 4: GAMMA SENSITIVITY

def run_ablation_gamma(datasets):
    """Evaluate sensitivity to kernel bandwidth gamma in {0.1, 0.5, 1.0, 2.0, 5.0}."""
    print("\n" + "=" * 70)
    print("  ABLATION 4: Gamma Sensitivity (0.1, 0.5, 1.0, 2.0, 5.0)")
    print("=" * 70)

    gammas = [0.1, 0.5, 1.0, 2.0, 5.0]
    results = []

    for ds_name, (X_df, y) in datasets.items():
        print(f"\n  [{ds_name}]")
        X_trans = preprocess_for_fs(X_df, y)

        for g in gammas:
            t0 = time.time()
            sel, n_sel = cs_fjmi_drv_select(
                X_trans, y, t_max=T_MAX, gamma=g,
                rm_mode=DEFAULT_RM_MODE, tnorm_eval=DEFAULT_TNORM,
                stop_mode=DEFAULT_STOP_MODE, delta=DEFAULT_DELTA
            )
            fs_time = time.time() - t0

            metrics = evaluate_features(X_df, y, sel)
            row = {
                'Dataset': ds_name,
                'Gamma': g,
                'N_Features': n_sel,
                'FS_Time_s': round(fs_time, 3),
                **metrics
            }
            results.append(row)
            print(f"    gamma={g:<4} | F1={metrics['F1_mean']*100:.2f}+/-{metrics['F1_std']*100:.2f} "
                  f"| #feat={n_sel} | {fs_time:.1f}s")

    return pd.DataFrame(results)


# ABLATION 5: APPROXIMATION QUALITY (Spearman Rank Correlation)

def run_ablation_approx_quality(datasets):
    """
    Spearman rank correlation between prototype-induced and full pairwise
    feature MI scores. Only runs on datasets with N <= 2000.
    """
    print("\n" + "=" * 70)
    print("  ABLATION 5: Approximation Quality (Spearman rho, DRV vs Full Pairwise)")
    print("=" * 70)

    results = []

    for ds_name, (X_df, y) in datasets.items():
        N = len(y)
        d = X_df.shape[1]

        if N > 2000:
            print(f"\n  [{ds_name}] SKIPPED (N={N} > 2000, O(N^2) infeasible)")
            results.append({
                'Dataset': ds_name, 'N': N, 'D': d,
                'Spearman_rho': np.nan, 'Spearman_p': np.nan,
                'Top10_Overlap': np.nan, 'Top20_Overlap': np.nan,
                'Note': 'Skipped (N > 2000)'
            })
            continue

        print(f"\n  [{ds_name}] N={N}, D={d}")
        X_trans = preprocess_for_fs(X_df, y)
        max_f = min(d, 500)  # Cap features for tractability

        print(f"    Computing full pairwise scores ({max_f} features)...")
        t0 = time.time()
        scores_full = full_pairwise_feature_scores(X_trans, y, gamma=DEFAULT_GAMMA,
                                                    max_features=max_f)
        t_full = time.time() - t0

        print(f"    Computing DRV-based scores...")
        t0 = time.time()
        scores_drv = drv_feature_scores(X_trans, y, gamma=DEFAULT_GAMMA,
                                         max_features=max_f)
        t_drv = time.time() - t0

        if scores_full is None:
            print(f"    Full pairwise computation failed")
            continue

        # Spearman rank correlation
        rho, p_val = stats.spearmanr(scores_full, scores_drv)

        # Top-k overlap
        rank_full = np.argsort(-scores_full)
        rank_drv  = np.argsort(-scores_drv)
        top10_overlap = len(set(rank_full[:10]) & set(rank_drv[:10])) / 10.0
        top20_overlap = len(set(rank_full[:20]) & set(rank_drv[:20])) / 20.0

        row = {
            'Dataset': ds_name, 'N': N, 'D': min(d, max_f),
            'Spearman_rho': round(rho, 4),
            'Spearman_p': f"{p_val:.2e}",
            'Top10_Overlap': round(top10_overlap, 3),
            'Top20_Overlap': round(top20_overlap, 3),
            'Time_Full_s': round(t_full, 2),
            'Time_DRV_s': round(t_drv, 2),
            'Speedup': round(t_full / max(t_drv, 0.001), 1),
            'Note': ''
        }
        results.append(row)
        print(f"    rho={rho:.4f} (p={p_val:.2e}) | Top-10 overlap={top10_overlap:.1%} "
              f"| Top-20={top20_overlap:.1%} | Full={t_full:.1f}s DRV={t_drv:.1f}s")

    return pd.DataFrame(results)


# SUMMARY TABLE GENERATOR (for paper)

def generate_summary_tables(results_dict, writer):
    """
    Generate aggregated summary tables suitable for paper.
    Each ablation gets a summary sheet with averages across datasets.
    """
    for name, df in results_dict.items():
        if df is None or df.empty:
            continue

        # Determine the ablation variable column
        if name == 'Abl1_RM_Mode':
            group_col = 'RM_Mode'
        elif name == 'Abl2_T_norm':
            group_col = 'T_norm'
        elif name == 'Abl3_Stopping':
            group_col = 'Stop_Mode'
        elif name == 'Abl4_Gamma':
            group_col = 'Gamma'
        elif name == 'Abl5_Approx':
            # No grouping needed for approximation quality
            df.to_excel(writer, sheet_name=name, index=False)
            continue
        else:
            continue

        # Aggregated summary: mean across datasets
        summary = df.groupby(group_col).agg({
            'F1_mean':    ['mean', 'std'],
            'BA_mean':    ['mean', 'std'],
            'MCC_mean':   ['mean', 'std'],
            'N_Features': 'mean',
            'FS_Time_s':  'mean',
        }).round(4)
        summary.columns = [
            'F1_Avg', 'F1_StdAcrossDS',
            'BA_Avg', 'BA_StdAcrossDS',
            'MCC_Avg', 'MCC_StdAcrossDS',
            'Avg_N_Features', 'Avg_FS_Time_s'
        ]
        summary = summary.reset_index()

        sheet_summary = f"{name}_Summary"
        summary.to_excel(writer, sheet_name=sheet_summary[:31], index=False)

    print(f"\n  Summary tables written to {OUTPUT_FILE}")


# MAIN EXECUTION

if __name__ == '__main__':

    print(f"\n{'-' * 70}")
    print(f"  CS-FJMI-DRV - COMPREHENSIVE ABLATION STUDY")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Timestamp: {TIMESTAMP}")
    print(f"{'-' * 70}")

    # Load all datasets
    print("\n  Loading datasets...")
    datasets = {}
    for ds_name, filename in FILE_MAP.items():
        X_df, y = load_dataset(ds_name, filename)
        if X_df is not None:
            datasets[ds_name] = (X_df, y)
            print(f"    [ok] {ds_name}: {X_df.shape[0]} samples x {X_df.shape[1]} features, "
                  f"{len(np.unique(y))} classes")
        else:
            print(f"    [x] {ds_name}: not found or invalid")

    if not datasets:
        print("\n  ERROR: No datasets loaded. Check BASE_PATH.")
        exit(1)

    print(f"\n  {len(datasets)} datasets loaded.\n")

    # Run ablations
    all_results = {}

    # Ablation 1: RM Update Strategy
    all_results['Abl1_RM_Mode'] = run_ablation_rm_mode(datasets)

    # Ablation 2: T-norm for Candidate Evaluation
    all_results['Abl2_T_norm'] = run_ablation_tnorm(datasets)

    # Ablation 3: Stopping Rule
    all_results['Abl3_Stopping'] = run_ablation_stopping(datasets)

    # Ablation 4: Gamma Sensitivity
    all_results['Abl4_Gamma'] = run_ablation_gamma(datasets)

    # Ablation 5: Approximation Quality
    all_results['Abl5_Approx'] = run_ablation_approx_quality(datasets)

    # Save to Excel
    print(f"\n{'-' * 70}")
    print(f"  SAVING RESULTS -> {OUTPUT_FILE}")
    print(f"{'-' * 70}")

    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        for name, df in all_results.items():
            if df is not None and not df.empty:
                df.to_excel(writer, sheet_name=name[:31], index=False)
                print(f"    [ok] Sheet: {name} ({len(df)} rows)")

        # Generate summary tables
        generate_summary_tables(all_results, writer)

    print(f"\n{'-' * 70}")
    print(f"  ABLATION STUDY COMPLETE")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"{'-' * 70}\n")