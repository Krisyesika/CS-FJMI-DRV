"""Copy of methods/csfjmi_drv.py with a switchable t-norm, used only in the ablation study.

The selection logic is identical to methods/csfjmi_drv.py. Only the t-norm used in the
fuzzy joint relation can be changed (see TNORM at the end of this file).
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from collections import Counter

RANDOM_STATE   = 42

DRV_RATIO           = 0.05   # fraction of the class samples used as representatives

DRV_MIN_K           = 5

DRV_MAX_K           = 50

_EPS = 1e-12

def calculate_fuzzy_relation(feature_vec, reps_vec, gamma=1.0):
    """
    Gaussian fuzzy similarity: mu(x_i, r_j) = exp(-gamma * (x_i - r_j)^2).
    Complexity: O(N * K).
    """
    diff = feature_vec[:, np.newaxis] - reps_vec[np.newaxis, :]
    return np.exp(-gamma * (diff ** 2))


def fuzzy_entropy(relation_matrix):
    """
    Fuzzy entropy: H(R) = (1/N) * sum_i log2(K / |[x_i]_R|).
    The entropy is normalised by K because the equivalence classes are defined
    with respect to the K prototypes.
    """
    N, K = relation_matrix.shape
    equiv_sizes = np.sum(relation_matrix, axis=1)
    equiv_sizes = np.clip(equiv_sizes, _EPS, None)
    entropy = (1.0 / N) * np.sum(np.log2(K / equiv_sizes))
    return max(0.0, float(entropy))


def fuzzy_mutual_information(rel_f, rel_c):
    """
    Fuzzy mutual information: I(F; C) = H(F) + H(C) - H(F, C).
    The joint relation uses the minimum t-norm.
    """
    H_f  = fuzzy_entropy(rel_f)
    H_c  = fuzzy_entropy(rel_c)
    H_fc = fuzzy_entropy(TNORM(rel_f, rel_c))
    return max(0.0, H_f + H_c - H_fc)


def update_rm(RM_current, rel_new, iteration, mode='average'):
    """
    Update the accumulated representative matrix (RM).
    'average': running average of the relation matrices of the selected features (default).
    'minimum': element-wise minimum; the matrix can only decrease.
    'product': element-wise product; gradual decay.
    """
    if mode == 'minimum':
        return np.minimum(RM_current, rel_new)
    elif mode == 'average':
        return (RM_current * (iteration - 1) + rel_new) / iteration
    elif mode == 'product':
        return RM_current * rel_new
    else:
        raise ValueError(f"Unknown RM_MODE: '{mode}'")


def should_stop(best_score, prev_score, stop_mode='adaptive', delta=0.01):
    """
    Decide whether the selection for a class should stop.

    stop_mode:
      'adaptive'  stop if best_score < prev_score * (1 - delta). Tolerates small
                  fluctuations of the score, which is not monotone under the average RM.
      'classic'   stop if best_score <= prev_score (stopping rule of the original FJMI).
      'none'      never stop; always select the full per-class budget.

    Args:
        best_score : best candidate score of the current iteration
        prev_score : best candidate score of the previous iteration
        stop_mode  : 'adaptive', 'classic' or 'none'
        delta      : relative tolerance (used only for 'adaptive')

    Returns:
        bool, True if the selection should stop.
    """
    if stop_mode == 'none':
        return False
    elif stop_mode == 'classic':
        return best_score <= prev_score
    elif stop_mode == 'adaptive':
        # Stop when the score drops by more than the relative tolerance delta.
        # If prev_score is close to zero, use an absolute check instead.
        if prev_score < _EPS:
            return best_score < _EPS
        return best_score < prev_score * (1.0 - delta)
    else:
        raise ValueError(f"Unknown STOP_MODE: '{stop_mode}'")


def generate_dynamic_representatives(X, y, target_class,
                                     ratio=0.05, min_k=5, max_k=50):
    """
    DRV: class-conditional clustering that produces positive and negative prototypes.
    Reduces the relation size from N x N to N x K.
    """
    X_pos = X[y == target_class]
    X_neg = X[y != target_class]

    def get_reps(X_sub, max_k_sub):
        n = len(X_sub)
        k = max(min_k, min(int(n * ratio), max_k_sub))
        if n <= k:
            return X_sub
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE,
                             n_init='auto', batch_size=min(256, n))
        km.fit(X_sub)
        return km.cluster_centers_

    reps_pos = get_reps(X_pos, max_k)
    reps_neg = get_reps(X_neg, max_k)

    R   = np.vstack([reps_pos, reps_neg])
    y_R = np.concatenate([np.ones(len(reps_pos)), np.zeros(len(reps_neg))])

    return R, y_R


def cs_fjmi_drv_select(X_train, y_train,
                        n_feats_per_class=10,
                        gamma=1.0,
                        rm_mode='average',
                        stop_mode='adaptive',
                        delta=0.01,
                        verbose=False):
    """
    CS-FJMI-DRV v2.1: class-specific feature selection with
      - DRV (reduced relation size),
      - running-average accumulation of the representative matrix,
      - an optional adaptive stopping rule (relative improvement threshold).

    Stopping rule. The original FJMI stops when best_score <= prev_score. This works
    because the minimum t-norm makes the score monotone decreasing. With the average
    accumulation the score is not monotone, so the classic rule can stop the selection
    too early after a single small fluctuation. The adaptive rule stops only when
    best_score < prev_score * (1 - delta); the default delta = 0.01 tolerates minor
    fluctuations while still detecting diminishing returns.

    Args:
        X_train           : (N, d) training matrix
        y_train           : (N,) class labels
        n_feats_per_class : per-class budget T_max
        gamma             : kernel width (fixed to 1.0 in the experiments)
        rm_mode           : 'average', 'minimum' or 'product'
        stop_mode         : 'adaptive', 'classic' or 'none'
        delta             : relative tolerance for the adaptive rule
        verbose           : print progress

    Returns:
        selected_union     : list[int], union of the class subsets
        selected_per_class : dict {class: list[int]}
        stop_info          : dict, per-class stopping diagnostics
    """
    X_calc = np.nan_to_num(np.asarray(X_train, dtype=float))
    y      = np.asarray(y_train, dtype=int)

    # Remove constant features
    valid_mask    = np.var(X_calc, axis=0) > 1e-9
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:
        if verbose: print("[WARN] All features are constant.")
        return [0], {c: [0] for c in np.unique(y)}, {}

    X_clean    = X_calc[:, valid_indices]
    n_features = X_clean.shape[1]
    classes    = np.unique(y)

    if verbose:
        print(f"Valid features : {n_features}/{X_calc.shape[1]}")
        print(f"Classes        : {classes}")
        print(f"RM mode        : {rm_mode} | Stop: {stop_mode} | Delta: {delta}")

    selected_per_class = {}
    stop_info          = {}   # per-class diagnostics

    for c in classes:
        if verbose: print(f"\n  [Class {c}] Starting selection")

        n_c = np.sum(y == c)
        if n_c < DRV_MIN_K:
            if verbose: print(f"    [WARN] Only {n_c} samples, fallback to the top-3 variance features.")
            top3 = np.argsort(np.var(X_clean, axis=0))[-min(3, n_features):]
            selected_per_class[int(c)] = [valid_indices[i] for i in top3]
            stop_info[int(c)] = {'reason': 'rare_class_fallback', 'iterations': 0}
            continue

        # 1. Generate representative vectors
        R, y_R = generate_dynamic_representatives(
            X_clean, y, c, ratio=DRV_RATIO, min_k=DRV_MIN_K, max_k=DRV_MAX_K
        )
        K = R.shape[0]

        if verbose:
            print(f"    DRV: K={K} (pos={int(np.sum(y_R==1))}, neg={int(np.sum(y_R==0))})")

        # 2. Label-induced class relation
        y_binary = (y == c).astype(float)
        Rel_C    = np.zeros((len(X_clean), K))
        for j, lj in enumerate(y_R):
            Rel_C[:, j] = (y_binary == lj).astype(float)

        # 3. Precompute the feature relations
        Rel_F = [
            calculate_fuzzy_relation(X_clean[:, i], R[:, i], gamma=gamma)
            for i in range(n_features)
        ]

        # 4. First feature: argmax I(F; C)
        first_scores = np.array([fuzzy_mutual_information(Rel_F[i], Rel_C)
                                  for i in range(n_features)])
        best_idx  = int(np.argmax(first_scores))
        S         = [best_idx]
        S_mask    = np.zeros(n_features, dtype=bool)
        S_mask[best_idx] = True

        # Initialise the accumulated representative matrix
        RM = Rel_F[best_idx].copy()

        # Initialise the stopping rule
        prev_score   = first_scores[best_idx]  # score of the first feature
        stop_reason  = 'budget_reached'         # default: T_max reached
        actual_iters = 1

        if verbose:
            print(f"    Feature 1: idx={best_idx} | score={prev_score:.6f}")

        # 5. Iterative selection
        target_k = min(n_feats_per_class, n_features)

        for iteration in range(2, target_k + 1):
            best_score = -np.inf
            best_cand  = -1

            for i in range(n_features):
                if S_mask[i]:
                    continue
                Rel_joint = TNORM(Rel_F[i], RM)
                score     = fuzzy_mutual_information(Rel_joint, Rel_C)

                if score > best_score:
                    best_score = score
                    best_cand  = i

            if best_cand == -1:
                stop_reason = 'no_candidate'
                if verbose: print(f"    [STOP] No candidate at iteration {iteration}")
                break

            # Stopping check. It is done BEFORE the feature is added to S: if the
            # rule fires, the current candidate is not added.
            if should_stop(best_score, prev_score,
                           stop_mode=stop_mode, delta=delta):
                stop_reason = f'adaptive_stop(delta={delta})' if stop_mode == 'adaptive' \
                              else 'classic_stop'
                if verbose:
                    print(f"    [STOP-{stop_mode.upper()}] Iteration {iteration}: "
                          f"score={best_score:.6f} < threshold "
                          f"(prev={prev_score:.6f}, "
                          f"thr={prev_score*(1-delta):.6f})")
                break

            # The candidate passed the stopping check: add it
            S.append(best_cand)
            S_mask[best_cand] = True
            actual_iters = iteration

            # Update the accumulated representative matrix
            RM = update_rm(RM, Rel_F[best_cand], iteration=iteration, mode=rm_mode)

            # Keep the score for the next stopping check
            prev_score = best_score

            if verbose:
                print(f"    Iter {iteration}: idx={best_cand} | "
                      f"score={best_score:.6f} | RM_mean={RM.mean():.4f}")

        # Map back to the original feature indices
        selected_per_class[int(c)] = [valid_indices[i] for i in S]

        # Save the diagnostics
        stop_info[int(c)] = {
            'reason': stop_reason,
            'iterations': actual_iters,
            'features_selected': len(S),
            'budget': target_k,
            'final_score': float(prev_score)
        }

        if verbose:
            print(f"    Selected: {len(S)}/{target_k} features | Stop: {stop_reason}")

    # Union of the class subsets
    selected_union = sorted(set(
        f for fs in selected_per_class.values() for f in fs
    ))
    if not selected_union:
        selected_union = [int(valid_indices[0])]

    if verbose:
        print(f"\n  [UNION] Total unique features: {len(selected_union)}")
        print(f"  [STOP SUMMARY]")
        for c_key, info in stop_info.items():
            print(f"    Class {c_key}: {info['features_selected']}/{info['budget']} "
                  f"features | {info['reason']}")

    return selected_union, selected_per_class, stop_info


# Ablation only: switch of the t-norm used for candidate evaluation.
# TNORM replaces np.minimum in fuzzy_mutual_information (first-feature score and every
# candidate score) and in Rel_joint inside cs_fjmi_drv_select.
TNORMS = {
    'minimum': np.minimum,
    'product': lambda a, b: a * b,
    'lukasiewicz': lambda a, b: np.maximum(0.0, a + b - 1.0),
}
TNORM = TNORMS['minimum']
