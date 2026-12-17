"""Paper-based CSRRWFS reimplementation, Ma & Lu (2024).

DOI 10.1016/j.knosys.2024.112212. Independent reimplementation for comparison
purposes; not the authors' original code.
"""
from collections import OrderedDict
from collections.abc import Mapping
from numbers import Integral
import numpy as np


class UndefinedRRWError(ArithmeticError):
    """Eq. 26 cannot be evaluated under the configured singularity policy."""


def _numeric_matrix(X):
    raw = np.asarray(X)
    if raw.dtype.kind not in 'biuf':
        raise ValueError('X must contain real numerical values, not category codes as strings.')
    X = np.asarray(raw, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
        raise ValueError('X must be a nonempty finite two-dimensional matrix.')
    return X


def _labels(y, n):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n or y.dtype.kind not in 'biufUS':
        raise ValueError('y must be one-dimensional numeric or string labels matching X.')
    if y.dtype.kind in 'f' and not np.isfinite(y).all():
        raise ValueError('y contains missing or infinite labels.')
    classes, inverse = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError('At least two classes are required.')
    return classes, inverse


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return int(value)


def _budgets(value, classes, p, default=None):
    if value is None:
        if default is not None:
            return list(default)
        value = p
    if isinstance(value, Mapping):
        if set(value) != set(classes.tolist()):
            raise ValueError('Budget mapping must contain exactly all class labels.')
        values = [value[c] for c in classes]
    else:
        values = [value] * len(classes)
    values = [_positive_int(v, 'feature budget') for v in values]
    if max(values) > p:
        raise ValueError('Feature budget exceeds available columns.')
    return values


def neighborhood(X, features=None, radius=0.15):
    """Inclusive Chebyshev neighborhoods, Eq. 2; empty features => universal relation."""
    X = _numeric_matrix(X)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('radius must be finite and nonnegative.')
    cols = range(X.shape[1]) if features is None else list(features)
    relation = np.ones((len(X), len(X)), dtype=bool)
    for j in cols:
        if isinstance(j, (bool, np.bool_)) or not isinstance(j, Integral) or not 0 <= j < X.shape[1]:
            raise ValueError('Feature indices must be valid zero-based integers.')
        relation &= np.abs(X[:, j, None] - X[None, :, j]) <= radius
    return relation


def _relations_and_rows(relations, class_mask):
    relations = [np.asarray(r) for r in relations]
    n = len(relations[0])
    if not n or any(r.dtype != bool or r.shape != (n, n) or
                    not np.diag(r).all() for r in relations):
        raise ValueError('Relations must be square boolean matrices with true diagonal.')
    mask = np.asarray(class_mask)
    if mask.dtype != bool or mask.shape != (n,) or not mask.any():
        raise ValueError('class_mask must be a nonempty boolean mask.')
    return [r[mask] for r in relations], n


def cs_entropy(A, class_mask):
    """Eq. 19; use A & B for joint entropy, A & D for Eq. 21."""
    (a,), n = _relations_and_rows([A], class_mask)
    return float(-np.log2(a.sum(axis=1) / n).sum() / n)


def cs_conditional_entropy(A, B, class_mask):
    """Eq. 22."""
    (a, b), n = _relations_and_rows([A, B], class_mask)
    return float(-np.log2((a & b).sum(axis=1) / b.sum(axis=1)).sum() / n)


def cs_mi(A, B, class_mask):
    """Eq. 23, signed output; no clipping."""
    (a, b), n = _relations_and_rows([A, B], class_mask)
    return float(-np.log2(a.sum(axis=1).astype(float) * b.sum(axis=1) /
                         (n * (a & b).sum(axis=1))).sum() / n)


def cs_cmi(A, B, R, class_mask):
    """Eq. 24 directly, independently of the chain-rule optimization."""
    (a, b, r), n = _relations_and_rows([A, B, R], class_mask)
    ratio = ((a & r).sum(axis=1).astype(float) * (b & r).sum(axis=1) /
             (r.sum(axis=1).astype(float) * (a & b & r).sum(axis=1)))
    return float(-np.log2(ratio).sum() / n)


def cs_jmi(A, B, R, class_mask):
    """Eq. 25: I(A,B;R), not three-way interaction information."""
    (a, b, r), n = _relations_and_rows([A, B, R], class_mask)
    ratio = (r.sum(axis=1).astype(float) * (a & b).sum(axis=1) /
             (n * (a & b & r).sum(axis=1)))
    return float(-np.log2(ratio).sum() / n)


class _NeighborhoodStore:
    """Bounded LRU of single-feature relations; construction avoids float n*n arrays."""
    def __init__(self, X, radius, cache_bytes, block_rows):
        self.X, self.radius = X, radius
        self.capacity = int(cache_bytes) // (len(X) ** 2)
        self.block_rows = block_rows
        self.cache = OrderedDict()
        self.builds = 0

    def get(self, j):
        if j in self.cache:
            self.cache.move_to_end(j)
            return self.cache[j]
        n = len(self.X)
        rel = np.empty((n, n), dtype=bool)
        col = self.X[:, j]
        for start in range(0, n, self.block_rows):
            stop = min(n, start + self.block_rows)
            rel[start:stop] = np.abs(col[start:stop, None] - col[None, :]) <= self.radius
        self.builds += 1
        if self.capacity:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[j] = rel
        return rel


class CSRRWFS:
    """Algorithm 1 with explicit per-class budgets and diagnostics.

    Parameters
    ----------
    n_features : int or mapping, default 1
        Number selected per class. None builds a full ranking (potentially expensive).
    radius : float, default 0.15
        Inclusive neighborhood radius after scaling.
    scale : bool, default True
        Training-fitted min-max scaling. If False, input must already lie in [0,1].
    rrw_zero_policy : {'raise', 'zero'}, default 'raise'
        'zero' is an explicit extension for numerator AND denominator near zero.
    zero_tol : float, default 1e-12
        Singularity detection only; no epsilon added to any quotient.
    cache_bytes : nonnegative int, default 256 MiB
        Budget for cached boolean relations, NOT a total memory limit.
    block_rows : positive int, default 256
        Rows in a distance construction block; does not change neighborhoods.
    """
    def __init__(self, n_features=1, *, radius=0.15, scale=True,
                 rrw_zero_policy='raise', zero_tol=1e-12,
                 cache_bytes=256 * 1024**2, block_rows=256):
        self.n_features = n_features
        self.radius = radius
        self.scale = scale
        self.rrw_zero_policy = rrw_zero_policy
        self.zero_tol = zero_tol
        self.cache_bytes = cache_bytes
        self.block_rows = block_rows

    def _rrw(self, numerator, denominator, label, candidate, selected):
        if abs(denominator) <= self.zero_tol:
            event = dict(class_label=label.item() if isinstance(label, np.generic) else label,
                         candidate=int(candidate), selected=int(selected),
                         numerator=float(numerator), denominator=float(denominator))
            self.diagnostics_['singular_rrw_events'].append(event)
            if self.rrw_zero_policy == 'zero' and abs(numerator) <= self.zero_tol:
                self.diagnostics_['zero_policy_uses'] += 1
                return 0.0
            raise UndefinedRRWError(f'Eq. 26 is undefined or unresolved at zero_tol={self.zero_tol}: {event}')
        weight = numerator / denominator
        if not np.isfinite(weight):
            raise FloatingPointError('Nonfinite RRW encountered.')
        d = self.diagnostics_
        d['rrw_min'] = weight if d['rrw_min'] is None else min(d['rrw_min'], weight)
        d['rrw_max'] = weight if d['rrw_max'] is None else max(d['rrw_max'], weight)
        if weight < -self.zero_tol or weight > 2 + self.zero_tol:
            d['rrw_outside_0_2'] += 1
        return weight

    def fit(self, X, y):
        self.is_fitted_ = False
        X = _numeric_matrix(X)
        n, p = X.shape
        classes, inverse = _labels(y, n)
        budgets = _budgets(self.n_features, classes, p)
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError('radius must be finite and nonnegative.')
        if not isinstance(self.scale, (bool, np.bool_)):
            raise ValueError('scale must be boolean.')
        if self.rrw_zero_policy not in ('raise', 'zero'):
            raise ValueError("rrw_zero_policy must be 'raise' or 'zero'.")
        if not np.isfinite(self.zero_tol) or self.zero_tol < 0:
            raise ValueError('zero_tol must be finite and nonnegative.')
        if isinstance(self.cache_bytes, (bool, np.bool_)) or not isinstance(self.cache_bytes, Integral) or self.cache_bytes < 0:
            raise ValueError('cache_bytes must be a nonnegative integer.')
        block_rows = _positive_int(self.block_rows, 'block_rows')
        self.classes_, self.n_features_in_ = classes, p
        self.data_min_ = X.min(axis=0)
        span = X.max(axis=0) - self.data_min_
        if not np.isfinite(span).all():
            raise ValueError('Input range overflow; rescale input units before fitting.')
        self.data_range_ = np.where(span == 0, 1., span)
        if self.scale:
            Xn = (X - self.data_min_) / self.data_range_
        else:
            if X.min() < 0 or X.max() > 1:
                raise ValueError('With scale=False, X must already be in [0,1].')
            Xn = X.copy()
        store = _NeighborhoodStore(Xn, self.radius, self.cache_bytes, block_rows)
        masks = [inverse == k for k in range(len(classes))]
        counts = np.empty((p, n), dtype=np.int64)
        self.relevance_ = np.empty((len(classes), p))
        for i in range(p):
            rel = store.get(i)
            counts[i] = rel.sum(axis=1)
            for k, mask in enumerate(masks):
                within = rel[mask][:, mask].sum(axis=1)
                self.relevance_[k, i] = -np.log2(
                    counts[i, mask].astype(float) * mask.sum() / (n * within)).sum() / n
        self.diagnostics_ = dict(singular_rrw_events=[], zero_policy_uses=0,
                                 rrw_min=None, rrw_max=None, rrw_outside_0_2=0,
                                 negative_relevance=int((self.relevance_ < -self.zero_tol).sum()),
                                 negative_joint=0, negative_redundancy=0, negative_cmi=0,
                                 pair_evaluations=0, neighborhood_builds=store.builds,
                                 rrw_zero_policy=self.rrw_zero_policy, zero_tol=self.zero_tol)
        self.rankings_, self.traces_ = {}, {}
        for k, (label, mask, budget) in enumerate(zip(classes, masks, budgets)):
            a = self.relevance_[k]
            chosen = [int(np.argmax(a))]
            trace = [dict(step=1, feature=chosen[0], score=float(a[chosen[0]]), criterion='Eq.23')]
            active = np.ones(p, dtype=bool)
            active[chosen[0]] = False
            scores = np.zeros(p)
            while len(chosen) < budget:
                j = chosen[-1]
                bj = store.get(j)[mask]
                for i in np.flatnonzero(active):
                    joint = store.get(int(i))[mask] & bj
                    ab = joint.sum(axis=1)
                    abd = joint[:, mask].sum(axis=1)
                    q = float(-np.log2(mask.sum() * ab.astype(float) / (n * abd)).sum() / n)
                    red = float(-np.log2(counts[i, mask].astype(float) * counts[j, mask] /
                                        (n * ab)).sum() / n)
                    # Theorem 7. Tested against direct Eq. 24 in the independent oracle.
                    u, v = q - a[j], q - a[i]
                    d = self.diagnostics_
                    d['pair_evaluations'] += 1
                    d['negative_joint'] += int(q < -self.zero_tol)
                    d['negative_redundancy'] += int(red < -self.zero_tol)
                    d['negative_cmi'] += int(u < -self.zero_tol) + int(v < -self.zero_tol)
                    w = self._rrw(u + v, q, label, i, j)
                    scores[i] += w * a[i] - red
                candidates = np.flatnonzero(active)
                if not np.isfinite(scores[candidates]).all():
                    raise FloatingPointError('Nonfinite selection scores.')
                pick = int(candidates[np.argmax(scores[candidates])])
                chosen.append(pick)
                active[pick] = False
                trace.append(dict(step=len(chosen), feature=pick, score=float(scores[pick]), criterion='Eq.28'))
            self.rankings_[label] = np.array(chosen, dtype=int)
            self.traces_[label] = trace
        self.diagnostics_['neighborhood_builds'] = store.builds
        self.diagnostics_['cache_capacity_relations'] = store.capacity
        self.diagnostics_['complete'] = True
        self.is_fitted_ = True
        self.selected_by_class_ = self.select()
        self.union_ = self.select_union()
        return self

    def _check_fitted(self):
        if not getattr(self, 'is_fitted_', False):
            raise RuntimeError('A complete successful fit is required.')

    def select(self, k=None):
        """Return copies of class-specific prefixes; k is PER CLASS, not union size."""
        self._check_fitted()
        lengths = [len(self.rankings_[c]) for c in self.classes_]
        budgets = _budgets(k, self.classes_, self.n_features_in_, default=lengths)
        if any(a > b for a, b in zip(budgets, lengths)):
            raise ValueError('Requested prefix exceeds fitted ranking; refit with larger n_features.')
        return {c: self.rankings_[c][:b].copy() for c, b in zip(self.classes_, budgets)}

    def select_union(self, k=None):
        """Sorted unique union; its size can exceed k."""
        return np.unique(np.concatenate(list(self.select(k).values())))

    def transform(self, X, *, class_label=None, k=None):
        """Select raw columns only. The classifier owns its own fold-fitted scaling."""
        self._check_fitted()
        X = _numeric_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('X has a different number of columns from training.')
        cols = self.select_union(k) if class_label is None else self.select(k)[class_label]
        return X[:, cols]


class CSRRWFSEnsemble:
    """Sec. 4.4 multiclass probability-product ensemble (optional sklearn dependency).

    estimator must support predict_proba; pass a fold-local sklearn Pipeline
    if classifier scaling is required. Call fit on the same training fold
    used for selector.fit; never pass test data for fitting either component.
    """
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, selector, k=None):
        from sklearn.base import clone
        self.is_fitted_ = False
        X = _numeric_matrix(X)
        classes, _ = _labels(y, len(X))
        selector._check_fitted()
        if X.shape[1] != selector.n_features_in_ or not np.array_equal(classes, selector.classes_):
            raise ValueError('Training data/classes do not match the selector schema.')
        self.classes_, self.n_features_in_ = classes.copy(), X.shape[1]
        self.subsets_ = selector.select(k)
        self.union_ = selector.select_union(k)
        self.models_ = {}
        for label, cols in self.subsets_.items():
            model = clone(self.estimator).fit(X[:, cols], y)
            if not hasattr(model, 'predict_proba'):
                raise ValueError('Base estimator must support predict_proba.')
            self.models_[label] = model
        self.union_model_ = clone(self.estimator).fit(X[:, self.union_], y)
        self.is_fitted_ = True
        return self

    def _aligned_probabilities(self, model, X):
        probs = np.asarray(model.predict_proba(X), dtype=float)
        cols = [int(np.flatnonzero(model.classes_ == c)[0]) for c in self.classes_]
        probs = probs[:, cols]
        if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
            raise ValueError('Estimator returned invalid probabilities.')
        return probs

    def decision_function(self, X):
        if not getattr(self, 'is_fitted_', False):
            raise RuntimeError('A complete successful ensemble fit is required.')
        X = _numeric_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('X has a different number of columns from training.')
        P = self._aligned_probabilities(self.union_model_, X[:, self.union_])
        O = np.column_stack([self._aligned_probabilities(self.models_[c], X[:, self.subsets_[c]])[:, k]
                             for k, c in enumerate(self.classes_)])
        return P * O

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
