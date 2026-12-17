"""Ma & Ju (2025), DOI 10.1016/j.asoc.2025.112804.

Empirical discrete CSITMs; Eq. 19 / Proposition 7 resolves the inconsistent
first equality of Eq. 20. Independent reimplementation for comparison purposes.
Only NumPy is required. No hidden imputation, filtering, tuning, or sampling.
"""
from collections.abc import Mapping
from numbers import Integral, Number
import numpy as np


def _encode(values):
    """First-occurrence categorical encoding; reject missing/nonfinite symbols."""
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or not len(values):
        raise ValueError('Expected a nonempty 1-D categorical vector.')
    labels, lookup, codes = [], {}, np.empty(len(values), dtype=np.int64)
    for i, value in enumerate(values):
        if value is None:
            raise ValueError('Missing values must be imputed before selection.')
        if isinstance(value, Number):
            try:
                finite = bool(np.isfinite(value))
            except TypeError:
                finite = False
            if not finite:
                raise ValueError('Nonfinite numeric values are not allowed.')
        try:
            if value != value:  # NaN/NaT and similar missing markers
                raise ValueError('Missing categorical values are not allowed.')
            if value not in lookup:
                lookup[value] = len(labels)
                labels.append(value)
            codes[i] = lookup[value]
        except (TypeError, ValueError) as exc:
            raise ValueError('Categories must be nonmissing, hashable scalars.') from exc
    return codes, labels


def _matrix(X):
    X = np.asarray(X, dtype=object)
    if X.ndim != 2 or min(X.shape) < 1:
        raise ValueError('X must be a nonempty samples-by-features matrix.')
    return X


def _budget(value, d):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError('Feature budgets must be integers.')
    if not 1 <= value <= d:
        raise ValueError(f'Feature budgets must be between 1 and {d}.')
    return int(value)


def _relevance(x, mask, counts=None):
    n, nc = len(x), int(mask.sum())
    counts = np.bincount(x) if counts is None else counts
    joint = np.bincount(x[mask], minlength=len(counts))
    nz = joint > 0
    v = joint[nz].astype(float)
    return float(np.sum((v / n) * np.log2((v * n) / (counts[nz] * float(nc)))))


def _pair(x, z, mask, r_x, x_counts=None, z_counts=None):
    """Occupied pair cells only, avoiding potentially quadratic dense tables."""
    n, nc = len(x), int(mask.sum())
    x_counts = np.bincount(x) if x_counts is None else x_counts
    z_counts = np.bincount(z) if z_counts is None else z_counts
    width = len(z_counts)
    keys, inverse, full = np.unique(x * width + z, return_inverse=True,
                                    return_counts=True)
    in_class = np.bincount(inverse[mask], minlength=len(keys))
    nonzero = in_class > 0
    a, b = keys[nonzero] // width, keys[nonzero] % width
    joint = in_class[nonzero].astype(float)
    xc = np.bincount(x[mask], minlength=len(x_counts))
    zc = np.bincount(z[mask], minlength=len(z_counts))
    weight = joint / n
    conditional = float(np.sum(weight * np.log2(
        z_counts[b].astype(float) * joint / (full[nonzero].astype(float) * zc[b]))))
    redundancy = float(np.sum(weight * np.log2(
        nc * joint / (xc[a].astype(float) * zc[b]))))
    interaction = float(r_x - conditional)  # Proposition 7(2), not ordinary MI
    return conditional, redundancy, interaction


def _metric_inputs(x, y, c, z=None):
    x, _ = _encode(x)
    yc, labels = _encode(y)
    if len(x) != len(yc):
        raise ValueError('Vectors must have identical lengths.')
    try:
        index = labels.index(c)
    except ValueError as exc:
        raise ValueError('The target class must occur in y.') from exc
    mask = yc == index
    if z is None:
        return x, mask
    z, _ = _encode(z)
    if len(z) != len(x):
        raise ValueError('Vectors must have identical lengths.')
    return x, mask, z


def class_mi(x, y, c):
    """Eq. 14 in bits, weighted by empirical class probability."""
    x, mask = _metric_inputs(x, y, c)
    return _relevance(x, mask)


def pair_metrics(x, z, y, c):
    """Return conditional relevance, redundancy, interaction (Eqs. 15,16,19)."""
    x, mask, z = _metric_inputs(x, y, c, z)
    return _pair(x, z, mask, _relevance(x, mask))


class EqualFrequencyDiscretizer:
    """Training-only quantiles; 5 bins by default, explicit tie-edge convention.

    continuous_features=None means all columns. Use [] for all categorical
    columns or an explicit iterable of integer column indices for mixed data.
    Non-continuous columns pass through unchanged. NaN/inf are rejected.
    """
    def __init__(self, n_bins=5, continuous_features=None):
        self.n_bins = n_bins
        self.continuous_features = continuous_features

    def fit(self, X, y=None):
        self.__dict__.pop('edges_', None)
        X = _matrix(X)
        if (isinstance(self.n_bins, (bool, np.bool_)) or
                not isinstance(self.n_bins, Integral) or self.n_bins < 2):
            raise ValueError('n_bins must be an integer >= 2.')
        d = X.shape[1]
        cols = list(range(d)) if self.continuous_features is None else list(self.continuous_features)
        if any(isinstance(j, (bool, np.bool_)) or not isinstance(j, Integral)
               or not 0 <= j < d for j in cols) or len(set(cols)) != len(cols):
            raise ValueError('continuous_features must be unique valid column indices.')
        edges = {}
        for j in range(d):
            _encode(X[:, j])  # validate categorical columns too
        for j in cols:
            v = np.asarray(X[:, j], dtype=float)
            if not np.all(np.isfinite(v)):
                raise ValueError('Continuous values must be finite.')
            q = np.quantile(v, np.arange(1, self.n_bins) / self.n_bins, method='linear')
            edges[j] = np.unique(q[(q > v.min()) & (q < v.max())])
        self.n_features_in_, self.continuous_features_, self.edges_ = d, cols, edges
        return self

    def transform(self, X):
        if not hasattr(self, 'edges_'):
            raise RuntimeError('Fit discretizer before transform.')
        X = _matrix(X).copy()
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature dimension differs from fitted training data.')
        for j in range(X.shape[1]):
            _encode(X[:, j])
        for j, edge in self.edges_.items():
            v = np.asarray(X[:, j], dtype=float)
            if not np.all(np.isfinite(v)):
                raise ValueError('Continuous values must be finite.')
            X[:, j] = np.searchsorted(edge, v, side='right')
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class CSMRmRMC:
    """Class-specific forward selection with incremental Eq. 24 aggregation.

    n_features: integer, class-label-to-integer mapping, or None (min(50,d)).
    discretization: 'none' treats supplied values as discrete symbols;
                    'quantile' fits EqualFrequencyDiscretizer on X only.
    tie_tol: absolute bit tolerance for smallest-original-index tie breaking.
    store_trace: records candidate components at every step; can be large.

    Native output: selected_by_class_ dict of ordered zero-based feature arrays.
    select(k) returns prefixes only up to the fitted budgets. union(k) returns
    sorted unique indices, never truncates to force a global feature budget.
    """
    def __init__(self, n_features=None, *, discretization='none', n_bins=5,
                 continuous_features=None, tie_tol=1e-12, store_trace=False):
        self.n_features = n_features
        self.discretization = discretization
        self.n_bins = n_bins
        self.continuous_features = continuous_features
        self.tie_tol = tie_tol
        self.store_trace = store_trace

    def fit(self, X, y):
        # A failed refit must not expose stale fitted results.
        for key in list(self.__dict__):
            if key.endswith('_'):
                del self.__dict__[key]
        X = _matrix(X)
        yc, labels = _encode(y)
        if len(yc) != len(X):
            raise ValueError('X and y must have identical sample counts.')
        if not np.isfinite(self.tie_tol) or self.tie_tol < 0:
            raise ValueError('tie_tol must be finite and nonnegative.')
        d = X.shape[1]
        if self.discretization not in ('none', 'quantile'):
            raise ValueError("discretization must be 'none' or 'quantile'.")
        if isinstance(self.n_features, Mapping):
            if set(self.n_features) != set(labels):
                raise ValueError('Budget mapping must contain exactly all observed classes.')
            budgets = {c: _budget(self.n_features[c], d) for c in labels}
        else:
            k = min(50, d) if self.n_features is None else _budget(self.n_features, d)
            budgets = {c: k for c in labels}
        discretizer = None
        if self.discretization == 'quantile':
            discretizer = EqualFrequencyDiscretizer(self.n_bins, self.continuous_features)
            X = discretizer.fit_transform(X)
        encoded = np.column_stack([_encode(X[:, j])[0] for j in range(d)])
        marginals = [np.bincount(encoded[:, j]) for j in range(d)]
        subsets, scores, traces, relevance = {}, {}, {}, {}
        for ci, label in enumerate(labels):
            mask = yc == ci
            r = np.array([_relevance(encoded[:, j], mask, marginals[j]) for j in range(d)])
            relevance[label] = r.copy()
            remaining = np.ones(d, dtype=bool)
            min_a, min_t, sum_b = np.full(d, np.inf), np.full(d, np.inf), np.zeros(d)
            chosen, chosen_scores, history = [], [], []
            for step in range(budgets[label]):
                candidates = np.flatnonzero(remaining)
                if step == 0:
                    current = r.copy()
                else:
                    s = chosen[-1]
                    for j in candidates:
                        a, b, t = _pair(encoded[:, j], encoded[:, s], mask, r[j],
                                        marginals[j], marginals[s])
                        min_a[j] = min(min_a[j], a)
                        min_t[j] = min(min_t[j], t)
                        sum_b[j] += b
                    current = np.full(d, np.nan)
                    current[candidates] = (min_a[candidates] - sum_b[candidates] / step
                                           - min_t[candidates])
                # Only eligible entries need finite scores.
                values = current[candidates]
                if not np.all(np.isfinite(values)):
                    raise FloatingPointError('Nonfinite candidate score.')
                best = values.max()
                winner = int(candidates[np.flatnonzero(values >= best - self.tie_tol)[0]])
                if self.store_trace:
                    history.append({
                        'step': step + 1, 'selected_before': list(chosen),
                        'candidates': candidates.tolist(), 'scores': values.tolist(),
                        'conditional_min': None if step == 0 else min_a[candidates].tolist(),
                        'redundancy_mean': None if step == 0 else (sum_b[candidates] / step).tolist(),
                        'interaction_min': None if step == 0 else min_t[candidates].tolist(),
                        'chosen': winner,
                    })
                chosen.append(winner)
                chosen_scores.append(float(current[winner]))
                remaining[winner] = False
            subsets[label] = np.asarray(chosen, dtype=int)
            scores[label] = np.asarray(chosen_scores)
            traces[label] = history
        self.classes_ = np.asarray(labels, dtype=object)
        self.n_features_in_, self.n_samples_fit_ = d, len(yc)
        self.budgets_, self.selected_by_class_, self.scores_by_class_ = budgets, subsets, scores
        self.relevance_by_class_, self.trace_, self.discretizer_ = relevance, traces, discretizer
        return self

    def select(self, k=None):
        """Copy per-class ordered prefixes; k is integer/mapping/None."""
        if not hasattr(self, 'selected_by_class_'):
            raise RuntimeError('Fit selector before requesting features.')
        if k is None:
            budgets = self.budgets_
        elif isinstance(k, Mapping):
            if set(k) != set(self.budgets_):
                raise ValueError('Budget mapping must contain exactly the fitted classes.')
            budgets = {c: _budget(k[c], self.budgets_[c]) for c in self.budgets_}
        else:
            budgets = {c: _budget(k, self.budgets_[c]) for c in self.budgets_}
        return {c: self.selected_by_class_[c][:budgets[c]].copy() for c in self.budgets_}

    def union(self, k=None):
        """Sorted union; its cardinality generally differs from per-class k."""
        return np.unique(np.concatenate(list(self.select(k).values())))

    def transform(self, X, *, class_label=None, k=None):
        """Slice ORIGINAL representation; no implicit classifier discretization.

        class_label=None requests union. For preprocessed classifier data, pass
        that matrix explicitly with exactly the same feature order.
        """
        selections = self.select(k)
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError('X must have the fitted number of columns.')
        if class_label is None:
            columns = self.union(k)
        elif class_label in selections:
            columns = selections[class_label]
        else:
            raise ValueError('Unknown class label.')
        return X[:, columns]
