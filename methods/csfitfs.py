"""CSFITFS: Ma et al. (2024), DOI 10.1016/j.engappai.2024.109035.

Independent implementation of Eqs. (4), (11)--(17), Algorithm 1.
Defaults ddof=1 and log2 are inferred from the published numerical example.
Independent reimplementation for comparison purposes.
"""
from collections import OrderedDict
from collections.abc import Mapping
from numbers import Integral
import warnings

import numpy as np


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return int(value)


def _labels(values, name):
    """Validate a 1-D categorical vector, preserving original label values."""
    a = np.asarray(values)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a nonempty 1-D vector")
    for v in a:
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            raise ValueError(f"{name} contains a missing or nonfinite value")
        if isinstance(v, (np.datetime64, np.timedelta64)) and np.isnat(v):
            raise ValueError(f"{name} contains NaT")
    try:
        classes, codes = np.unique(a, return_inverse=True)
        for v in classes:
            hash(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain comparable, hashable scalar values") from exc
    return classes, codes


def _budgets(k, classes, p):
    if isinstance(k, Mapping):
        if set(k) != set(classes.tolist()):
            raise ValueError("budget mapping must contain exactly the fitted class labels")
        return np.array([_integer(k[c], f"k[{c!r}]", 1, p) for c in classes])
    return np.full(len(classes), _integer(k, "k", 1, p), dtype=int)


class _Relations:
    """Gaussian/equality blocks with a bounded, optional exact relation cache."""

    def __init__(self, X, categorical_features, ddof, constant_policy, cache_mb):
        # dtype=object prevents mixed numeric/string tables coercing numbers to strings.
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("X must have shape (n>=2, p>=1)")
        self.n, self.p = X.shape
        if ddof not in (0, 1) or isinstance(ddof, (bool, np.bool_)):
            raise ValueError("variance_ddof must be 0 or 1")
        if constant_policy not in ("error", "universal"):
            raise ValueError("constant_policy must be 'error' or 'universal'")
        if not np.isfinite(cache_mb) or cache_mb < 0:
            raise ValueError("relation_cache_mb must be finite and >= 0")
        indices = [] if categorical_features is None else list(categorical_features)
        cats = {_integer(i, "categorical feature index", 0, self.p-1) for i in indices}
        if len(cats) != len(indices):
            raise ValueError("categorical feature indices must not repeat")
        self.categorical = cats
        self.data = np.empty((self.n, self.p), dtype=np.float64)
        self.variances = np.empty(self.p)
        self.constant_indices = []
        for f in range(self.p):
            if f in cats:
                _, codes = _labels(X[:, f], f"categorical column {f}")
                self.data[:, f] = codes
                self.variances[f] = np.nan
                continue
            try:
                x = np.asarray(X[:, f], dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"column {f} is not numerical; declare categorical indices") from exc
            if not np.all(np.isfinite(x)):
                raise ValueError(f"numerical column {f} contains missing/nonfinite values")
            constant = np.all(x == x[0])
            if constant:
                self.constant_indices.append(f)
                if constant_policy == "error":
                    raise ValueError(f"constant numerical feature {f}: Eq. (4) is undefined; "
                                     "remove training-constant columns or explicitly use "
                                     "constant_policy='universal'")
                self.data[:, f] = 0
                self.variances[f] = 0
                continue
            # Affine rescaling cancels exactly in squared distance / variance.
            scale = np.max(np.abs(x))
            z = x / scale
            span = z.max() - z.min()
            if not np.isfinite(span) or span <= 0:
                raise FloatingPointError(f"cannot represent the spread of feature {f}")
            z = (z - z.min()) / span
            v = np.var(z, ddof=ddof)
            if not np.isfinite(v) or v <= 0:
                raise FloatingPointError(f"cannot represent the variance of feature {f}")
            self.data[:, f] = z
            self.variances[f] = v
        if self.constant_indices:
            warnings.warn("Universal relations used for constant numerical columns "
                          f"{self.constant_indices}; this convention is not specified in the paper.",
                          UserWarning, stacklevel=3)
        self.cache = OrderedDict()
        self.cache_capacity = int(cache_mb * 1024**2) // (8*self.n*self.n)
        self.hits = 0
        self.builds = 0

    def _make(self, f, start, stop):
        self.builds += 1
        x = self.data[:, f]
        if f in self.categorical:
            return (x[start:stop, None] == x[None, :]).astype(np.float64)
        if self.variances[f] == 0:
            return np.ones((stop-start, self.n))
        d = x[start:stop, None] - x[None, :]
        np.square(d, out=d)
        d *= -0.5 / self.variances[f]
        np.exp(d, out=d)
        return d

    def block(self, f, start, stop):
        if f in self.cache:
            self.hits += 1
            self.cache.move_to_end(f)
            return self.cache[f][start:stop]
        # Require room for two relations so alternating pairs do not thrash.
        if self.cache_capacity >= 2:
            while len(self.cache) >= self.cache_capacity:
                self.cache.popitem(last=False)
            self.cache[f] = self._make(f, 0, self.n)
            return self.cache[f][start:stop]
        return self._make(f, start, stop)


class FuzzyMetrics:
    """Exact class-local scores; public for numerical audits.

    X and y must contain training rows only. Information arrays are ordered by
    sorted `classes_`. No MI, redundancy, or candidate score is clipped.
    `pair_scores(f,s)` returns Eq. (17)'s term before the minimum over s.
    """

    def __init__(self, X, y, *, categorical_features=None, variance_ddof=1,
                 constant_policy="error", block_size=256, relation_cache_mb=128,
                 pair_cache_size=100000):
        self.block_size = _integer(block_size, "block_size", 1)
        self.pair_cache_size = _integer(pair_cache_size, "pair_cache_size", 0)
        self.classes_, self.codes = _labels(y, "y")
        self.relations = _Relations(X, categorical_features, variance_ddof,
                                    constant_policy, relation_cache_mb)
        self.n, self.p = self.relations.n, self.relations.p
        if len(self.codes) != self.n:
            raise ValueError("X and y have different sample counts")
        self.c = len(self.classes_)
        if self.c < 2:
            raise ValueError("CSFITFS requires at least two observed classes")
        frequencies = np.bincount(self.codes, minlength=self.c) / self.n
        self.target_entropy_ = -frequencies * np.log2(frequencies)
        self.entropy_ = np.zeros((self.c, self.p))
        self.relevance_ = np.zeros((self.c, self.p))
        for f in range(self.p):
            h = np.zeros(self.c)
            hy = np.zeros(self.c)
            for start, stop in self.blocks():
                r = self.relations.block(f, start, stop)
                same = self.codes[start:stop, None] == self.codes[None, :]
                h += self._entropy_from_mass(r.sum(axis=1), start, stop)
                hy += self._entropy_from_mass((r*same).sum(axis=1), start, stop)
            self.entropy_[:, f] = h
            self.relevance_[:, f] = h + self.target_entropy_ - hy
        self._pairs = OrderedDict()
        self.pair_evaluations_ = 0
        self.pair_cache_hits_ = 0

    def blocks(self):
        for start in range(0, self.n, self.block_size):
            yield start, min(start+self.block_size, self.n)

    def _entropy_from_mass(self, mass, start, stop):
        if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
            raise FloatingPointError("invalid row mass; diagonal must contribute one")
        terms = -np.log2(mass / self.n) / self.n
        return np.bincount(self.codes[start:stop], weights=terms, minlength=self.c)

    def pair_scores(self, f, s):
        f = _integer(f, "f", 0, self.p-1)
        s = _integer(s, "s", 0, self.p-1)
        key = (min(f, s), max(f, s))
        if key in self._pairs:
            self.pair_cache_hits_ += 1
            self._pairs.move_to_end(key)
            return self._pairs[key].copy()
        h = np.zeros(self.c)
        hy = np.zeros(self.c)
        for start, stop in self.blocks():
            a = self.relations.block(f, start, stop)
            b = self.relations.block(s, start, stop)
            joint = np.minimum(a, b)
            same = self.codes[start:stop, None] == self.codes[None, :]
            h += self._entropy_from_mass(joint.sum(axis=1), start, stop)
            hy += self._entropy_from_mass((joint*same).sum(axis=1), start, stop)
        scores = 2*h + self.target_entropy_ - hy - self.entropy_[:, f] - self.entropy_[:, s]
        if not np.all(np.isfinite(scores)):
            raise FloatingPointError("nonfinite pair score")
        self.pair_evaluations_ += 1
        if self.pair_cache_size:
            if len(self._pairs) >= self.pair_cache_size:
                self._pairs.popitem(last=False)
            self._pairs[key] = scores.copy()
        return scores


class CSFITFS:
    """Budget-controlled class-specific feature ranking (Algorithm 1).

    Parameters
    ----------
    n_features : int or mapping from class label to int
        delta_c, between 1 and p; no early stop. Default 1.
    categorical_features : iterable of int, optional
        Original zero-based categorical column indices; all others numerical.
    variance_ddof : {1, 0}
        Default 1 matches the paper's example. 0 is a sensitivity variant.
    constant_policy : {'error', 'universal'}
        Default error; universal explicitly extends the undefined constant case.
    block_size, relation_cache_mb, pair_cache_size
        Performance controls only; do not change the mathematical criterion.
    """

    def __init__(self, n_features=1, *, categorical_features=None,
                 variance_ddof=1, constant_policy="error", block_size=256,
                 relation_cache_mb=128, pair_cache_size=100000):
        self.n_features = n_features
        self.categorical_features = categorical_features
        self.variance_ddof = variance_ddof
        self.constant_policy = constant_policy
        self.block_size = block_size
        self.relation_cache_mb = relation_cache_mb
        self.pair_cache_size = pair_cache_size

    def fit(self, X, y):
        # Invalidate previous fit first: failed refits cannot leave stale output.
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        shape = np.asarray(X, dtype=object).shape
        if len(shape) != 2 or shape[1] < 1:
            raise ValueError("X must be a nonempty 2-D table")
        classes, _ = _labels(y, "y")
        budgets = _budgets(self.n_features, classes, shape[1])
        metrics = FuzzyMetrics(X, y, categorical_features=self.categorical_features,
                              variance_ddof=self.variance_ddof,
                              constant_policy=self.constant_policy,
                              block_size=self.block_size,
                              relation_cache_mb=self.relation_cache_mb,
                              pair_cache_size=self.pair_cache_size)
        rankings, selected_scores = {}, {}
        for ci, label in enumerate(metrics.classes_):
            first = int(np.argmax(metrics.relevance_[ci]))
            chosen = [first]
            trace = [float(metrics.relevance_[ci, first])]
            available = np.ones(metrics.p, dtype=bool)
            available[first] = False
            running_min = np.full(metrics.p, np.inf)
            while len(chosen) < budgets[ci]:
                last = chosen[-1]
                candidates = np.flatnonzero(available)
                for f in candidates:
                    running_min[f] = min(running_min[f], metrics.pair_scores(int(f), last)[ci])
                best = int(candidates[np.argmax(running_min[candidates])])
                trace.append(float(running_min[best]))
                chosen.append(best)
                available[best] = False
            rankings[label] = np.array(chosen, dtype=int)
            selected_scores[label] = np.array(trace)
        self.classes_ = metrics.classes_.copy()
        self.n_features_in_ = metrics.p
        self.n_samples_seen_ = metrics.n
        self.budgets_ = dict(zip(self.classes_, budgets.tolist()))
        self.rankings_ = rankings
        self.selection_scores_ = selected_scores
        self.relevance_ = metrics.relevance_.copy()
        self.constant_features_ = np.array(metrics.relations.constant_indices, dtype=int)
        self.diagnostics_ = {"pair_evaluations": metrics.pair_evaluations_,
                             "pair_cache_hits": metrics.pair_cache_hits_,
                             "relation_builds": metrics.relations.builds,
                             "relation_cache_hits": metrics.relations.hits}
        # Large relations and training values are released with metrics here.
        return self

    def _check_fit(self):
        if not hasattr(self, "rankings_"):
            raise RuntimeError("Call fit(X_train, y_train) first")

    def select(self, k=None):
        """Copies of per-class ordered prefixes; k is NOT a union budget."""
        self._check_fit()
        budgets = ([self.budgets_[c] for c in self.classes_] if k is None
                   else _budgets(k, self.classes_, self.n_features_in_))
        for c, budget in zip(self.classes_, budgets):
            if budget > self.budgets_[c]:
                raise ValueError(f"requested {budget} features for {c!r}; fitted only {self.budgets_[c]}")
        return {c: self.rankings_[c][:int(budget)].copy()
                for c, budget in zip(self.classes_, budgets)}

    def select_union(self, k=None):
        """Sorted unique union, an evaluation adapter rather than Eq. (18)."""
        return np.unique(np.concatenate(list(self.select(k).values())))

    def transform(self, X, *, class_label=None, union=False, k=None):
        """Explicitly choose one class subset or the union; never choose silently."""
        self._check_fit()
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X feature count differs from fitted data")
        if union and class_label is not None:
            raise ValueError("choose either union=True or class_label")
        if union:
            selected = self.select_union(k)
        else:
            if class_label is None:
                raise ValueError("specify class_label or union=True")
            subsets = self.select(k)
            if class_label not in subsets:
                raise ValueError("unknown class label")
            selected = subsets[class_label]
        return X[:, selected]
