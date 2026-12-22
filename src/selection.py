"""Feature selectors used by 02_Preprocessing, 03_Feature_Selection and 04_Model.

Each selector follows the scikit-learn pattern `fit(matrix, outcome)` then
`get_support()`, and is fitted on a fold's prepared TRAINING matrix only.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from folds import RANDOM_STATE, inner_time_folds
from preprocessing import fold_matrices


class CorrelationFilter:
    """Walk the |r|-with-target ranking and skip a column that repeats one kept.

    With k=None there is no budget: every column that is not redundant with a
    column already kept survives.
    """

    def __init__(self, k=None, redundancy=0.7):
        self.k = k
        self.redundancy = redundancy
        self.support_ = None   # set by fit()

    def fit(self, matrix, outcome):
        with np.errstate(invalid="ignore", divide="ignore"):
            relevance = np.nan_to_num(np.abs(
                [np.corrcoef(matrix[:, j], outcome)[0, 1] for j in range(matrix.shape[1])]))
            between = np.nan_to_num(np.abs(np.corrcoef(matrix, rowvar=False)))
        keep = []
        for candidate in np.argsort(relevance)[::-1]:
            if self.k is not None and len(keep) == self.k:
                break
            if relevance[candidate] == 0 or any(
                    between[candidate, chosen] > self.redundancy for chosen in keep):
                continue
            keep.append(int(candidate))
        self.support_ = np.zeros(matrix.shape[1], dtype=bool)
        self.support_[keep] = True
        return self

    def get_support(self):
        return self.support_


class Vote:
    """Keep the columns that at least `minimum` of the member selectors keep."""

    def __init__(self, members, minimum=2):
        self.members = members
        self.minimum = minimum
        self.support_ = None   # set by fit()

    def fit(self, matrix, outcome):
        votes = np.vstack([make().fit(matrix, outcome).get_support()
                           for make in self.members])
        self.support_ = votes.sum(axis=0) >= self.minimum
        return self

    def get_support(self):
        return self.support_


_CACHE = {}


def _key(kind, matrix, outcome):
    digest = hashlib.md5(np.ascontiguousarray(matrix).tobytes()
                         + np.asarray(outcome, dtype=float).tobytes()).hexdigest()
    return kind, digest


class ForestImportance:
    """Embedded: keep columns whose random-forest impurity importance is at least
    `factor` x the mean importance. The forest is fitted once per training
    matrix and reused for every factor (a cache, not a change of method)."""

    def __init__(self, factor=1.0, n_estimators=200):
        self.factor = factor
        self.n_estimators = n_estimators
        self.importances_ = None   # set by fit()
        self.support_ = None

    def fit(self, matrix, outcome):
        key = _key(("forest", self.n_estimators), matrix, outcome)
        if key not in _CACHE:
            forest = RandomForestClassifier(n_estimators=self.n_estimators, min_samples_leaf=5,
                                            n_jobs=-1, random_state=RANDOM_STATE)
            _CACHE[key] = forest.fit(matrix, np.asarray(outcome)).feature_importances_
        importance = _CACHE[key]
        self.importances_ = importance
        self.support_ = importance >= self.factor * importance.mean()
        return self

    def get_support(self):
        return self.support_


def _auc_prepared(prepared, columns):
    """Mean AUC of a logistic regression on `columns` over prepared internal splits."""
    scores = []
    for fit_matrix, fit_outcome, check_matrix, check_outcome, position in prepared:
        local = [position[c] for c in columns if c in position]
        if not local:
            scores.append(0.5)   # no usable column: a constant prediction
            continue
        model = LogisticRegression(max_iter=1000).fit(fit_matrix[:, local], fit_outcome)
        scores.append(roc_auc_score(check_outcome, model.predict_proba(check_matrix[:, local])[:, 1]))
    return float(np.mean(scores))


class ForwardSelection:
    """Wrapper: sequential forward selection, as SequentialFeatureSelector(
    direction="forward", scoring="roc_auc"), with three changes:

    * its internal validation uses the project's date-based splits: the last
      three half-years of the training rows, with the 90-day purge; rows with
      no date (ghost rows) only ever join the training side;
    * the preprocessing is refitted on each internal training split, so the
      internal validation rows never shape a fill, a level or a scale;
    * the order in which columns enter is recorded, so one run of `k_max` steps
      answers every k <= k_max (the path is cached per training set).

    `heldout_scores` passes the raw training rows through `set_context` before
    `fit`, because a matrix alone has neither dates nor raw values.
    """

    def __init__(self, k=10, k_max=20, purge_days=90):
        self.k = k
        self.k_max = k_max
        self.purge_days = purge_days
        self.context = None
        self.order_ = None   # set by fit()
        self.support_ = None

    def set_context(self, rows, outcome, recipe, names):
        self.context = (rows, pd.Series(np.asarray(outcome), index=rows.index), recipe, list(names))

    def _prepared_splits(self):
        rows, outcome, recipe, names = self.context
        dates = pd.to_datetime(rows["purchase_date"]).reset_index(drop=True)
        undated = np.flatnonzero(dates.isna().to_numpy())
        prepared = []
        for fit_at, check_at in inner_time_folds(dates, purge_days=self.purge_days):
            fit_at = np.concatenate([fit_at, undated])
            fit_matrix, check_matrix, split_names, fit_outcome = fold_matrices(
                rows.iloc[fit_at], rows.iloc[check_at], outcome.iloc[fit_at], recipe)
            where = {name: j for j, name in enumerate(split_names)}
            position = {i: where[name] for i, name in enumerate(names) if name in where}
            prepared.append((fit_matrix, np.asarray(fit_outcome), check_matrix,
                             outcome.iloc[check_at].to_numpy(), position))
        return prepared

    def fit(self, matrix, outcome):
        if self.context is None:
            raise ValueError("ForwardSelection needs set_context(rows, outcome, recipe, names) before fit")
        outcome = np.asarray(outcome)
        key = _key(("forward", self.k_max, self.purge_days), matrix, outcome)
        if key not in _CACHE:
            prepared = self._prepared_splits()
            order, left = [], list(range(matrix.shape[1]))
            while len(order) < self.k_max and left:
                scores = Parallel(n_jobs=-1)(delayed(_auc_prepared)(prepared, order + [c])
                                             for c in left)
                best = left[int(np.argmax(scores))]
                order.append(best)
                left.remove(best)
            _CACHE[key] = order
        self.order_ = _CACHE[key]
        self.support_ = np.zeros(matrix.shape[1], dtype=bool)
        self.support_[self.order_[:self.k]] = True
        return self

    def get_support(self):
        return self.support_


def mean_jaccard(kept_sets):
    """Stability of a selection: mean overlap |A & B| / |A | B| over all pairs of folds."""
    sets = [set(s) for s in kept_sets]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean([len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs]))

