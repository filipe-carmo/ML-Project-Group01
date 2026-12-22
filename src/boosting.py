"""Boosting models of scikit-learn for 05_Boosting, and a column selector for trees.

Importing this module registers gradient boosting, histogram gradient boosting and
AdaBoost in `modelling.MODELS`, so `candidates`, `nested_time_cv` and the searches of
04 treat them like every other model.

Search ranges follow the literature for each model: small learning rates with more,
shallow trees (Friedman, 2001); row subsampling between 0.5 and 1 (Friedman, 2002);
leaf sizes and L2 penalties for histogram trees. No early stopping: the libraries hold
out a random share of the training rows for it, which mixes later purchases into the
fit of earlier ones, so the number of trees is searched instead.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import modelling
from folds import RANDOM_STATE, inner_time_folds
from preprocessing import fold_matrices


def _gradient_boosting(**params):
    return GradientBoostingClassifier(random_state=RANDOM_STATE, **params)


def _hist_gradient_boosting(**params):
    # early_stopping=False: its validation share would be a random sample of the rows
    return HistGradientBoostingClassifier(early_stopping=False, random_state=RANDOM_STATE, **params)


def _adaboost(**params):
    # the library default: depth-1 trees (stumps), SAMME
    return AdaBoostClassifier(random_state=RANDOM_STATE, **params)


BOOSTING = {
    "gradient boosting": {
        "make": _gradient_boosting,
        "space": {"n_estimators": randint(50, 400), "learning_rate": loguniform(0.01, 0.3),
                  "max_depth": [1, 2, 3, 4], "subsample": uniform(0.5, 0.5),
                  "min_samples_leaf": randint(5, 100), "max_features": [None, "sqrt", 0.5]},
    },
    "hist gradient boosting": {
        "make": _hist_gradient_boosting,
        "space": {"max_iter": randint(50, 400), "learning_rate": loguniform(0.01, 0.3),
                  "max_leaf_nodes": randint(4, 32), "min_samples_leaf": randint(10, 200),
                  "l2_regularization": loguniform(1e-3, 10), "max_features": uniform(0.3, 0.7)},
    },
    "AdaBoost": {
        "make": _adaboost,
        "space": {"n_estimators": randint(50, 500), "learning_rate": loguniform(0.01, 1.0)},
    },
}
modelling.MODELS.update(BOOSTING)
if __name__ not in modelling.EXTRA_MODULES:
    modelling.EXTRA_MODULES.append(__name__)


# -- Columns for trees: permutation importance against random_noise -------------------

NOISE = "random_noise"
_CACHE = {}


def source_of(name, sources):
    """The recipe column a matrix column comes from (one-hot levels share their source)."""
    name = str(name)
    if name in sources:
        return name
    matches = [s for s in sources if name.startswith(s + "_")]
    return max(matches, key=len) if matches else name


class PermutationSelection:
    """Keep the source columns whose shuffle costs a small histogram gradient boosting
    more AUC than shuffling the planted `random_noise` (Breiman, 2001).

    Same internal validation as `ForwardSelection`: the last three half-years of the
    training rows with the 90-day purge, the recipe refitted on each internal training
    split. Each source column (all its one-hot columns together) is shuffled in the
    split's validation rows `repeats` times. `random_noise` itself is never kept.
    """

    def __init__(self, repeats=3, purge_days=90):
        self.repeats = repeats
        self.purge_days = purge_days
        self.context = None
        self.importance_ = None
        self.support_ = None

    def set_context(self, rows, outcome, recipe, names):
        self.context = (rows, np.asarray(outcome), recipe, [str(n) for n in names])

    def _model(self):
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=40, early_stopping=False,
                                              random_state=RANDOM_STATE)

    def fit(self, matrix, outcome):
        if self.context is None:
            raise ValueError("PermutationSelection needs set_context(rows, outcome, recipe, names) before fit")
        rows, y, recipe, names = self.context
        assert NOISE in recipe["numeric"], "the selector needs random_noise in the recipe as its hurdle"
        sources = list(recipe["numeric"]) + list(recipe["categorical"])
        key = hashlib.sha1(np.ascontiguousarray(matrix).tobytes() + np.asarray(outcome).tobytes()
                           + repr((self.repeats, self.purge_days)).encode()).hexdigest()
        if key not in _CACHE:
            _CACHE[key] = self._importance(rows, y, recipe, sources)
        self.importance_ = _CACHE[key]
        hurdle = self.importance_.get(NOISE, 0.0)
        keep = {s for s, v in self.importance_.items() if v > hurdle and s != NOISE}
        self.support_ = np.array([source_of(n, sources) in keep for n in names])
        return self

    def _importance(self, rows, y, recipe, sources):
        import pandas as pd
        rng = np.random.default_rng(RANDOM_STATE)
        dates = pd.to_datetime(rows["purchase_date"]).reset_index(drop=True)
        undated = np.flatnonzero(dates.isna().to_numpy())
        outcome = pd.Series(y, index=rows.index)
        lost = {}
        for fit_at, check_at in inner_time_folds(dates, purge_days=self.purge_days):
            fit_at = np.concatenate([fit_at, undated])
            A_fit, A_check, split_names, y_fit = fold_matrices(rows.iloc[fit_at], rows.iloc[check_at],
                                                               outcome.iloc[fit_at], recipe)
            y_check = outcome.iloc[check_at].to_numpy()
            fitted = self._model().fit(A_fit, np.asarray(y_fit))
            base = roc_auc_score(y_check, fitted.predict_proba(A_check)[:, 1])
            groups = {}
            for j, n in enumerate(split_names):
                groups.setdefault(source_of(n, sources), []).append(j)
            for source, cols in groups.items():
                drops = []
                for _ in range(self.repeats):
                    shuffled = A_check.copy()
                    order = rng.permutation(len(shuffled))
                    shuffled[:, cols] = A_check[order][:, cols]
                    drops.append(base - roc_auc_score(y_check, fitted.predict_proba(shuffled)[:, 1]))
                lost.setdefault(source, []).append(np.mean(drops))
        return pd.Series({s: float(np.mean(v)) for s, v in lost.items()}).sort_values(ascending=False)

    def get_support(self):
        return self.support_
