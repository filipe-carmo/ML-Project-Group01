"""Decision trees, random forests, extra trees, voting and stacking for 07_Trees_Ensembles.

Importing this module registers them in `modelling.MODELS`. Search spaces follow the
group's tree notebook; one thread per fit, because the search scores its settings in
parallel. Trees need no scaling, so they read the same prepared matrices as every
other model.

Voting and stacking combine a fixed pool (logistic regression, random forest, extra
trees, AdaBoost). Stacking (`TimeStacking`) trains its final logistic regression on
predictions the pool made for rows it had not seen, in time order: the last three
half-years of the training side are each predicted by pool models fitted on the rows
at least 90 days earlier (the same rule as every other fold of the project), so the
final model learns its weights in the situation it will meet on the test months. The
pool is then refitted on every training row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import modelling
from folds import RANDOM_STATE, inner_time_folds

N_TREES = 150   # members of each forest: more help and then flatten, so the count is fixed, not searched


def _tree(**params):
    return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)


def _forest(**params):
    return RandomForestClassifier(n_estimators=N_TREES, n_jobs=1, random_state=RANDOM_STATE, **params)


def _extra(**params):
    return ExtraTreesClassifier(n_estimators=N_TREES, n_jobs=1, random_state=RANDOM_STATE, **params)


def _pool():
    return [("lr", LogisticRegression(solver="liblinear", max_iter=2000, random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, min_samples_leaf=10, n_jobs=1, random_state=RANDOM_STATE)),
            ("et", ExtraTreesClassifier(n_estimators=100, min_samples_leaf=10, n_jobs=1, random_state=RANDOM_STATE)),
            ("ada", AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE))]


def _voting(**params):
    return VotingClassifier(_pool(), voting="soft", n_jobs=1, **params)


class TimeStacking(ClassifierMixin, BaseEstimator):
    """Stacking whose out-of-sample pool predictions are made forward in time.

    `fit` needs the purchase date of every training row (`dates`, NaT for the ghost
    rows, which only ever train). The final logistic regression reads the pool's
    probabilities (Ting & Witten, 1999), plus the columns when `passthrough`.
    """

    def __init__(self, final_C=1.0, passthrough=False, n_blocks=3, purge_days=90):
        self.final_C = final_C
        self.passthrough = passthrough
        self.n_blocks = n_blocks
        self.purge_days = purge_days

    def _features(self, probabilities, X):
        return np.hstack([probabilities, X]) if self.passthrough else probabilities

    def fit(self, X, y, dates=None):
        if dates is None:
            raise ValueError("TimeStacking needs the purchase date of every training row")
        X, y = np.asarray(X), np.asarray(y)
        dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
        dated_at, undated = np.flatnonzero(dates.notna()), np.flatnonzero(dates.isna())
        meta_X, meta_y = [], []
        for train, block in inner_time_folds(dates.iloc[dated_at], self.n_blocks, self.purge_days):
            fit_at, block_at = np.concatenate([dated_at[train], undated]), dated_at[block]
            if len(block_at) == 0 or len(np.unique(y[fit_at])) < 2:
                continue
            probabilities = np.column_stack([clone(model).fit(X[fit_at], y[fit_at]).predict_proba(X[block_at])[:, 1]
                                             for _, model in _pool()])
            meta_X.append(self._features(probabilities, X[block_at]))
            meta_y.append(y[block_at])
        self.final_estimator_ = LogisticRegression(C=self.final_C, max_iter=2000, random_state=RANDOM_STATE).fit(
            np.vstack(meta_X), np.concatenate(meta_y))
        self.estimators_ = [clone(model).fit(X, y) for _, model in _pool()]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        probabilities = np.column_stack([m.predict_proba(X)[:, 1] for m in self.estimators_])
        return self.final_estimator_.predict_proba(self._features(probabilities, X))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _stacking(**params):
    return TimeStacking(**params)


TREES = {
    "decision tree": {
        "make": _tree,
        "grid": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [5, 10, 20, 50],
                 "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"],
                 "ccp_alpha": [0.0, 0.001, 0.005]},
    },
    "random forest": {
        "make": _forest,
        "space": {"max_depth": [5, 8, 12, 16, None], "min_samples_leaf": randint(3, 30),
                  "max_features": uniform(0.15, 0.45), "criterion": ["gini", "entropy"],
                  "class_weight": [None, "balanced", "balanced_subsample"]},
    },
    "extra trees": {
        "make": _extra,
        "space": {"max_depth": [5, 8, 12, 16, None], "min_samples_leaf": randint(3, 30),
                  "max_features": uniform(0.15, 0.45), "criterion": ["gini", "entropy"],
                  "class_weight": [None, "balanced", "balanced_subsample"]},
    },
    "soft voting": {
        "make": _voting,
        "grid": {"weights": [(1, 1, 1, 1), (2, 2, 1, 1), (1, 2, 2, 1), (2, 1, 1, 0), (1, 1, 1, 0)]},
    },
    "stacking": {
        "make": _stacking,
        "dated": True,   # fit() receives the purchase dates (forward-in-time internal folds)
        "grid": {"final_C": [0.1, 1.0, 10.0], "passthrough": [False, True]},
    },
}
modelling.MODELS.update(TREES)
if __name__ not in modelling.EXTRA_MODULES:
    modelling.EXTRA_MODULES.append(__name__)
