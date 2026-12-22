"""k-nearest neighbours and support vector machines for 06_kNN_SVM.

Importing this module registers them in `modelling.MODELS`. Every column the models
read is standardised by the recipe inside each fold, which distance-based models need:
on raw units a distance weights each column by its variance.

Support vector machines give a score, not a probability. `probability=True` would add
an internal calibration on random splits of the training rows, which mixes later
purchases into the fit of earlier ones, so it stays off. The score passes through the
logistic function instead: a monotone map, so AUC is unchanged, and the cut-off is
chosen on the inner folds on that scale, like every other model's.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import loguniform
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

import modelling
from folds import RANDOM_STATE


class ScoreSVC(SVC):
    """SVC whose predict_proba is the logistic of its decision score (no internal calibration)."""

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


class ScoreLinearSVC(LinearSVC):
    """LinearSVC whose predict_proba is the logistic of its decision score."""

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


def _knn(**params):
    # algorithm stays at "auto": it changes the time, not the neighbours
    return KNeighborsClassifier(n_jobs=1, **params)


def _linear_svc(**params):
    return ScoreLinearSVC(dual="auto", max_iter=20000, random_state=RANDOM_STATE, **params)


def _svc(**params):
    return ScoreSVC(cache_size=500, max_iter=200000, random_state=RANDOM_STATE, **params)


NEIGHBOURS_SVM = {
    "kNN": {
        "make": _knn,
        # a wide odd-k grid, up to 101 neighbours for ~5,000 training rows
        "grid": {"n_neighbors": [1, 3, 5, 9, 15, 21, 31, 41, 61, 81, 101],
                 "weights": ["uniform", "distance"], "p": [1, 2]},
    },
    "linear SVM": {
        "make": _linear_svc,
        "grid": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]},
    },
    "kernel SVM": {
        "make": _svc,
        # a larger domain (kernel, C, gamma, degree, class weights): random search, 60 draws
        "space": {"kernel": ["rbf", "poly", "sigmoid"], "C": loguniform(1e-2, 1e2),
                  "gamma": loguniform(1e-4, 1e0), "degree": [2, 3], "coef0": [0.0, 1.0],
                  "class_weight": [None, "balanced"]},
    },
}
modelling.MODELS.update(NEIGHBOURS_SVM)
if __name__ not in modelling.EXTRA_MODULES:
    modelling.EXTRA_MODULES.append(__name__)
