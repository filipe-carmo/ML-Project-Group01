"""Models, hyperparameter searches and nested time-based cross-validation for 04_Model.

Every search here is scored on time-based folds prepared ONCE by `FoldProcessor`:
each candidate of a grid or random search reads the same matrices. Nested
cross-validation repeats the whole procedure (feature selection, search, cut-off)
inside each outer training side, and scores its result once on the outer block,
which took no part in any choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.naive_bayes import GaussianNB
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from folds import RANDOM_STATE, inner_time_folds
from preprocessing import FoldProcessor

# Random search draws this many candidates. With 60 independent draws, the chance
# that at least one lands in the best 5% of the search space is
# 1 - 0.95 ** 60 = 0.954 (Bergstra & Bengio, 2012).
N_ITER = 60
# The cut-offs tried for F1, the competition metric. The range is wide because naive
# Bayes pushes its probabilities towards 0 and 1, so its best cut can sit far from 0.5.
CUTS = np.round(np.arange(0.10, 0.91, 0.05), 2)
BALANCED = (0.5, 0.5)   # equal class priors, the Bayes-rule counterpart of class_weight="balanced"


# -- The models and their search spaces ------------------------------------------

def _logistic(**params):
    return LogisticRegression(solver="liblinear", max_iter=2000, random_state=RANDOM_STATE, **params)


class PCAShare(TransformerMixin, BaseEstimator):
    """PCA that keeps a SHARE of the columns as components (the fold widths differ a little,
    so a share travels across folds where a fixed number would not). Fitted on the rows
    it is given, so inside a search it only ever sees a training side (02, D13)."""

    def __init__(self, share=1.0):
        self.share = share

    def fit(self, X, y=None):
        keep = max(1, round(self.share * X.shape[1]))
        self.pca_ = PCA(n_components=keep, svd_solver="full").fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def _logistic_pca(share=1.0, **params):
    return Pipeline([("pca", PCAShare(share)), ("model", _logistic(**params))])


def _naive_bayes(**params):
    return GaussianNB(**params)


def _lda(**params):
    # lsqr is the solver that accepts shrinkage; with shrinkage=None it is plain LDA.
    return LinearDiscriminantAnalysis(solver="lsqr", **params)


MODELS = {
    "logistic regression": {
        "make": _logistic,
        "grid": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "l1_ratio": [0, 1],
                 "class_weight": [None, "balanced"]},
        "space": {"C": loguniform(1e-3, 1e2), "l1_ratio": [0, 1],
                  "class_weight": [None, "balanced"]},
    },
    # 02 (D13): the low-variance principal components carry noise for this linear model;
    # the share of components kept is chosen by the search, inside the folds.
    "logistic regression + PCA": {
        "make": _logistic_pca,
        "grid": {"share": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "C": [0.1, 1.0]},
        "space": {"share": uniform(0.3, 0.7), "C": loguniform(1e-2, 1e1)},
    },
    "Gaussian naive Bayes": {
        "make": _naive_bayes,
        "grid": {"var_smoothing": list(np.logspace(-12, 0, 13)), "priors": [None, BALANCED]},
        "space": {"var_smoothing": loguniform(1e-12, 1.0), "priors": [None, BALANCED]},
    },
    "LDA": {
        "make": _lda,
        "grid": {"shrinkage": [None, "auto", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                 "priors": [None, BALANCED]},
        "space": {"shrinkage": uniform(0.0, 1.0), "priors": [None, BALANCED]},
    },
}


def candidates(model, search, n_iter=N_ITER, random_state=RANDOM_STATE):
    """The settings one search tries: the library defaults, every grid point, or n_iter random draws."""
    spec = MODELS[model]
    if search == "default":
        return [{}]
    if search == "grid":
        return list(ParameterGrid(spec["grid"]))
    if search == "random":
        return list(ParameterSampler(spec["space"], n_iter=n_iter, random_state=random_state))
    raise ValueError(f"unknown search {search!r}")


# -- Scoring candidates on prepared folds ------------------------------------------

# Principle exclusion (decision rule of 02): random_noise is a planted column of random
# numbers. Selectors are tested on it in 03; a model on "all features" never reads it.
EXCLUDED = ("random_noise",)


def all_columns(names):
    """Every model column of a fold except the principle exclusions."""
    return [str(n) for n in names if str(n) not in EXCLUDED]


def positions(names, kept):
    """Positions of the kept column names in one fold's matrix (a name the fold lacks is skipped)."""
    where = {str(name): j for j, name in enumerate(names)}
    return [where[str(name)] for name in kept if str(name) in where]


def fit_model(model, params, X, y, dates=None):
    """Fit one setting of a model. A model marked `dated` (the time-ordered stacking)
    also receives the purchase date of each training row (NaT for the ghost rows), so
    it can build its own internal folds in time order."""
    estimator = MODELS[model]["make"](**params)
    if MODELS[model].get("dated"):
        return estimator.fit(X, y, dates=dates)
    return estimator.fit(X, y)


def fold_probabilities(model, params, prepared, kept):
    """Validation probabilities of one setting on every prepared fold.

    `kept` is the list of column names the model sees, or None for every column.
    """
    out = []
    for fold in prepared:
        cols = list(range(len(fold["names"]))) if kept is None else positions(fold["names"], kept)
        dates = fold["train_rows"]["purchase_date"].to_numpy() if "train_rows" in fold else None
        fitted = fit_model(model, params, fold["X_fit"][:, cols], fold["y_fit"], dates)
        out.append(fitted.predict_proba(fold["X_score"][:, cols])[:, 1])
    return out


def best_cut(probabilities, truths, cuts=CUTS):
    """The cut-off with the highest mean F1 over the folds (ties go to the lower cut)."""
    f1 = [np.mean([f1_score(t, p >= c) for p, t in zip(probabilities, truths)]) for c in cuts]
    return float(cuts[int(np.argmax(f1))])


# Settings of one search scored in parallel when > 1 (05 sets it; the results do not
# depend on it, every fit has its own seed). The extra models (boosting.py,
# gbm_libraries.py) are registered in MODELS on import, so the workers import them too.
SEARCH_JOBS = 1
EXTRA_MODULES = []


def _score_setting(model, params, prepared, kept, truths, modules):
    import importlib
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    # a parallel worker does not inherit the notebook's filters; fits that stop at max_iter are expected
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    for name in modules:   # a fresh worker registers the extra models in its own MODELS
        importlib.import_module(name)
    probs = fold_probabilities(model, params, prepared, kept)
    return {"params": params, "AUC": np.mean([roc_auc_score(t, p) for p, t in zip(probs, truths)]),
            "probabilities": probs}


def search(model, settings, prepared, kept):
    """Score every setting on the prepared folds by mean AUC; return the best setting,
    its cut-off (chosen on the same folds) and the table of every setting."""
    truths = [fold["y_score"] for fold in prepared]
    if SEARCH_JOBS > 1 and len(settings) > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=SEARCH_JOBS)(delayed(_score_setting)(model, params, prepared, kept, truths,
                                                                        tuple(EXTRA_MODULES))
                                               for params in settings)
    else:
        results = [_score_setting(model, params, prepared, kept, truths, ()) for params in settings]
    table = pd.DataFrame(results)
    best = int(table["AUC"].idxmax())
    return {"params": table.loc[best, "params"], "AUC": float(table.loc[best, "AUC"]),
            "cut": best_cut(table.loc[best, "probabilities"], truths),
            "table": table.drop(columns="probabilities")}


def scores(truth, probability, cut):
    """AUC, F1, precision and recall of one block at one cut-off."""
    said = probability >= cut
    return {"AUC": roc_auc_score(truth, probability), "F1": f1_score(truth, said),
            "precision": precision_score(truth, said, zero_division=0),
            "recall": recall_score(truth, said), "predicted 1": float(said.mean())}


# -- Nested time-based cross-validation --------------------------------------------

def nested_time_cv(frame, y, outer_folds, recipe, prepare, select, arms, n_iter=N_ITER, progress=None):
    """Estimate whole modelling procedures with nested time-based cross-validation.

    For each outer fold (training rows before a half-year, 90-day gap, the block):

    1. the outer training rows are split into inner time folds (the last three
       half-years, same 90-day gap) and prepared once;
    2. `select()` (forward selection) is fitted on the outer training side;
    3. for each arm (model, search, feature set) the search chooses a setting on
       the inner folds by AUC, and the cut-off with the best inner F1;
    4. that setting is refitted on the outer training side and scored ONCE on the
       outer block, which took no part in steps 1-3.

    `arms` maps an arm name to (model, search, use_selection). Returns
    {arm: DataFrame with one row per outer fold} (the format `board` reads) and
    the columns kept in each outer fold.
    """
    outer = FoldProcessor(recipe, prepare=prepare).fit(frame, y, outer_folds)
    results = {arm: [] for arm in arms}
    kept_per_fold = []
    for (train_at, _), fold in zip(outer_folds, outer):
        # 1. inner folds from the dated outer training rows; `prepare` adds the ghost rows
        part = frame.iloc[train_at]
        inner = FoldProcessor(recipe, prepare=prepare).fit(
            part, y.iloc[train_at], inner_time_folds(part["purchase_date"]))
        # 2. feature selection on the outer training side
        selector = select()
        selector.set_context(fold["train_rows"], fold["train_outcome"], recipe, fold["names"])
        kept = [str(n) for n in fold["names"][selector.fit(fold["X_fit"], fold["y_fit"]).get_support()]]
        kept_per_fold.append(kept)
        for arm, (model, how, selected) in arms.items():
            columns = kept if selected else all_columns(fold["names"])
            # 3. the search, on the inner folds only
            chosen = search(model, candidates(model, how, n_iter), inner, columns)
            # 4. refit on the outer training side, score the outer block once
            probability = fold_probabilities(model, chosen["params"], [fold], columns)[0]
            results[arm].append({**scores(fold["y_score"], probability, chosen["cut"]),
                                 "cut": chosen["cut"], "inner AUC": chosen["AUC"],
                                 "params": chosen["params"], "probability": probability,
                                 "truth": fold["y_score"], "n": len(columns or fold["names"]),
                                 "rows": len(fold["y_fit"]),
                                 "train positive rate": float(np.mean(fold["y_fit"]))})
        if progress is not None:
            progress(len(kept_per_fold))
    return {arm: pd.DataFrame(rows) for arm, rows in results.items()}, kept_per_fold
