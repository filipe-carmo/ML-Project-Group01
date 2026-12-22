"""Scoring a recipe on the folds and reading a comparison.

`heldout_scores` scores one recipe (and optionally a selector) with the
measuring instrument on every fold; `board` and `decide` turn several such runs
into one table and one decision, by the rule every notebook states once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from folds import RANDOM_STATE
from preprocessing import FoldProcessor


# -- The instrument and the scorer ---------------------------------------------

def instrument():
    """The measuring instrument of every board: a plain logistic regression."""
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)


def heldout_scores(frame, y, folds, recipe, prepare=None, select=None):
    """Score one recipe on every fold; one row per fold.

    `prepare(train, test, y_train)` applies a row-level treatment under test and
    returns (train, test, y_train); it may remove TRAINING rows, never test rows.
    `select()` builds an unfitted selector for the encoded training matrix.
    The folds are prepared once by `FoldProcessor` and read from there.
    """
    rows = []
    for fold in FoldProcessor(recipe, prepare=prepare).fit(frame, y, folds):
        A_train, A_test, names, y_fit = fold["X_fit"], fold["X_score"], fold["names"], fold["y_fit"]
        y_test = fold["y_score"]
        keep = np.ones(len(names), dtype=bool)
        selector = None
        if select is not None:
            selector = select()
            # A selector that validates internally (forward selection) needs the raw
            # training rows, to split them by date and refit the preprocessing per split.
            if hasattr(selector, "set_context"):
                selector.set_context(fold["train_rows"], fold["train_outcome"], recipe, names)
            selector = selector.fit(A_train, np.asarray(y_fit))
            keep = selector.get_support()
        model = instrument().fit(A_train[:, keep], y_fit)
        probability = model.predict_proba(A_test[:, keep])[:, 1]
        rows.append({"F1": f1_score(y_test, probability >= 0.5),
                     "AUC": roc_auc_score(y_test, probability),
                     "predicted 1": float((probability >= 0.5).mean()),
                     "probability": probability, "truth": np.asarray(y_test),
                     "n": int(keep.sum()), "rows": len(y_fit),
                     "train positive rate": float(np.mean(y_fit)),
                     "kept": list(names[keep]), "iterations": int(model.n_iter_[0])})
    return pd.DataFrame(rows)


# -- Reading a comparison -------------------------------------------------------

def sem(values):
    """Standard error of the mean: how far the mean would move on new folds."""
    values = np.asarray(values, dtype=float)
    return values.std(ddof=1) / np.sqrt(len(values))


def paired_delta(scores, reference):
    """Mean fold-by-fold gain over `reference`, its SEM, one-sided p, wins and verdict.

    The gain divided by its SEM is the statistic of a paired t-test over the
    folds. "better" means a one-sided p below 0.05 (with 9 folds, a gain above
    1.86 SEM); "worse" is the same distance below zero; anything between is read
    as NO difference ("inside the noise"). The folds share training rows, so the
    p-value is a guide, not an exact probability.
    """
    delta = np.asarray(scores, dtype=float) - np.asarray(reference, dtype=float)
    error = sem(delta)
    critical = student_t.ppf(0.95, len(delta) - 1)
    p_value = float(student_t.sf(delta.mean() / error, len(delta) - 1)) if error > 0 else np.nan
    verdict = ("identical" if not delta.any()
               else "inside the noise" if abs(delta.mean()) <= critical * error
               else "better" if delta.mean() > 0 else "worse")
    return {"gain": delta.mean(), "SEM": error, "p": p_value,
            "wins": f"{int((delta > 0).sum())}/{len(delta)}", "verdict": verdict}


def board(runs, reference, metric="AUC"):
    """One row per arm: mean AUC, mean F1, share predicted 1, width, and the
    paired gain over `reference` on `metric`."""
    rows = {}
    for name, run in runs.items():
        row = {"AUC": run["AUC"].mean(), "F1": run["F1"].mean(),
               "predicted 1": run["predicted 1"].mean(),
               "columns": run["n"].mean(), "train rows": run["rows"].mean(),
               "train positive rate": (run["train positive rate"].mean()
                                       if "train positive rate" in run else np.nan)}
        if name != reference:
            row.update(paired_delta(run[metric], runs[reference][metric]))
        rows[name] = row
    return pd.DataFrame(rows).T


def decide(table, reference, validation=None):
    """The decision rule every section uses, stated once.

    Adopt the arm with the largest gain among those whose verdict is "better"
    (one-sided paired p < 0.05); if none is, keep the reference.

    One exception: `validation` names the arm that corrects values the data
    prove wrong (an impossible code or sign, a blank with an exact answer, a gap
    that cannot exist). Data validation comes before modelling, so this arm is
    adopted whatever its score; the board still reports what it costs or gains.
    """
    if validation is not None:
        return validation
    better = table[table.get("verdict", pd.Series(dtype=object)) == "better"]
    if not better.empty:
        return better["gain"].astype(float).idxmax()
    return reference
