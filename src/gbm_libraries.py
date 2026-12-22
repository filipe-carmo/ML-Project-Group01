"""XGBoost, LightGBM, CatBoost and the Explainable Boosting Machine for 05_Boosting.

These four packages (xgboost, lightgbm, catboost, interpret) are not on the brief's list; the
instructors allowed them. The group uses them as the reference gradient-boosting libraries and
keeps the scikit-learn boosting models next to them. The final model uses scikit-learn only.
Each package is imported when one of its models is built, so reading the saved results does
not need it.

Importing this module registers them in `modelling.MODELS`. One thread per fit: the
search runs the settings in parallel instead. No early stopping (see boosting.py).
"""

from __future__ import annotations

from scipy.stats import loguniform, randint, uniform

import modelling
from folds import RANDOM_STATE


def _xgboost(**params):
    from xgboost import XGBClassifier
    return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=1,
                         random_state=RANDOM_STATE, **params)


def _lightgbm(**params):
    from lightgbm import LGBMClassifier
    # subsample only acts with subsample_freq > 0 (bagging every iteration)
    return LGBMClassifier(subsample_freq=1, n_jobs=1, verbose=-1, random_state=RANDOM_STATE, **params)


def _catboost(**params):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(thread_count=1, verbose=0, allow_writing_files=False,
                              random_seed=RANDOM_STATE, **params)


def _ebm(**params):
    from interpret.glassbox import ExplainableBoostingClassifier
    # validation_size=0 turns off the library's early stopping on a random 15% of the rows
    # (the project's rule: nothing is chosen on random splits), so the number of boosting
    # rounds is searched like n_estimators; one bag, because without a validation split
    # every bag would see the same rows.
    return ExplainableBoostingClassifier(validation_size=0, outer_bags=1, n_jobs=1,
                                         random_state=RANDOM_STATE, **params)


LIBRARIES = {
    "XGBoost": {
        "make": _xgboost,
        "space": {"n_estimators": randint(50, 500), "learning_rate": loguniform(0.01, 0.3),
                  "max_depth": randint(1, 7), "min_child_weight": loguniform(1, 50),
                  "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
                  "reg_lambda": loguniform(0.01, 20.0), "gamma": uniform(0.0, 2.0)},
    },
    "LightGBM": {
        "make": _lightgbm,
        "space": {"n_estimators": randint(50, 500), "learning_rate": loguniform(0.01, 0.3),
                  "num_leaves": randint(4, 64), "min_child_samples": randint(10, 200),
                  "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
                  "reg_lambda": loguniform(0.01, 20.0)},
    },
    "CatBoost": {
        "make": _catboost,
        "space": {"iterations": randint(100, 400), "learning_rate": loguniform(0.01, 0.3),
                  "depth": randint(2, 7), "l2_leaf_reg": loguniform(1.0, 30.0),
                  "random_strength": loguniform(0.1, 10.0), "bagging_temperature": uniform(0.0, 1.0)},
    },
    "EBM": {
        "make": _ebm,
        "space": {"max_rounds": randint(50, 1500), "learning_rate": loguniform(0.005, 0.1),
                  "interactions": [0, 5, 10, 20], "max_leaves": [2, 3, 4],
                  "min_samples_leaf": randint(2, 60), "max_bins": [32, 64, 256]},
    },
}
modelling.MODELS.update(LIBRARIES)
if __name__ not in modelling.EXTRA_MODULES:
    modelling.EXTRA_MODULES.append(__name__)
