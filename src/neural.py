"""Multi-layer perceptrons for 08_Neural_Networks.

Importing this module registers a single MLP and a bagged MLP in `modelling.MODELS`.
Early stopping stays off: it holds out a random share of the training rows, which mixes
later purchases into the fit of earlier ones; the number of epochs is searched instead.
The space follows the group's network study: ten architectures from nearly linear to
three layers, searched together with the penalty, since a large network with a strong
penalty can behave like a small one.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import loguniform
from sklearn.ensemble import BaggingClassifier
from sklearn.neural_network import MLPClassifier

import modelling
from folds import RANDOM_STATE

ARCHITECTURES = [(8,), (16,), (32,), (64,), (16, 8), (32, 16), (64, 32), (32, 16, 8), (64, 32, 16), (128, 64, 32)]
BAGS = 10


class BootstrapMLP(MLPClassifier):
    """MLP that accepts the bootstrap of BaggingClassifier as repeated rows (MLPClassifier takes no
    sample_weight in older versions, and a batch of only zero weights would fail)."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is not None:
            repeat = np.asarray(sample_weight).round().astype(int)
            X, y = np.repeat(X, repeat, axis=0), np.repeat(np.asarray(y), repeat)
        return super().fit(X, y)


def _mlp(**params):
    return MLPClassifier(early_stopping=False, random_state=RANDOM_STATE, **params)


def _bagged_mlp(**params):
    # bootstrap draws of the training rows; out-of-bag scoring stays off (those rows are random)
    return BaggingClassifier(BootstrapMLP(early_stopping=False, random_state=RANDOM_STATE, **params),
                             n_estimators=BAGS, n_jobs=1, random_state=RANDOM_STATE)


SPACE = {"hidden_layer_sizes": ARCHITECTURES, "activation": ["relu", "tanh", "logistic"],
         "alpha": loguniform(1e-3, 30), "learning_rate_init": loguniform(1e-4, 1e-2),
         "batch_size": [64, 200, 512], "max_iter": [50, 100, 200, 400]}

NEURAL = {
    "MLP": {"make": _mlp, "space": SPACE},
    "bagged MLP": {"make": _bagged_mlp, "space": SPACE},
}
modelling.MODELS.update(NEURAL)
if __name__ not in modelling.EXTRA_MODULES:
    modelling.EXTRA_MODULES.append(__name__)
