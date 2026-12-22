"""Preprocessing inside one fold, and the fold processor.

`fold_matrices` fits the whole recipe (outliers, flags, fill, log1p, encoding,
scaling) on a fold's training rows and only transforms its validation rows.
`FoldProcessor` runs it ONCE per fold and keeps the matrices, so every
selector, model and setting compared on a fold reads the same prepared data.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler, TargetEncoder)


SCALERS = {"none": None, "standard": StandardScaler,
           "min-max": MinMaxScaler, "robust": RobustScaler}


def outside_fences(frame, columns, rule="iqr", k=1.5):
    """True for rows with a named column beyond its fences; a gap counts as inside."""
    values = frame[columns]
    if rule == "iqr":
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:
        mean, sd = values.mean(), values.std(ddof=0)
        low, high = mean - k * sd, mean + k * sd
    within = values.ge(low) & values.le(high)
    return ~(within | values.isna()).all(axis=1)


# One-hot merges the levels with fewer training rows than this into one column.
RARE_LEVEL_MIN = 10


def _make_encoder(name, min_frequency=RARE_LEVEL_MIN):
    if name == "one-hot":
        # min_frequency groups levels with fewer training rows into one
        # "infrequent" column; unseen levels fall into it as well.
        # None keeps every level (an unseen level is then all zeros).
        return OneHotEncoder(handle_unknown="infrequent_if_exist",
                             min_frequency=min_frequency, sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "target":
        # Cross-fitted inside the training rows; unseen levels get the global mean.
        return TargetEncoder()
    raise ValueError(f"unknown encoder {name!r}")


def fold_matrices(train, test, y_train, recipe):
    """Return (A_train, A_test, names, y_train) for ONE fold, every step fitted on `train`.

    Order: outlier rule -> missing-value flags -> fill -> log1p -> encode -> scale
    -> (optional) principal components.
    `recipe` keys: numeric, categorical, fill_numeric, fill_categorical,
    indicators, outliers, log1p, encoding, min_frequency, scaler, pca.
    """
    numeric, categorical = list(recipe["numeric"]), list(recipe["categorical"])
    train, test = train.copy(), test.copy()
    logged = [c for c in recipe.get("log1p", []) if c in numeric]

    # 1. OUTLIERS first, so no fence is drawn over values the fill invented.
    outliers = recipe.get("outliers", "keep")
    if outliers == "winsorize 1/99":
        low, high = train[logged].quantile(0.01), train[logged].quantile(0.99)
        train[logged] = train[logged].clip(low, high, axis=1)
        test[logged] = test[logged].clip(low, high, axis=1)
    elif outliers in ("drop IQR 1.5x", "drop |z| > 3"):
        rule, k = ("iqr", 1.5) if outliers.startswith("drop IQR") else ("z", 3)
        keep = ~outside_fences(train, logged, rule, k)
        train, y_train = train[keep], y_train[keep]

    # 2. Flags record where a value was missing, before the fill hides it.
    for column in recipe.get("indicators", []):
        for half in (train, test):
            half[column + "_was_missing"] = half[column].isna().astype(float)
        numeric.append(column + "_was_missing")

    # 3. FILL, from the training rows only.
    fill = recipe.get("fill_numeric", "median")
    if fill == "structural":
        # A first purchase has no history, and one previous purchase has no
        # spread and no gap between previous purchases: those cells cannot exist,
        # so they get 0 (the count column already tells the model why).
        history = [c for c in numeric
                   if c.startswith("prior_") or c == "days_since_previous_purchase"]
        needs_two = [c for c in ("prior_std_purchase_value", "prior_mean_gap_days",
                                 "prior_std_gap_days") if c in numeric]
        for half in (train, test):
            first = half["prior_purchase_count"] == 0
            single = half["prior_purchase_count"] == 1
            half.loc[first, history] = half.loc[first, history].fillna(0)
            half.loc[single, needs_two] = half.loc[single, needs_two].fillna(0)
            if recipe.get("two_gap_spread") and "prior_std_gap_days" in numeric:
                # two previous purchases give one gap, and one gap has no spread (02, D4c)
                pair = half["prior_purchase_count"] == 2
                half.loc[pair, "prior_std_gap_days"] = half.loc[pair, "prior_std_gap_days"].fillna(0)
        fill = "median"
    block_train = train[numeric].astype(float)
    block_test = test[numeric].astype(float)
    if fill == "knn":
        scale = StandardScaler().fit(block_train)
        imputer = KNNImputer(n_neighbors=5).fit(scale.transform(block_train))
        filled_train = scale.inverse_transform(imputer.transform(scale.transform(block_train)))
        filled_test = scale.inverse_transform(imputer.transform(scale.transform(block_test)))
    else:
        imputer = (SimpleImputer(strategy="constant", fill_value=0) if fill == "zero"
                   else SimpleImputer(strategy=fill)).fit(block_train)
        filled_train, filled_test = imputer.transform(block_train), imputer.transform(block_test)

    # 4. log1p: fits nothing; negatives go to 0 first because log1p(-1) is undefined.
    if outliers == "log1p" or recipe.get("always_log1p"):
        where = [numeric.index(c) for c in logged]
        filled_train[:, where] = np.log1p(np.clip(filled_train[:, where], 0, None))
        filled_test[:, where] = np.log1p(np.clip(filled_test[:, where], 0, None))

    # 5. ENCODE the labels.
    names = []
    cat_train = np.empty((len(train), 0))
    cat_test = np.empty((len(test), 0))
    encoding = recipe.get("encoding", "one-hot")
    if categorical:
        labels = (SimpleImputer(strategy="constant", fill_value="(missing)")
                  if recipe.get("fill_categorical", "mode") == "own level"
                  else SimpleImputer(strategy="most_frequent"))
        if recipe.get("fill_categorical") == "customer mode" and "customer_id" in train:
            # A gap takes the customer's most frequent level in the TRAINING rows
            # (validation/test rows are never read); the global mode fills the rest.
            usual = train.groupby("customer_id")[categorical].agg(
                lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
            for half in (train, test):
                known = usual.reindex(half["customer_id"]).set_axis(half.index)
                half[categorical] = half[categorical].astype(object).fillna(known)
        as_text = [half[categorical].astype(object).where(half[categorical].notna(), np.nan)
                   for half in (train, test)]
        labels.fit(as_text[0])
        text_train, text_test = (labels.transform(block).astype(str) for block in as_text)
        if encoding == "count":
            shares = [pd.Series(text_train[:, j]).value_counts(normalize=True)
                      for j in range(len(categorical))]
            cat_train = np.column_stack([pd.Series(text_train[:, j]).map(shares[j]).to_numpy()
                                         for j in range(len(categorical))])
            cat_test = np.column_stack([pd.Series(text_test[:, j]).map(shares[j]).fillna(0).to_numpy()
                                        for j in range(len(categorical))])
            names = [f"{c}_count" for c in categorical]
        else:
            encoder = _make_encoder(encoding, recipe.get("min_frequency", RARE_LEVEL_MIN))
            cat_train = (encoder.fit_transform(text_train, np.asarray(y_train))
                         if encoding == "target" else encoder.fit_transform(text_train))
            cat_test = encoder.transform(text_test)
            names = list(encoder.get_feature_names_out(categorical))

    # 6. SCALE with the training rows' statistics. One-hot indicators stay 0/1.
    make = SCALERS[recipe.get("scaler", "standard")]
    if make is not None:
        fitted = make().fit(filled_train)
        filled_train, filled_test = fitted.transform(filled_train), fitted.transform(filled_test)
        if encoding != "one-hot" and cat_train.shape[1]:
            fitted = make().fit(cat_train)
            cat_train, cat_test = fitted.transform(cat_train), fitted.transform(cat_test)

    A_train, A_test = np.hstack([cat_train, filled_train]), np.hstack([cat_test, filled_test])
    names = np.asarray(names + numeric)

    # 7. PRINCIPAL COMPONENTS (02, D13), fitted on the training rows only. `pca` is the
    # share of the columns kept as components (0.7 keeps the 70% with the most variance).
    if recipe.get("pca"):
        keep = max(1, round(recipe["pca"] * A_train.shape[1]))
        axes = PCA(n_components=keep, svd_solver="full").fit(A_train)
        A_train, A_test = axes.transform(A_train), axes.transform(A_test)
        names = np.asarray([f"pc{i + 1}" for i in range(keep)])
    return A_train, A_test, names, y_train


# -- Fold-matrix cache --------------------------------------------------------
#
# The same recipe is often fitted on exactly the same training rows many times:
# in 03 every selector setting and every method of the nested search reuses the
# rows of one inner fold. As in the course's FoldCache (fit the preprocessing once
# per fold, reuse the matrices for every candidate), the encoded matrices are kept
# and reused. The key holds the training rows, their target, the validation rows
# and the recipe, so a fit is only reused for the very same fold: scores are
# identical with or without the cache, only the run time changes.

_FOLD_CACHE = OrderedDict()
_FOLD_CACHE_SIZE = 64   # about 64 folds of matrices; the oldest is dropped first


def _fold_key(train, test, y_train, recipe):
    digest = hashlib.md5()
    for part in (train, test):
        digest.update(pd.util.hash_pandas_object(part, index=True).to_numpy().tobytes())
        digest.update(repr(list(part.columns)).encode())
    digest.update(np.asarray(y_train, dtype=float).tobytes())
    digest.update(repr(sorted(recipe.items())).encode())
    return digest.hexdigest()


def cached_fold_matrices(train, test, y_train, recipe):
    """fold_matrices, reused when the same rows and recipe come back."""
    key = _fold_key(train, test, y_train, recipe)
    if key in _FOLD_CACHE:
        _FOLD_CACHE.move_to_end(key)
        return _FOLD_CACHE[key]
    result = fold_matrices(train, test, y_train, recipe)
    _FOLD_CACHE[key] = result
    if len(_FOLD_CACHE) > _FOLD_CACHE_SIZE:
        _FOLD_CACHE.popitem(last=False)
    return result


# -- The fold processor -----------------------------------------------------------

class FoldProcessor:
    """Prepare every fold once and keep it.

    `fit(frame, y, folds)` takes the raw rows, the target and a list of
    (training positions, validation positions). For each fold it applies
    `prepare` (row-level steps such as adding the ghost rows to the training
    side), fits the recipe on the training rows and transforms both sides.
    Iterating over the processor gives one dict per fold:

    * ``X_fit``, ``y_fit``: the prepared training matrix and its target;
    * ``X_score``, ``y_score``: the prepared validation matrix and its target;
    * ``names``: the model column names (the same order as the matrices);
    * ``train_rows``, ``train_outcome``: the raw training rows after `prepare`,
      for a selector that has to split them by date itself;
    * ``score_rows``: the raw validation rows.

    Everything that reads the folds afterwards (every model, every setting of a
    search, every selector) reuses these matrices instead of refitting them.
    """

    def __init__(self, recipe, prepare=None):
        self.recipe = recipe
        self.prepare = prepare
        self.folds_ = None   # set by fit()

    def fit(self, frame, y, folds):
        self.folds_ = []
        for train_at, score_at in folds:
            train, test = frame.iloc[train_at], frame.iloc[score_at]
            y_train, y_test = y.iloc[train_at], y.iloc[score_at]
            if self.prepare is not None:
                train, test, y_train = self.prepare(train, test, y_train)
            X_fit, X_score, names, y_fit = cached_fold_matrices(train, test, y_train, self.recipe)
            self.folds_.append({"X_fit": X_fit, "y_fit": np.asarray(y_fit),
                                "X_score": X_score, "y_score": np.asarray(y_test),
                                "names": names, "train_rows": train, "train_outcome": y_train,
                                "score_rows": test})
        return self

    def __len__(self):
        return len(self.folds_)

    def __iter__(self):
        return iter(self.folds_)

    def __getitem__(self, position):
        return self.folds_[position]
