"""The row-level steps 02_Preprocessing can adopt, rebuilt by the later notebooks.

Every function here reads one row at a time (or, for the ghost rows and the
customer's past rate, only the training side), so it can be applied to any rows
without fitting anything on validation or test rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from folds import RANDOM_STATE


def _ratio(top, bottom):
    return (top / bottom.where(bottom > 0)).astype(float)


ENGINEERED = {
    "overdue_ratio": lambda f: _ratio(f["days_since_previous_purchase"], f["prior_mean_gap_days"]),
    "recent_share": lambda f: _ratio(f["purchase_count_90d"], f["purchase_count_365d"]),
    "purchases_per_year": lambda f: _ratio(f["prior_purchase_count"], f["customer_tenure_days"] / 365),
    "spend_per_purchase_365d": lambda f: _ratio(f["spend_365d"], f["purchase_count_365d"]),
    "discount_share": lambda f: _ratio(f["line_discount"], f["gross_total"]),
    "margin_rate": lambda f: _ratio(f["net_total"] - f["cost"], f["net_total"]),
}


def engineered_features(frame):
    """The ratio features D9 tested (stateless: each reads one row); the recipe lists the ones adopted."""
    return frame.assign(**{name: rule(frame) for name, rule in ENGINEERED.items()})


def repair_impossible_values(frame):
    """02, D2: undo the sign flips (proved by total / count and the window order);
    the 1e9 placeholders and the -4 day codes become gaps. Reads one row at a time."""
    frame = frame.copy()
    for col in ("prior_mean_purchase_value", "spend_365d"):
        frame.loc[frame[col] >= 1e8, col] = np.nan
        flipped = frame[col] < 0
        frame.loc[flipped, col] = -frame.loc[flipped, col]
    for col in ("days_since_previous_purchase", "prior_mean_gap_days"):
        frame.loc[frame[col] == -4, col] = np.nan
    return frame


def recover_mean(frame):
    """02, D3: a missing mean purchase value is total / count of the same row."""
    frame = frame.copy()
    gap = frame["prior_mean_purchase_value"].isna() & (frame["prior_purchase_count"] > 0)
    frame.loc[gap, "prior_mean_purchase_value"] = (
        frame.loc[gap, "prior_total_spend"] / frame.loc[gap, "prior_purchase_count"])
    return frame


# Five further features from the group's exploration, tested on board D9c of
# 02_Preprocessing; each reads one row. A sixth,
# purchase_count_365d / 365, is a rescaled copy of a column and is left out.
TEAM_FEATURES = {
    "margin": lambda f: f["net_total"] - f["cost"],
    "discount_rate": lambda f: ((f["global_discount"].fillna(0) + f["line_discount"].fillna(0))
                                / f["gross_total"].where(f["gross_total"] != 0)).fillna(0).clip(0, 1),
    "ticket_vs_prior_mean": lambda f: (f["net_total"] / f["prior_mean_purchase_value"]
                                       .where(f["prior_mean_purchase_value"] != 0)).fillna(1.0),
    "spend_trend_90_365": lambda f: (f["spend_90d"] / (f["spend_365d"] / 4.0)
                                     .where(f["spend_365d"] != 0)).fillna(1.0),
    "purchase_gap_diff": lambda f: f["days_since_previous_purchase"] - f["prior_mean_gap_days"],
}


def team_features(frame):
    """The features D9c tested; the recipe lists the ones adopted."""
    return frame.assign(**{name: rule(frame) for name, rule in TEAM_FEATURES.items()})


# D12b: the calendar of the purchase. Month as a point on a circle (December is next
# to January), the day of the week and the quarter. No year: the test rows are later
# than every training year, so a year column would only ever be extrapolated.
CALENDAR_NUMERIC = ["purchase_month_sin", "purchase_month_cos", "purchase_dow"]
CALENDAR_CATEGORICAL = ["purchase_quarter"]


def calendar_features(frame):
    """D12b: month (sine and cosine), day of week and quarter of the purchase date.
    Stateless; a row with no date (ghost row) gets gaps, filled like any other."""
    frame = frame.copy()
    date = pd.to_datetime(frame["purchase_date"])
    month = date.dt.month
    frame["purchase_month_sin"] = np.sin(2 * np.pi * month / 12.0)
    frame["purchase_month_cos"] = np.cos(2 * np.pi * month / 12.0)
    frame["purchase_dow"] = date.dt.dayofweek.astype(float)
    frame["purchase_quarter"] = date.dt.quarter.map({1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"})
    return frame


# D12c and D12d: further ratios of the same row, tested on the boards of 02.
REFINED_RATIOS = {
    "spend_recent_share": lambda f: _ratio(f["spend_90d"], f["spend_365d"]),
    "total_discount_share": lambda f: _ratio(f["global_discount"].fillna(0) + f["line_discount"].fillna(0),
                                             f["gross_total"]),
    "tenure_capped_freq": lambda f: _ratio(f["prior_purchase_count"], f["customer_tenure_days"].clip(lower=30) / 365.0),
}
BASKET_MIX = {
    "value_per_line_item": lambda f: _ratio(f["net_total"], f["n_line_items"]),
    "effective_tax_rate": lambda f: _ratio(f["tax_total"], f["net_total"]),
    "shipping_share": lambda f: _ratio(f["shipping_total"], f["gross_total"]),
}


def refined_ratios(frame):
    """D12c: spend acceleration, total discount share and a purchase rate with tenure floored at 30 days."""
    return frame.assign(**{name: rule(frame) for name, rule in REFINED_RATIOS.items()})


def basket_mix_features(frame):
    """D12d: value per invoice line, tax over net and shipping over gross."""
    return frame.assign(**{name: rule(frame) for name, rule in BASKET_MIX.items()})


# The stateless steps 02 can adopt, by the name it writes to transformation_log.json.
ADOPTED_STEPS = {"repair impossible values": repair_impossible_values,
                 "recover mean from total / count": recover_mean,
                 "engineered features": engineered_features,
                 "team features": team_features,
                 "calendar features": calendar_features,
                 "refined ratios": refined_ratios,
                 "basket mix features": basket_mix_features}


def apply_steps(frame, steps):
    """Rebuild 02's stateless steps in order; a step this module does not know is an error,
    so a later notebook can never silently skip part of the adopted recipe."""
    unknown = [step for step in steps if step not in ADOPTED_STEPS]
    if unknown:
        raise ValueError(f"steps adopted in 02 but not rebuilt here: {unknown}")
    for step in steps:
        frame = ADOPTED_STEPS[step](frame)
    return frame


def recover_days_since(train_part, test_part):
    """02, D3: fill days_since_previous_purchase from TRAINING rows only.

    A gap to the previous row is only the true value when every earlier purchase
    of the customer is visible, so a value is recovered only when the number of
    earlier visible rows equals prior_purchase_count. Validation / test rows
    read the training rows only (all of them are earlier), never each other.
    """
    train_part, test_part = train_part.copy(), test_part.copy()
    seen = train_part.dropna(subset=["purchase_date"]).sort_values("purchase_date")
    by_customer = seen.groupby("customer_id")
    # Training rows: the earlier training rows of the same customer.
    count = by_customer.cumcount()
    previous = by_customer["purchase_date"].shift()
    fill = (seen["days_since_previous_purchase"].isna() & (count > 0)
            & (count == seen["prior_purchase_count"]))
    days = (seen["purchase_date"] - previous).dt.days
    train_part.loc[fill[fill].index, "days_since_previous_purchase"] = days[fill]
    # Validation / test rows: every training row is earlier, so take the last one.
    last = by_customer["purchase_date"].max()
    n_seen = by_customer.size()
    n_here = test_part["customer_id"].map(n_seen).fillna(0)
    fill = (test_part["days_since_previous_purchase"].isna() & (n_here > 0)
            & (n_here == test_part["prior_purchase_count"]))
    test_part.loc[fill, "days_since_previous_purchase"] = (
        test_part.loc[fill, "purchase_date"] - test_part.loc[fill, "customer_id"].map(last)).dt.days
    return train_part, test_part


def recompute_overdue_ratio(train_part, test_part):
    """D12a: overdue_ratio is built before the fold (stateless), so a days-since value
    recovered inside the fold (D3) never reached it. Rebuild it from the recovered value."""
    train_part, test_part = train_part.copy(), test_part.copy()
    for half in (train_part, test_part):
        if "overdue_ratio" in half.columns:
            half["overdue_ratio"] = ENGINEERED["overdue_ratio"](half)
    return train_part, test_part


# D12f: summaries learned without the target, fitted on the fold's training rows only.
RFM_COLUMNS = ["prior_purchase_count", "prior_total_spend", "prior_mean_gap_days",
               "customer_tenure_days", "days_since_previous_purchase"]
WINDOW_COLUMNS = ["purchase_count_30d", "spend_30d", "purchase_count_90d", "spend_90d",
                  "purchase_count_180d", "spend_180d", "purchase_count_365d", "spend_365d"]
ANOMALY_COLUMNS = ["net_total", "discount_share", "margin_rate"] + RFM_COLUMNS
UNSUPERVISED = ([f"km_dist_{i}" for i in range(5)] + [f"pca_window_{i}" for i in range(3)]
                + ["iso_anomaly_score"])


def _standardised(train_part, test_part, columns, log=False):
    fill = SimpleImputer(strategy="median").fit(train_part[columns])
    a, b = fill.transform(train_part[columns]), fill.transform(test_part[columns])
    if log:
        a, b = np.log1p(np.clip(a, 0, None)), np.log1p(np.clip(b, 0, None))
    scale = StandardScaler().fit(a)
    return scale.transform(a), scale.transform(b)


def unsupervised_features(train_part, test_part):
    """D12f: distances to 5 k-means centres of the recency/frequency/value columns, 3 principal
    axes of the window columns (log1p) and an isolation-forest anomaly score."""
    train_part, test_part = train_part.copy(), test_part.copy()
    a, b = _standardised(train_part, test_part, RFM_COLUMNS)
    centres = KMeans(n_clusters=5, n_init=10, random_state=RANDOM_STATE).fit(a)
    for i, (da, db) in enumerate(zip(centres.transform(a).T, centres.transform(b).T)):
        train_part[f"km_dist_{i}"], test_part[f"km_dist_{i}"] = da, db
    a, b = _standardised(train_part, test_part, WINDOW_COLUMNS, log=True)
    axes = PCA(n_components=3, random_state=RANDOM_STATE).fit(a)
    for i, (pa, pb) in enumerate(zip(axes.transform(a).T, axes.transform(b).T)):
        train_part[f"pca_window_{i}"], test_part[f"pca_window_{i}"] = pa, pb
    a, b = _standardised(train_part, test_part, ANOMALY_COLUMNS)
    forest = IsolationForest(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1).fit(a)
    train_part["iso_anomaly_score"] = forest.decision_function(a)
    test_part["iso_anomaly_score"] = forest.decision_function(b)
    return train_part, test_part


def recover_rows(train_part, test_part, row_steps):
    """The recoveries that read earlier TRAINING rows, in 02's order: days since the
    previous purchase (D3), then the overdue ratio rebuilt from it (D12a)."""
    if "recover days since" in row_steps:
        train_part, test_part = recover_days_since(train_part, test_part)
    if "recompute overdue ratio" in row_steps:
        train_part, test_part = recompute_overdue_ratio(train_part, test_part)
    return train_part, test_part


def fold_rows(train_part, test_part, y_train, ghosts, row_steps, target="repeat_purchase_90d"):
    """The row-level steps 02 adopted that need the fold, in 02's order: the
    days-since recovery (D3) and the overdue ratio rebuilt from it (D12a), then the
    ghost rows added to the training side (D1, filled from the customer if D1b
    adopted it)."""
    train_part, test_part = recover_rows(train_part, test_part, row_steps)
    if "add ghost rows" in row_steps:
        added = training_ghosts(ghosts, train_part, row_steps)
        train_part = pd.concat([train_part, added])
        y_train = pd.concat([y_train, added[target]])
    return train_part, test_part, y_train


def training_ghosts(ghosts, train_part, row_steps):
    """The ghost rows added to one training side (02, D1). When 02 adopted
    "fill ghost rows from customer", each ghost row's numeric gaps take its customer's
    median over that training side's dated rows; what is left is filled like any gap."""
    if "fill ghost rows from customer" not in row_steps:
        return ghosts
    numeric = [c for c in ghosts.columns if pd.api.types.is_numeric_dtype(ghosts[c])
               and c not in ("ID", "customer_id", "repeat_purchase_90d")]
    median = train_part.groupby("customer_id")[numeric].median()
    filled = ghosts.copy()
    filled[numeric] = filled[numeric].fillna(median.reindex(filled["customer_id"]).set_axis(filled.index))
    return filled


def customer_past_rate(train, test, y_train, smoothing=5, lag_days=90):
    """The customer's own repeat rate, from labels that were already KNOWN.

    A purchase's label is only known 90 days after it, so a row may use the
    labels of the same customer's training rows at least `lag_days` earlier.
    Validation/test rows use the training rows only. The rate is shrunk to the
    training mean with `smoothing` pseudo-rows, so one old purchase does not
    give a customer a rate of 0 or 1. Returns (train, test) with the column added.
    """
    train, test = train.copy(), test.copy()
    prior = float(np.mean(y_train))
    known = pd.DataFrame({"customer_id": train["customer_id"], "date": train["purchase_date"],
                          "y": np.asarray(y_train)}).dropna(subset=["date"])

    def rate(customer, date):
        rows = groups.get(customer)
        if rows is None:
            return prior
        seen = rows["y"][rows["date"] <= date - pd.Timedelta(days=lag_days)]
        return (seen.sum() + smoothing * prior) / (len(seen) + smoothing)

    groups = {c: g for c, g in known.groupby("customer_id")}
    for half in (train, test):
        half["customer_past_rate"] = [
            np.nan if pd.isna(d) else rate(c, d)
            for c, d in zip(half["customer_id"], half["purchase_date"])]
    return train, test
