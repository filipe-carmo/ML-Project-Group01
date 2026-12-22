"""Time-based folds for the 90-day repeat-purchase notebooks.

`test.csv` is later than every row of `train.csv`, so every fold trains on the
past and validates on the next half-year. A purchase's label looks 90 days ahead,
so the training rows of a fold stop 90 days before its block starts.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

RANDOM_STATE = 42


def tidy_name(name):
    """Column name with every run of spaces or symbols turned into one underscore, in English.

    The transaction columns arrive as "Total a Pagar", "Total Desc_ Linha", ...;
    apply the same renaming to train.csv and test.csv right after reading them.
    """
    tidy = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")
    return ENGLISH_NAMES.get(tidy, tidy)


# The nine invoice columns arrive with Portuguese names; every other column is already English.
ENGLISH_NAMES = {"Total_a_Pagar": "total_payable", "Total_Bruto": "gross_total",
                 "Total_Liquido": "net_total", "Total_Imp": "tax_total", "Total_Portes": "shipping_total",
                 "Total_Desc_Global": "global_discount", "Total_Desc_Linha": "line_discount",
                 "Custo": "cost", "N_Detalhes": "n_line_items"}


def time_folds(dates, starts, end, purge_days=90):
    """Expanding-window folds: train on the past, validate on the next block.

    `starts` are the first days of the validation blocks and `end` closes the
    last one. Training rows stop `purge_days` before a block starts, because
    the target of a purchase looks 90 days ahead: a purchase made 30 days
    before the block has a label decided by purchases INSIDE the block.
    Returns a list of (train_positions, validation_positions).
    """
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    bounds = list(pd.to_datetime(starts)) + [pd.Timestamp(end)]
    folds = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        validation = np.flatnonzero((dates >= start) & (dates < stop))
        train = np.flatnonzero(dates < start - pd.Timedelta(days=purge_days))
        folds.append((train, validation))
    return folds


def half_year_starts(first, end):
    """First days of the half-years from `first` that end on or before `end`."""
    return [s for s in pd.date_range(first, end, freq="6MS") if s + pd.DateOffset(months=6) <= end]


def inner_time_folds(dates, n_blocks=3, purge_days=90):
    """The folds a training side uses to choose anything inside it (nested validation).

    The last `n_blocks` complete half-years of `dates` are the validation blocks,
    each trained on the rows at least `purge_days` before it. Rows with no date
    (ghost rows) are left out; the caller adds them to every training side.
    """
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    end = dates.max() + pd.Timedelta(days=1)
    return time_folds(dates, half_year_starts("2000-01-01", end)[-n_blocks:], end, purge_days=purge_days)


def fold_label(start):
    """'2024 H1' for a block that starts on 1 January 2024."""
    start = pd.Timestamp(start)
    return f"{start.year} H{1 + (start.month > 6)}"
