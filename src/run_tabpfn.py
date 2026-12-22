"""TabPFN (tabular foundation model, in-context, no training) on the ML project's
10 outer time folds, as an open-ended comparison. Not part of the final model.

Run from notebooks/:  python run_tabpfn.py [--device cpu|cuda] [--n-estimators 8] [--folds 0-9]
Same recipe, same outer folds and ghost rows as 05-09. The F1 cut-off is chosen
on the 3 inner time folds of each outer training side (honest), like nested_time_cv.
Results are checkpointed per (variant, fold) in ../logs/tabpfn_nested.json, so a stopped
run resumes where it was.

Variants:
  tabpfn          every feature (minus random_noise)
  tabpfn+time     every feature + years since 2020-01-01 (ghost rows: missing)
  tabpfn window3y only the training rows of the last 3 years before the block (ghosts dropped)
"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path.cwd()))
from folds import tidy_name, time_folds, inner_time_folds
from preprocessing import FoldProcessor
from features import apply_steps, fold_rows
from modelling import all_columns, positions, best_cut, scores

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--n-estimators", type=int, default=8)
ap.add_argument("--folds", default="0-9")
ap.add_argument("--variants", default="tabpfn,tabpfn+time,tabpfn window3y")
ap.add_argument("--out", default="../logs/tabpfn_nested.json")
args = ap.parse_args()
a, b = map(int, args.folds.split("-"))
FOLDS = range(a, b + 1)
VARIANTS = args.variants.split(",")

from tabpfn import TabPFNClassifier


def make():
    kw = dict(n_estimators=args.n_estimators, random_state=42, ignore_pretraining_limits=True)
    if args.device != "auto":
        kw["device"] = args.device
    return TabPFNClassifier(**kw)


DATA, LOGS = Path("../data"), Path("../logs")
transformation = json.loads((LOGS / "transformation_log.json").read_text())["steps"][-1]["carries"]
selection = json.loads((LOGS / "feature_selection_log.json").read_text())["steps"][-1]["carries"]
RECIPE = {**selection["recipe"], "numeric": [c for c in selection["recipe"]["numeric"] if c != "random_noise"]}
TARGET, ROW_STEPS = "repeat_purchase_90d", transformation["row_steps"]

train = pd.read_csv(DATA / "train.csv").rename(columns=tidy_name)   # train only; test.csv is never read
train["purchase_date"] = pd.to_datetime(train["purchase_date"])
raw = [c for c in RECIPE["numeric"] + RECIPE["categorical"] if c in train.columns]
ghost_mask = train[raw].isna().all(axis=1)
ghosts = apply_steps(train[ghost_mask], transformation["steps"])
dated = apply_steps(train[~ghost_mask], transformation["steps"]).sort_values("purchase_date")
starts = pd.to_datetime(transformation["folds"])
folds = time_folds(dated["purchase_date"], starts, pd.Timestamp(transformation["folds_end"]),
                   purge_days=transformation["purge_days"])


def with_ghosts(fit_part, test_part, y_train):
    return fold_rows(fit_part, test_part, y_train, ghosts, ROW_STEPS)


T0 = pd.Timestamp("2020-01-01")


def years(rows):
    return ((pd.to_datetime(rows["purchase_date"]) - T0).dt.days / 365.25).to_numpy(dtype=float)


def predict(fold, variant):
    """Fit TabPFN on one prepared fold's training side and return the block's probabilities."""
    cols = positions(fold["names"], all_columns(fold["names"]))
    X, y, Xs = fold["X_fit"][:, cols].astype(float), np.asarray(fold["y_fit"]), fold["X_score"][:, cols].astype(float)
    if variant == "tabpfn+time":
        X = np.column_stack([X, years(fold["train_rows"])])
        Xs = np.column_stack([Xs, years(fold["score_rows"])])
    elif variant == "tabpfn window3y":
        d = pd.to_datetime(fold["train_rows"]["purchase_date"]).to_numpy()
        cut = pd.to_datetime(fold["score_rows"]["purchase_date"]).min() - pd.Timedelta(days=90)
        age = (np.datetime64(cut) - d) / np.timedelta64(1, "D") / 365.25
        keep = ~np.isnan(age) & (age <= 3)
        X, y = X[keep], y[keep]
    assert len(X) == len(y)
    return make().fit(X, y).predict_proba(Xs)[:, 1]


out_path = Path(args.out)
done = json.loads(out_path.read_text()) if out_path.exists() else {"rows": []}
have = {(r["variant"], r["fold"]) for r in done["rows"]}
outer = FoldProcessor(RECIPE, prepare=with_ghosts).fit(dated, dated[TARGET], folds)
t0 = time.time()
for i in FOLDS:
    todo = [v for v in VARIANTS if (v, i) not in have]
    if not todo:
        continue
    train_at, _ = folds[i]
    part = dated.iloc[train_at]
    inner = FoldProcessor(RECIPE, prepare=with_ghosts).fit(part, part[TARGET], inner_time_folds(part["purchase_date"]))
    for v in todo:
        t1 = time.time()
        inner_p = [predict(f, v) for f in inner]
        inner_t = [f["y_score"] for f in inner]
        cut = best_cut(inner_p, inner_t)
        p = predict(outer[i], v)
        row = {"variant": v, "fold": i, **scores(outer[i]["y_score"], p, cut), "cut": cut,
               "inner AUC": float(np.mean([roc_auc_score(t, q) for q, t in zip(inner_p, inner_t)])),
               "seconds": round(time.time() - t1, 1), "probability": p.tolist()}
        done["rows"].append(row)
        out_path.write_text(json.dumps(done, default=float))
        print(f"fold {i} {v:16s} AUC {row['AUC']:.4f} F1 {row['F1']:.4f} cut {cut} ({row['seconds']}s)", flush=True)

# -- comparison with the saved nested results of the reference arms (same outer folds) --
REF = {"soft voting": ("trees_nested.json", "soft voting, all features · grid"),
       "CatBoost": ("boosting_nested.json", "CatBoost, all features · random60"),
       "LR 5 cols": ("linear_nested.json", "logistic regression · default · 5 columns")}
ref = {}
for name, (f, arm) in REF.items():
    arms = json.loads((LOGS / f).read_text())["arms"]
    if arm in arms:
        ref[name] = {"AUC": np.array(arms[arm]["AUC"]), "F1": np.array(arms[arm]["F1"])}
res = pd.DataFrame(done["rows"])
lines = []
for v in VARIANTS:
    r = res[res.variant == v].sort_values("fold")
    if len(r) < 10:
        continue
    lines.append(f"{v}: AUC {r.AUC.mean():.4f}  F1 {r.F1.mean():.4f}  last 4 F1 {r.F1.tail(4).mean():.4f}")
    for name, s in ref.items():
        for m in ("AUC", "F1"):
            d = r[m].to_numpy() - s[m]
            lines.append(f"   vs {name:11s} {m}: {d.mean():+.4f}  wins {int((d > 0).sum())}/10  "
                         f"t-test p {ttest_rel(r[m], s[m]).pvalue:.3f}  Wilcoxon p {wilcoxon(d).pvalue:.3f}")
for name, s in ref.items():
    lines.append(f"{name}: AUC {s['AUC'].mean():.4f}  F1 {s['F1'].mean():.4f}  last 4 F1 {s['F1'][-4:].mean():.4f}")
summary = "\n".join(lines)
print(summary)
out_path.with_name("tabpfn_summary.txt").write_text(summary + f"\n\nrun {round(time.time() - t0)} s\n")
