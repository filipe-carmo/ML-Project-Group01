# ML Project · 90-day repeat purchase (Group 1)

One notebook per phase, run in order from inside `notebooks/`; the shared modules are in `src/`:

| Notebook | What it does |
|---|---|
| `00_Overview.ipynb` | Group member contribution, abstract, business needs and assessment approach, and where each section of the required outline is |
| `01_EDA.ipynb` | Looks at `train.csv` and `clientes.csv`, changes nothing, writes the open questions to `logs/eda_log.json` |
| `02_Preprocessing.ipynb` | Answers each open question by scoring the alternatives on time-based folds, including the later candidates from the group's exploration (D12); writes `logs/transformation_log.json` (about 35 minutes) |
| `03_Feature_Selection.ipynb` | Compares selection methods (filters, RFE, L1, tree importance, forward selection) with nested time validation; writes `logs/feature_selection_log.json` |
| `04_Model.ipynb` | Logistic regression and Gaussian naive Bayes, each with default settings and a grid search over the settings that matter, plus the logistic regression after PCA on all columns, assessed by nested time-based cross-validation; writes `logs/model_log.json` |
| `05_Boosting.ipynb` | AdaBoost, LightGBM and CatBoost (random search, 60 draws), on the five columns and on all features; `logs/boosting_nested.json` also holds the other boosting models shown in `10_Annex` (about two hours on four cores with `RUN_NESTED = True`) |
| `06_kNN_SVM.ipynb` | Kernel SVM (random search), also with its own preprocessing (read from `logs/knn_svm_own_pipeline.json`); `logs/knn_svm_nested.json` also holds kNN and the linear SVM shown in `10_Annex` |
| `07_Trees_Ensembles.ipynb` | Random forest and extra trees (random search), soft voting and stacking (grid), with validation curves and drop-one checks of the vote; `logs/trees_nested.json` also holds the decision tree shown in `10_Annex` |
| `08_Neural_Networks.ipynb` | MLP (random search over architectures and training settings), also with its own preprocessing (read from `logs/neural_own_pipeline.json`); `logs/neural_nested.json` also holds the bagged MLP shown in `10_Annex` |
| `09_Comparison_OpenEnded_Deployment.ipynb` | Sections III to V in one run. **Part III:** Stage 1 (same five columns for all models) and stage 2 (each family's own pipeline, chosen per fold on the inner folds), Friedman and Holm as a description of the families (the family is chosen inside each fold, one paired test decides) and the final model and cut-off; writes `logs/comparison_log.json`. **Part IV (open-ended):** ablation of column groups and two rejected feature sets (geography, tax rate) added back, `random_noise` given back, why the vote beats its members, calibration and cut-off (F1, F0.5, expected cost, average precision), error analysis by customer history and block. **Part V (deployment):** the deployed pipeline reads the logged decisions, fits the final model on all of train and writes `ML_Group_01_Version10.csv`, the one submission selected on Kaggle |
| `10_Annex.ipynb` | Extra experiments that did not change the final model: the Explainable Boosting Machine read, the nine other algorithms run on the same folds (LDA, kNN, linear SVM, decision tree, gradient boosting, histogram gradient boosting, XGBoost, EBM, bagged MLP) with the selection of `09` rerun with them, the network's `lbfgs` solver and linearity, TabPFN (read from `logs/tabpfn_nested.json`, written by `src/run_tabpfn.py`, run from `notebooks/`, about 6 hours on CPU), and the later preprocessing candidates of `02` (nested calendar check, past repeat rate, unsupervised features, PCA, autoencoder). It reruns `02` inside it (about 35 minutes) |

Notebooks 05 to 08 read their saved logs by default (`RUN_NESTED = False`).

The shared code is in `src/`, one module per job:

| Module | What it holds |
|---|---|
| `folds.py` | column names, the expanding time folds and the inner folds used by nested cross-validation |
| `preprocessing.py` | the per-fold recipe (`fold_matrices`, optional PCA) and `FoldProcessor`, which prepares each fold once so every candidate reuses it |
| `features.py` | the row-level steps (recoveries, engineered ratios, calendar, ghost rows) and the candidates measured in 02 |
| `evaluation.py` | the instrument, the scorer, the paired board and the decision rule |
| `selection.py` | the selectors (correlation filter, vote, forest importance, forward selection) and their stability (mean Jaccard) |
| `modelling.py` | the models, their grids (and random-search spaces, used by the larger model families) and `nested_time_cv` |
| `boosting.py`, `gbm_libraries.py`, `neighbours_svm.py`, `trees.py`, `neural.py` | each model family's models and search spaces, registered into `modelling.MODELS` |
| `course_helpers.py` | plot palette and cleaning log, copied from the course material and credited there |


Validation: ten expanding half-year folds (2020 H1 to 2024 H2) with a 90-day purge decide every
choice, on every row of `train.csv`. The model is assessed by nested cross-validation (the
selection, search and cut-off are redone inside each outer training side); the test set is
only scored by the Kaggle submissions.

## Results and their limits

* Final recipe (02): AUC 0.7833 on the instrument, cut-off 0.35.
* Adopted model (04): logistic regression, five columns, nested AUC 0.780, F1 0.742.
* Logistic-regression candidate for the comparison across model families: all features with a
  searched penalty (L1, `C` 0.1), nested AUC 0.787, F1 0.751 (`stage2_candidate` in `logs/model_log.json`).
* Multiple comparisons: every board tests several arms with no correction. The calendar
  features pass the rule on their board (p 0.027) but not after a Holm correction for its five
  arms (0.137), and give p 0.053 when the inner folds decide. Verdicts near p 0.05 are weak
  evidence and are reported as such.

* Final model (09): the family is chosen inside each fold (best inner AUC among every arm on every
  column): nested AUC 0.794 vs 0.780 for the adopted LR (p 0.005), F1 0.755 vs 0.742 (p 0.06). On all
  folds CatBoost, soft voting, stacking and extra trees are level (within one standard error), so the
  level option with the best nested F1 is kept: soft voting of logistic regression, random forest,
  extra trees and AdaBoost (cut-off 0.40), submission Version10.
* XGBoost, LightGBM, CatBoost and interpret (Explainable Boosting Machine) are used with the
  instructors' explicit permission.

## Data

Download `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` from Moodle into
`data/` (see `data/README.md`). The data files are git-ignored and never go to GitHub.
`test.csv` is read only once, at the end, to write the submission.

`submissions/ML_Group_01_Version10.csv` is the submission selected on Kaggle, written by
`09_Comparison_OpenEnded_Deployment` (Part V).

## Setup

`environment.yml` is the course environment (conda, Python 3.13) plus the four boosting libraries:

    conda env create -f environment.yml
    conda activate machine_learning

Without conda: `pip install -r requirements.txt`.

In the course environment as it is, without XGBoost, LightGBM, CatBoost and interpret, every notebook
still runs from start to end and writes the same submission: `09` reads the CatBoost and LightGBM
results of Steps 8 and 10 from `logs/library_options.json`, and `10` does not refit the Explainable
Boosting Machine (Step 2). Both say so when it happens.

## Use of AI

This project was prepared with the assistance of Claude (Anthropic), used for writing and reviewing
code, running experiments and drafting text. The objectives, the methodological decisions and the
final choices are the group's, who reviewed the content and take responsibility for it.
