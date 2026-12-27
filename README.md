# Credit Card Default Prediction on Imbalanced Data

> A leak-free scikit-learn pipeline that predicts whether a credit card client will default on the next payment, optimised for **Macro F1** on a 22% / 78% imbalanced dataset.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

**Authors:** Maura Gallinari, [Luana Tamborrino](https://github.com/lulune24)
**Report:** [`report/credit_card_default_report.pdf`](report/credit_card_default_report.pdf)

## Overview

The task is a binary classification problem on 30,000 credit card clients, described by demographic attributes, credit limit, six months of repayment status, bill statements and previous payments. The target is `default.payment.next.month` (0 = no default, 1 = default).

The data is split into:

- a **development set** of 24,000 labelled clients;
- an **evaluation set** of 6,000 clients without labels, scored on a public leaderboard.

Because only 22.12% of clients default, accuracy would be misleading. The goal is therefore to maximise the **Macro F1 score**, which weights both classes equally.

**Result:** a Random Forest with a tuned decision threshold reaches a **5-fold cross-validation Macro F1 of 0.709** and a **public leaderboard Macro F1 of 0.713**.

## Approach

### Data exploration

![Class distribution](docs/images/fig_class_balance.png)

- Severe imbalance: 18,691 non-default (77.88%) vs 5,309 default (22.12%), about 3.5 : 1.
- No missing values and no duplicated records.
- A few undocumented category codes: `EDUCATION` ∈ {0, 5, 6} (289 clients) and `MARRIAGE` = 0 (47 clients). They are kept as they are and handled by the encoders.
- The repayment-status columns (`PAY_0`, `PAY_2`–`PAY_6`) are ordinal (−1 = paid on time, 1–9 = months of delay), so they are treated as ordinal-numeric.
- Strong multicollinearity among the six `BILL_AMT` columns and among the `PAY_*` columns, which motivates tree ensembles and L2 regularisation.

<details>
<summary>Correlation matrix of the features</summary>

![Correlation matrix](docs/images/fig_correlation.png)

</details>

### Preprocessing (inside the pipeline, no leakage)

A `ColumnTransformer` is part of every `Pipeline`, so scaling and encoding are fitted only on the training portion of each cross-validation fold:

| Block | Columns | Transformation |
|-------|---------|----------------|
| Continuous and ordinal | `LIMIT_BAL`, `AGE`, `BILL_AMT1–6`, `PAY_AMT1–6`, `EDUCATION`, `PAY_0`, `PAY_2–6` | `StandardScaler` |
| Nominal | `SEX`, `MARRIAGE` | `OneHotEncoder(drop='first', handle_unknown='ignore')` |

The `ID` column is dropped.

### Models and tuning

Four classifiers are compared with `GridSearchCV` (5-fold `StratifiedKFold`, `shuffle=True`, `random_state=42`, scoring `f1_macro`). `class_weight='balanced'` is used wherever the model supports it.

| Model | Script | Searched hyperparameters |
|-------|--------|--------------------------|
| Logistic Regression | [`grid-search/gs_LogisticRegression.py`](grid-search/gs_LogisticRegression.py) | `C` ∈ {0.01, 0.1, 1, 10}, L2 penalty |
| K-Nearest Neighbors | [`grid-search/gs_KNN.py`](grid-search/gs_KNN.py) | `n_neighbors` ∈ {5, 11, 21}, `weights` ∈ {uniform, distance}, `metric` ∈ {euclidean, manhattan} |
| Histogram Gradient Boosting | [`grid-search/gs_HistGradientBoost.py`](grid-search/gs_HistGradientBoost.py) | `learning_rate` ∈ {0.01, 0.05, 0.1}, `max_iter` ∈ {100, 200}, `max_leaf_nodes` ∈ {15, 31} |
| Random Forest | [`grid-search/gs_RandomForest.py`](grid-search/gs_RandomForest.py) | `n_estimators` ∈ {250, 300}, `max_depth` ∈ {20, 25}, `min_samples_leaf` ∈ {10, 20, 40}, `criterion` ∈ {gini, entropy, log_loss} |

### Threshold optimisation

The Random Forest outputs probabilities. Instead of the default 0.5 cut-off, [`threshold_optimization.py`](threshold_optimization.py) computes **out-of-fold probabilities** with 5-fold cross-validation and scans thresholds from 0.20 to 0.80 to maximise Macro F1. The report selects a threshold of **0.56**, which is used in `main.py`.

## Results

![Cross-validation results](docs/images/table_cv_results.png)

| Rank | Model | CV Macro F1 |
|-----:|-------|------------:|
| 1 | **Random Forest** (`criterion=entropy`, `max_depth=20`, `min_samples_leaf=10`, `n_estimators=300`) | **0.709** |
| 2 | Histogram Gradient Boosting | 0.692 |
| 3 | K-Nearest Neighbors | 0.668 |
| 4 | Logistic Regression | 0.633 |

Tree ensembles clearly beat the linear baseline (0.709 vs 0.633): default risk comes from *combinations* of conditions (for example a high outstanding bill together with a recent delay and little remaining credit), not from a single linear boundary. With the 0.56 threshold the final model scores **0.713 Macro F1 on the public leaderboard**, close to its cross-validation score.

### Error analysis

![Confusion matrix](docs/images/fig_confusion_matrix.png)

The Random Forest identifies non-defaulting clients well (16,669 of 18,691, about 89%) but finds only about half of the defaulters (2,726 of 5,309, about 51%). The 2,583 false negatives are the costly errors, since they are clients who default but are predicted as safe.

**Ideas for future work** (see the report): domain features such as credit utilisation (`BILL_AMT / LIMIT_BAL`), payment-to-bill ratio, number of delinquent months and delay trends; SMOTE applied inside the cross-validation folds; cost-sensitive thresholds; stacking of the different models.

## Repository structure

```
.
├── main.py                       # final pipeline: train on dev set, predict eval set
├── threshold_optimization.py     # out-of-fold search of the decision threshold
├── grid-search/                  # grid searches, one script per model
│   ├── gs_LogisticRegression.py
│   ├── gs_KNN.py
│   ├── gs_HistGradientBoost.py
│   └── gs_RandomForest.py
├── submission.csv                # predictions submitted for the evaluation set
├── requirements.txt
├── report/                       # project report (PDF)
└── docs/images/                  # figures used in this README
```

## Getting started

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the data

The data files are not included in this repository. Put `dev.csv` (24,000 labelled clients) and `eval.csv` (6,000 unlabelled clients) in the repository root. They come from the *Default of Credit Card Clients* dataset (Yeh & Lien, UCI Machine Learning Repository).

### 3. Train and predict

```bash
python main.py \
    --dev_path dev.csv \
    --eval_path eval.csv \
    --submission_path submission.csv
```

This trains the Random Forest on the full development set and writes a CSV with columns `Id` and `Predicted`, using the 0.56 threshold. It takes well under a minute on a laptop.

### 4. Reproduce the experiments (optional)

Run these from the repository root, where `dev.csv` is located:

```bash
python threshold_optimization.py              # out-of-fold threshold search
python grid-search/gs_RandomForest.py         # grid search (one script per model in grid-search/)
```

The grid-search scripts read `./dev.csv`, so always launch them from the repository root. They take longer than `main.py`, especially the Random Forest one.

### Reproducibility notes

All random seeds are fixed to 42. Exact numbers can still change slightly between scikit-learn versions and platforms. In particular, many hyperparameter settings score almost identically (for example, the four `C` values of Logistic Regression differ by less than 0.001 Macro F1), so the "best" one can change between runs, and the best decision threshold may move by a few hundredths (for example 0.56 vs 0.59) without a meaningful change in score. The figures in this README are taken from the report.

## Reference

I.-C. Yeh and C.-H. Lien, *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, Expert Systems with Applications, 2009.
