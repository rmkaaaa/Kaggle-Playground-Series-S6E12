# Predicting employee attrition

Unpack the [competition CSV files](https://www.kaggle.com/competitions/playground-series-s6e12/data) into `data/`. Use Python 3.12.

```sh
python -m pip install -r requirements.txt
python data_io.py
```

## First run

Run `python baseline.py` to fit a logistic regression on age, monthly income, tenure and overtime. Median imputation and scaling are fitted on training rows only. A stratified 80/20 split with seed 42 gives ROC AUC 0.667126 and log loss 0.441025 on 139,938 validation rows.

The full refit writes 299,867 probabilities to a local `submission.csv`.

## Second run

Run `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python round2.py` to compare four histogram gradient boosting classifiers on the same split. Each model uses all predictors, with categorical levels learned from the training partition. The validation scores in [round2.csv](round2.csv) identify individual models by their maximum number of leaves.

| Submission | Holdout ROC AUC | Holdout log loss | Kaggle public ROC AUC |
| --- | ---: | ---: | ---: |
| 1 · Logistic regression | 0.667126 | 0.441025 | 0.66893 |
| 2 · Equal-weight probability blend | 0.835601 | 0.351278 | **0.83684** |

The second submission improved public ROC AUC by **0.16791**. The strongest individual model (9 leaves) reached 0.835569 on the holdout, just 0.000032 below the blend. Both the feature set and model family changed between submissions, so this comparison cannot separate their effects.

The script refits on all training rows and writes `S6E12-v2.csv` locally. The next public target is **0.83966 or higher**, a gap of 0.00282.
