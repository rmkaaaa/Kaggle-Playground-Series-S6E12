# Predicting employee attrition

The latest XGBoost submission scored **0.83746 ROC AUC** on the public [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard). It improved the previous public best of 0.83692 by 0.00054. The next target is 0.83966.

## Training

Use Python 3.12 and put the three [competition files](https://www.kaggle.com/competitions/playground-series-s6e12/data) in `data/`. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python main.py --compare
python verify.py
```

The default run reads [the selected parameters](reference/winner.json), trains on all 699,689 rows and writes 299,867 predictions to `submission.csv`. The optional `--compare` flag also evaluates the original stratified 80/20 split with seed 42. The verification script checks input hashes, column names, ID order and probability bounds.

## Experiments

| Method | Holdout ROC AUC | Holdout log loss | Public ROC AUC |
| --- | ---: | ---: | ---: |
| Four-feature logistic regression | 0.667126 | 0.441025 | 0.66893 |
| Four histogram boosting classifiers, equal weights | 0.835601 | 0.351278 | 0.83684 |
| XGBoost, depth 3, 1,202 trees | 0.836425 | 0.350507 | 0.83746 |

The logistic baseline uses age, monthly income, tenure and overtime. The histogram models use the full feature set. Run `python baseline.py` or `python histogram_boosting.py` to reproduce those experiments. Each run replaces the local submission.

## Feature selection and early stopping

Run `python main.py --full` to repeat the feature search and validation from [the tuned configurations](tuned_models.csv). Intermediate results are cached in `results/`. Move that directory aside before changing the data or parameters.

The search screened fractional digits, removal of low-importance features and native CatBoost categories on 60,000 rows. Shortlisted feature sets were compared on 150,000 rows. Five outer folds then used a separate internal split for early stopping with log loss and 150 rounds of patience. Each model was refitted on all training rows in its fold at the selected iteration count.

[The five-fold results](reference/refit_scores.csv) compare each feature set with the original 27 predictors at matching iteration counts. X, C and L denote XGBoost, CatBoost and LightGBM. The control uses the original predictors. XGBoost retained all 27 features. Its pooled out-of-fold AUC was 0.836124, close to the earlier 0.836139. The same folds informed model selection, so small differences should be interpreted cautiously.
