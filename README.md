# Predicting employee attrition

The best confirmed [public ROC AUC](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) is **0.83886** for both Fusion (submission 9) and Consensus (submission 10). The public leaderboard showed **892nd** after the last submission. This is a snapshot taken before private scoring.

## Final submission · Consensus

Consensus uses six local models, salary and pairwise features, and seven public out-of-fold predictions. It adjusts the mean public logit with one regularized Newton step. The adjustment accounts for disagreement between models and how it varies with salary.

| Submission | Mean second-level CV ROC AUC | Public ROC AUC |
| --- | ---: | ---: |
| 9 · Fusion | 0.837688 | 0.83886 |
| 10 · Consensus | 0.837703 | 0.83886 |

The small [validation gain](reference/consensus.csv) did not change the displayed public score. Both evaluations reuse the same training rows across three five-fold splits.

Follow the Fusion setup below. Once the cache is ready, run `python consensus_income.py` from the repository root. It writes `submission_consensus.csv` and checks the 299,867 IDs, column names and probability range.

## Fusion · combining out-of-fold predictions

The stack combines seven public predictions with 29 local signals. It aligns the public scores by rank, then fits a regularized logistic regression on standardized features. The test prediction averages five sets of local fold predictions after applying the stack.

Download [S6E12 OOF Judge by Takehiro Yasuda](https://www.kaggle.com/datasets/next2060/s6e12-oof-judge), including [yekenot’s RealMLP](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit). Keep the archive intact as `data/archive-8.zip`. See the archive for credits and Apache 2.0 terms. Place the three competition CSVs in `data/` and run with Python 3.12.

```sh
python -m pip install -r neural_requirements.txt
bash income.sh
bash fusion.sh
```

The output is `submission_fusion.csv`. Run `bash compare_fusion.sh` to repeat the comparisons. Across three five-fold splits the stack averaged 0.837688 ROC AUC. It beat the local baseline on 15 of 15 folds and the seven public signals alone on 14 of 15 [paired comparisons](reference/fusion/paired.csv). These splits reuse first-level predictions and training rows. They assess the second level only and are not independent trials.

## Earlier results

Separate models for repeated salaries and two-way interactions improved the previous score of 0.83782 by 0.00049. The earlier three-tree ensemble scored 0.83760.

## Training

Use Python 3.12 and put the three [competition files](https://www.kaggle.com/competitions/playground-series-s6e12/data) in `data/`. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python ensemble.py
python verify.py
```

The ensemble writes 299,867 predictions to `submission.csv`. Predictions for each fold are cached in `cache/`. Move this directory aside before changing inputs or model settings.

## Weighted ensemble

The final blend uses **40% XGBoost, 40% CatBoost and 20% LightGBM**. XGBoost and CatBoost use the original 27 features. LightGBM also uses the tenths digits of work-life balance, burnout and total working years. Each model trains on five stratified folds with seed 1986.

For both probabilities and percentile ranks, the search compared 231 weight combinations in increments of 0.05. For each validation fold, weights were selected using scores from the other four folds. The final weights maximize mean ROC AUC across all five folds. Test predictions are averaged across folds.

The weighted probabilities achieved **0.836332 pooled out-of-fold ROC AUC**, compared with 0.836326 for equal weights and 0.836157 for XGBoost alone on the same splits. These estimates share training data and informed model selection. See the [comparison](reference/ensemble/comparison.csv) and [fold-specific weights](reference/ensemble/probability_weighted_weights.csv).

## Single-model experiments

Run `python main.py --compare` to reproduce the previous XGBoost submission. The script reads [the selected parameters](reference/winner.json), trains on all 699,689 rows and writes 299,867 predictions to `submission.csv`. The optional `--compare` flag also evaluates the original stratified 80/20 split with seed 42. The verification script checks input hashes, column names, ID order and probability bounds.

### Holdout results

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

## Neural blends

The public score for 97% of the tree ensemble plus 3% MLP was **0.83759**, down 0.00001. Keep the original 0.83760 ensemble. [Five-fold comparisons](reference/neural/comparison.csv) cover MLP, TabM and RealMLP. The small improvement from choosing weights on all folds disappeared when weights were selected on the other four folds.

Install with `python -m pip install -r neural_requirements.txt`, run `python neural_blend.py` and then `python candidate.py`. The latter exports the best nonzero neural candidate from the probability grid. The original run selected 38.8% XGBoost, 38.8% CatBoost, 19.4% LightGBM and 3% MLP.

### MLP tuning

Run `python tune_mlp.py` after training the neural models. [Six configurations](reference/neural/tuning.csv) were compared on fold 0 by the change in AUC at 3% MLP weight. The best alternative used 64 and 32 hidden units, 10% first-layer dropout, a 0.003 learning rate, 0.01 weight decay and 16 epochs. On folds 1–4 it added only about 0.000002 mean AUC over the trees. At 10% weight it hurt performance. No new submission.

## Staircase logistic regression

The [integer-bin discussion](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/772961) and [five-fold experiments](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/773780) motivated a separate linear model. In the training data, the attrition rate rose from 23.7% at burnout 4.9 to 33.3% at 5.0. The model combines standardized numbers with one-hot categories, integer bins, tenths digits and salary buckets. Each encoder is fitted on its training fold. No external records or public predictions were used.

Run `python models.py`, `python staircase.py` and `python export_steps.py` in order. The last command writes `submission_staircase.csv`. The [fold results](reference/steps.csv) compare C values of 0.02 and 0.2 and logistic weights of 10%, 25% and 50%. All initial fits reached the 160-iteration limit before convergence. These scores describe the capped models.

With C = 0.2, the blend of 30% XGBoost, 30% CatBoost, 15% LightGBM and 25% logistic regression improved ROC AUC on all five folds. Pooled out-of-fold AUC increased from 0.836338 to 0.836471. Selection and evaluation used the same folds. This is a local estimate.

A [second pass](reference/refined.csv) uses diagonally scaled L-BFGS with the same L2 penalty and C = 0.2. All five fits reached the increased limit of 360 iterations. The export uses this version at 25% weight. Its pooled AUC was 0.836474, only 0.000004 above the first pass. Treat the two versions as one candidate for submission.

## Logistic stacking

Inspired by the [five-fold stack](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/773780) and [OOF comparison](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/774749), run `python stack.py` after `neural_blend.py` and `staircase.py`. This uses only locally trained models. For each fold, fit a scaler and logistic regression on the log odds of predictions from the other four folds. This cross-fits the second level only. Base training sets overlap, and the six candidates use the same folds for selection and evaluation.

[Seven models](reference/stack_scores.csv) with C = 0.5 reached 0.836577 pooled OOF ROC AUC, improving over the staircase blend on all five folds. The four-model stack peaked at 0.836477. The selected stack is refitted on all OOF rows and its test probabilities are averaged over the five sets of base models in `submission_stack.csv`. No leaderboard score is inferred from these estimates.

## Income and interaction experiments

The stack with cross-fitted value encodings reached 0.836629 pooled OOF ROC AUC and 0.83782 public. The next stack added an engineered RealMLP, three versions of the exact-income correction and two pairwise residual features. It reached 0.836999 OOF and **0.83831 public**. The subsequent bounded adjustment limits the effect of extreme group residuals and scales them by the amount of evidence for each salary. It reached 0.837060 OOF, with gains on all five folds. There is no public score for this adjustment alone.

After installing `neural_requirements.txt`, place the competition CSVs in `data/` and run `bash income.sh`. The script rebuilds the local models and writes `control.csv` and `submission_adjusted.csv`. Start with a clean cache if data or settings change. The reference tables include [ablation results](reference/income/choices.csv) and [regularization checks](reference/income/regularization.csv). Fold columns report improvements over the income stack. Model selection used the same folds. These estimates are not a fully nested evaluation.
