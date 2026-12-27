# Predicting employee attrition

Unpack the [competition CSV files](https://www.kaggle.com/competitions/playground-series-s6e12/data) into `data/`. Use Python 3.12.

```sh
python -m pip install -r requirements.txt
python data_io.py
```

## First run

Run `python baseline.py` to fit a logistic regression on age, monthly income, tenure and overtime. Median imputation and scaling are fitted on training rows only. A stratified 80/20 split with seed 42 gives ROC AUC 0.667126 and log loss 0.441025 on 139,938 validation rows.

The full refit writes 299,867 probabilities to a local `submission.csv`. These are local metrics. Keep this split fixed when testing additional features.
