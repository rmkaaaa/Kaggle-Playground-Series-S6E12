import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_io import load

FEATURES = ["age", "monthly_income", "years_at_company", "overtime_hours_per_week"]


def main():
    x, y, test, sample = load()
    x = x[FEATURES]
    train, valid, target, truth = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=200),
    )
    model.fit(train, target)
    p = model.predict_proba(valid)[:, 1]
    scores = dict(
        n=len(valid), auc=roc_auc_score(truth, p), log_loss=log_loss(truth, p)
    )
    print(scores)
    pd.DataFrame([scores]).to_csv("scores.csv", index=False)
    model.fit(x, y)
    sample["attrition"] = model.predict_proba(test[FEATURES])[:, 1]
    assert sample.attrition.between(0, 1).all()
    sample.to_csv("submission.csv")


if __name__ == "__main__":
    main()
