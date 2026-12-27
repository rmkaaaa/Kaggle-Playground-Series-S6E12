import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from data_io import load


def prepare(x, z):
    x, z = x.copy(), z.copy()
    for name in x.select_dtypes(include="object"):
        levels = sorted(x[name].dropna().unique())
        for frame in [x, z]:
            frame[name] = pd.Categorical(frame[name], categories=levels)
    return x, z


def predict(x, y, z):
    x, z = prepare(x, z)
    output = {}
    for leaves, steps, rate, reg in [
        (15, 220, 0.095, 5),
        (31, 310, 0.06, 12),
        (63, 230, 0.07, 18),
        (9, 400, 0.065, 3),
    ]:
        model = HistGradientBoostingClassifier(
            categorical_features="from_dtype",
            random_state=42,
            max_leaf_nodes=leaves,
            max_iter=steps,
            learning_rate=rate,
            l2_regularization=reg,
            early_stopping=False,
        )
        model.fit(x, y)
        output[str(leaves)] = model.predict_proba(z)[:, 1]
        print(leaves, flush=True)
    result = pd.DataFrame(output, index=z.index)
    result["blend"] = result.mean(axis=1)
    return result


if __name__ == "__main__":
    x, y, test, sample = load()
    a, b, c, d = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    valid = predict(a, c, b)
    scores = pd.DataFrame(
        {k: [roc_auc_score(d, p), log_loss(d, p)] for k, p in valid.items()},
        index=["auc", "log_loss"],
    ).T
    scores.to_csv("histogram_scores.csv")
    print(scores, flush=True)
    sample["attrition"] = predict(x, y, test)[scores.auc.idxmax()]
    assert sample.attrition.between(0, 1).all()
    sample.to_csv("submission.csv")
