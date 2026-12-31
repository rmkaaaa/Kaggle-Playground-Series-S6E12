from pool import *
from scipy.special import expit


def build():
    y, d, o = inputs()
    x = design(d, o, "aligned", 7, "full")
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.05, solver="newton-cholesky", tol=1e-8).fit(
        scaler.transform(x), y
    )
    labels = (
        [
            "yasuda_glmboost",
            "yasuda_realmlp",
            "yasuda_gpt2",
            "yasuda_random",
            "yasuda_fixed",
            "yasuda_llr",
            "yekenot",
        ]
        + base
        + allcases["combined"]
    )
    pd.DataFrame(dict(feature=labels, standardized_coefficient=model.coef_[0])).to_csv(
        "coefficients.csv", index=False
    )
    dtest = dict(np.load(CACHE / "bank_test.npz"))
    pred = []
    for i in range(5):
        t = design(dtest, np.load(CACHE / f"ours_test{i}.npy"), "aligned", 7, "full")
        pred.append(model.predict_proba(scaler.transform(t))[:, 1])
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    sample["attrition"] = np.mean(pred, axis=0)
    path = ROOT / "submission_fusion.csv"
    sample.to_csv(path, index=False)
    reread = pd.read_csv(path)
    assert reread.columns.tolist() == ["id", "attrition"] and reread.id.is_unique
    assert reread.id.equals(pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id)
    assert len(reread) == 299867 and reread.attrition.between(0, 1).all()
    print(reread.attrition.describe())
    if (ROOT / "control.csv").exists():
        print(
            "change",
            abs(reread.attrition - pd.read_csv(ROOT / "control.csv").attrition).mean(),
        )


if __name__ == "__main__":
    build()
