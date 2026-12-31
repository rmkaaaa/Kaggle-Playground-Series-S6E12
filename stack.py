"""Cross-fit logistic stacking on cached OOF predictions."""

from models import CACHE, ROOT, np, pd, load, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import logit

names = ["X", "C", "L", "refined0.2_", "MLP", "TabM", "RealMLP"]


def run():
    _, y, _, sample = load(ROOT / "data")
    y = y.to_numpy()
    pred = np.zeros((len(y), len(names)))
    fold = np.full(len(y), -1)
    tests = []
    for i in range(5):
        col = []
        for j, key in enumerate(names):
            with np.load(CACHE / f"{key}{i}.npz") as f:
                idx = f["idx"]
                if j == 0:
                    assert (fold[idx] == -1).all()
                    fold[idx] = i
                assert np.array_equal(np.where(fold == i)[0], idx)
                pred[idx, j] = f["valid"]
                col.append(f["test"])
        tests.append(np.column_stack(col))
    assert (fold >= 0).all()
    base = pred[:, :4] @ np.array([0.30, 0.30, 0.15, 0.25])
    report = []
    best = -np.inf
    for size in [4, 7]:
        x = logit(pred[:, :size].clip(1e-6, 1 - 1e-6))
        for c in [0.005, 0.05, 0.5]:
            p = np.zeros(len(y))
            gains = []
            for i in range(5):
                a, b = fold != i, fold == i
                sc = StandardScaler().fit(x[a])
                m = LogisticRegression(C=c, solver="newton-cholesky", tol=1e-8).fit(
                    sc.transform(x[a]), y[a]
                )
                p[b] = m.predict_proba(sc.transform(x[b]))[:, 1]
                gains.append(roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], base[b]))
            score = roc_auc_score(y, p)
            report.append([size, c, score, np.mean(gains), *gains])
            print(report[-1], flush=True)
            if np.mean(gains) > best:
                best = np.mean(gains)
                sc = StandardScaler().fit(x)
                m.fit(sc.transform(x), y)
                sample["attrition"] = np.mean(
                    [
                        m.predict_proba(
                            sc.transform(logit(t[:, :size].clip(1e-6, 1 - 1e-6)))
                        )[:, 1]
                        for t in tests
                    ],
                    axis=0,
                )
    pd.DataFrame(
        report,
        columns="models C pooled_auc mean_delta fold1 fold2 fold3 fold4 fold5".split(),
    ).to_csv(ROOT / "stack_scores.csv", index=False)
    if best > 0:
        assert sample.attrition.between(0, 1).all()
        sample.to_csv(ROOT / "submission_stack.csv")


if __name__ == "__main__":
    run()
