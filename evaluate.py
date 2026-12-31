from prepare import *
from scipy.special import ndtri
from scipy.stats import rankdata
import sys

base = [
    "X",
    "C",
    "L",
    "refined0.2_",
    "MLP",
    "TabM",
    "RealMLP",
    "encoded",
    "contrast",
    "soft",
    "strong",
    "engineered",
    "pairs0_",
    "pairs1_",
]
exact = ["exact0_", "exact1_", "exact2_"]
sat = ["sat0", "sat1", "sat2", "surprise", "quad"]
shift = ["income_risk", "skew", "income_band", "count"]
vals = ["value_sum", "value_abs", "value_max", "value_min"]
cases = {
    "income": [],
    "exact": exact,
    "saturation": sat,
    "income_context": shift,
    "values": vals,
    "joint": exact + sat + shift + vals + ["density"],
}


def getraw(keys, idxs):
    x = np.zeros((sum(map(len, idxs)), len(keys)))
    for i, b in enumerate(idxs):
        for j, key in enumerate(keys):
            with np.load(CACHE / f"{key}{i}.npz") as src:
                assert np.array_equal(b, src["idx"])
                x[b, j] = logit(src["valid"].astype(float).clip(1.0e-6, 1 - 1.0e-6))
    assert np.isfinite(x).all()
    return x


def gettest(keys, i):
    return logit(
        np.column_stack([np.load(CACHE / f"{k}{i}.npz")["test"] for k in keys]).clip(
            1e-6, 1 - 1e-6
        )
    )


def meta(x, y, idxs, c=0.5):
    pred = np.zeros(len(y))
    for b in idxs:
        a = np.ones(len(y), bool)
        a[b] = False
        sc = StandardScaler().fit(x[a])
        m = LogisticRegression(C=c, solver="newton-cholesky", tol=1e-8).fit(
            sc.transform(x[a]), y[a]
        )
        pred[b] = m.predict_proba(sc.transform(x[b]))[:, 1]
    return pred


def metrics(y, p, idxs):
    return np.array([roc_auc_score(y, p)] + [roc_auc_score(y[b], p[b]) for b in idxs])


def run(candidates=cases, file="evaluation.csv", c=0.5):
    y = (
        pd.read_csv(ROOT / "data/train.csv", usecols=["attrition"])
        .attrition.eq("Yes")
        .astype(int)
        .to_numpy()
    )
    idxs = [
        b for _, b in StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ]
    keys = base + sorted(set(sum(candidates.values(), [])))
    raw = getraw(keys, idxs)
    results = []
    for name, extra in candidates.items():
        ix = [keys.index(k) for k in base + extra]
        p = meta(raw[:, ix], y, idxs, c)
        scores = metrics(y, p, idxs)
        if name == "income":
            original = scores
            if c == 0.5:
                assert abs(scores[0] - 0.8369990828450411) < 1.0e-7, scores
        np.save(CACHE / f"oof_{name}.npy", p)
        print(name, scores[0], np.round(scores - original, 7), flush=True)
        results.append([name, scores[0], *(scores - original)])
        pd.DataFrame(
            results, columns="model auc delta fold1 fold2 fold3 fold4 fold5".split()
        ).to_csv(ROOT / file, index=False)


def export(keys, path):
    _, y, _, s = load(ROOT / "data")
    idxs = [
        b for _, b in StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ]
    raw = getraw(keys, idxs)
    sc = StandardScaler().fit(raw)
    m = LogisticRegression(C=0.5, solver="newton-cholesky", tol=1e-8).fit(
        sc.transform(raw), y
    )
    s["attrition"] = np.mean(
        [m.predict_proba(sc.transform(gettest(keys, i)))[:, 1] for i in range(5)],
        axis=0,
    )
    s.to_csv(ROOT / path)
    z = pd.read_csv(ROOT / path)
    assert z.id.is_unique and pd.Index(z.id).equals(s.index) and len(z) == 299867
    assert z.columns.tolist() == ["id", "attrition"] and z.attrition.between(0, 1).all()


if __name__ == "__main__":
    run()
