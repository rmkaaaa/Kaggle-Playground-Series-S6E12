from prepare import *


def groups(f):
    inc = f.monthly_income
    yield inc // 500, 25
    for c in f.select_dtypes("float"):
        yield np.floor(f[c]), 30
    for c in f:
        if c != "monthly_income":
            yield f[c], 180 if f[c].dtype.kind == "f" else 35
    for c in f.select_dtypes("float"):
        yield np.rint(f[c] * 10) % 10, 350
    for divisor in [10, 100]:
        yield inc // divisor % 10, 300
    yield inc % 1000, 450
    yield inc, 70


def fit():
    f, y = load_all()
    groups_all = [(pd.factorize(col)[0].astype("int32"), reg) for col, reg in groups(f)]
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        train = y[a]
        cols = [(v[a], np.zeros(v.max() + 1), r) for v, r in groups_all]
        offset = logit(train.mean())
        score = np.full(len(a), offset)
        for epoch in range(12):
            p = expit(score)
            step = (train - p).sum() / (p * (1 - p)).sum()
            offset += step
            score += step
            for j, (v, coef, r) in enumerate(cols):
                if j == len(cols) - 1 and epoch < 4:
                    continue
                p = expit(score)
                g = np.bincount(v, train - p, minlength=len(coef))
                h = np.bincount(v, p * (1 - p), minlength=len(coef))
                update = np.clip((g - r * coef) / (h + r), -1, 1)
                score += update[v]
                coef += update
        full = np.full(len(f), offset)
        for j, ((v, _), (_, coef, _)) in enumerate(zip(groups_all, cols)):
            full += coef[v]
            if j == len(cols) - 2:
                without = full.copy()
        assert np.allclose(full[a], score)
        print(i, roc_auc_score(y[b], full[b]), flush=True)
        np.savez(
            CACHE / f"add{i}.npz",
            idx=a,
            fitted=expit(score),
            full=full,
            delta=full - without,
        )


if __name__ == "__main__":
    fit()
