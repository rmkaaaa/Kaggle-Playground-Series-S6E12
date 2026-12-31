from prepare import *
from scipy.stats import rankdata


def run():
    y = (
        pd.read_csv(ROOT / "data/train.csv", usecols=["attrition"])
        .attrition.eq("Yes")
        .to_numpy()
    )
    a = np.load(CACHE / "oof_income.npy")
    b = np.load(CACHE / "oof_combined.npy")

    def placement(p):
        def f(q, r):
            t = np.sort(r)
            return (t.searchsorted(q, "left") + t.searchsorted(q, "right")) / (
                2 * len(t)
            )

        return f(p[y], p[~y]), 1 - f(p[~y], p[y])

    se = np.sqrt(
        sum(np.var(t - u, ddof=1) / len(t) for t, u in zip(placement(a), placement(b)))
    )
    print("paired_se", se)
    rng = np.random.default_rng(31)
    delta = []
    for _ in range(200):
        ix = rng.choice(len(y), 59973, replace=False)
        yt = y[ix]
        delta.append(
            (rankdata(b[ix])[yt].sum() - rankdata(a[ix])[yt].sum())
            / (yt.sum() * (~yt).sum())
        )
    print(np.quantile(delta, [0.05, 0.5, 0.95]), np.sum(np.array(delta) > 0))
    pd.DataFrame({"delta": delta}).to_csv(ROOT / "subsets.csv", index=False)


if __name__ == "__main__":
    run()
