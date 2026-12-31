from prepare import *


def run():
    f, y = load_all()
    inc = pd.factorize(f.monthly_income)[0]
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        src = np.load(CACHE / f"add{i}.npz")
        q = np.r_[b, len(y) : len(f)]
        out = {}
        residual = y[a] - src["fitted"]
        k = inc[a]
        d = src["delta"][q]
        p = expit(src["full"][a] - src["delta"][a])

        def sums(w):
            return np.bincount(k, w, minlength=inc.max() + 1)[inc[q]]

        h = sums(p * (1 - p))
        n = sums(np.ones_like(p))
        score = sums(y[a] - p)
        for j, t in enumerate([0.075, 0.2, 0.45]):
            out["sat" + str(j)] = np.tanh(t * score) * t
        out["surprise"] = np.sign(score) * np.sqrt(abs(score) / (h + 5))
        out["quad"] = d * abs(d)
        out["count"] = np.log1p(n)
        out["skew"] = d * (sums(p) + 2) / (n + 10)
        out["income_risk"] = d * np.clip(src["full"][q] - d, -5, 3)
        out["income_band"] = d * np.log(f.monthly_income.values[q] / 6000)
        # Summarize the strongest residual effects within exact numeric tokens.
        vec = []
        for c in f.select_dtypes("float"):
            v = pd.factorize(f[c])[0]
            g = np.bincount(v[a], residual, minlength=v.max() + 1)
            info = np.bincount(
                v[a], src["fitted"] * (1 - src["fitted"]), minlength=len(g)
            )
            vec.append((g / (info + 40))[v[q]])
        out["value_sum"] = np.sum(vec, axis=0)
        out["value_abs"] = np.sum(np.abs(vec), axis=0)
        out["value_max"] = np.max(vec, axis=0)
        out["value_min"] = np.min(vec, axis=0)
        for label, t in out.items():
            assert np.isfinite(t).all()
            save(label, i, b, expit(t[: len(b)]), expit(t[len(b) :]))
        print(i, flush=True)


if __name__ == "__main__":
    run()
