from prepare import *


def train():
    f, y = load_all()
    inc = pd.factorize(f.monthly_income)[0]
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        src = np.load(CACHE / f"add{i}.npz")
        q = np.r_[b, len(y) : len(f)]
        k = inc[a]
        n = inc.max() + 1
        p = expit(src["full"][a] - src["delta"][a])

        def agg(v):
            return np.bincount(k, v, minlength=n)[inc[q]]

        truth = agg(y[a])
        h = agg(p * (1 - p))
        mu = agg(p)
        count = agg(np.ones(len(p)))
        z = (truth - mu) / np.sqrt(h + 2)

        def write(key, t):
            save(key, i, b, expit(t[: len(b)]), expit(t[len(b) :]))

        for j in range(3):
            factor = np.array(
                [1 / (1 + h / 10), h / (h + 10) - h / (h + 120), h / (h + 120)]
            )[j]
            write(f"curve{j}_", np.tanh(0.7 * z) * factor)
            write(f"tail{j}_", (np.maximum(np.minimum(z, 4), -4) ** 2) * factor / 4)
        for j, t in enumerate([0.1, 0.3, 0.7]):
            llr = truth * t - agg(np.log1p(p * np.expm1(t)))
            nllr = -truth * t - agg(np.log1p(p * np.expm1(-t)))
            write(f"posterior{j}_", expit(llr - 1.55) - expit(nllr - 1.55))
        # Compare average model risk and observed exits for the income group.
        write(
            "odds", logit((truth + 3) / (count + 16)) - logit((mu + 3) / (count + 16))
        )
        write("skewness", np.clip(z, -4, 4) ** 2 / 4)


if __name__ == "__main__":
    train()
