"""Estimate class-conditional pair evidence relative to single features."""

from prepare import *
from itertools import combinations


def run():
    f, y = load_all()
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        q = np.r_[b, len(y) : len(f)]
        tokens = []
        for c in f.columns:
            if c == "monthly_income":
                continue
            v = pd.factorize(f[c])[0].astype("int32")
            j = v[a]
            n = v.max() + 1
            cnt = np.bincount(j, minlength=n)
            t = np.bincount(j, y[a], minlength=n)
            tokens.append((v, logit((t + 50 * y[a].mean()) / (cnt + 50))))
        prior = logit(y[a].mean())
        vals = np.zeros((4, len(q)))
        for (v, vlog), (u, ulog) in combinations(tokens, 2):
            key = v * len(ulog) + u
            j = key[a]
            n = len(ulog) * len(vlog)
            cnt = np.bincount(j, minlength=n)
            t = np.bincount(j, y[a], minlength=n)
            base = expit((vlog[:, None] + ulog[None, :] - prior).ravel())
            for k, s in enumerate((3, 50, 1000)):
                r = logit((t + s * base) / (cnt + s)) - logit(base)
                vals[k] += r[key[q]]
            vals[3] += cnt[key[q]] == 0
        for k, t in enumerate(vals):
            pp = expit(t / 100)
            save(f"nb{k}_", i, b, pp[: len(b)], pp[len(b) :])
        print(i, flush=True)


if __name__ == "__main__":
    run()
