"""Evaluate regularized additive models using out-of-fold predictions."""

from models import ROOT, CACHE, load, np, pd, StratifiedKFold, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix


from scipy.optimize import minimize
from scipy.special import expit


def optimize(X, target, c):
    scale = np.sqrt(X.shape[0] / (np.asarray(X.power(2).sum(axis=0)).ravel() + 1 / c))

    # Apply diagonal scaling in parameter space and preserve the original penalty.
    def objective(v):
        beta = v[:-1] * scale
        eta = X @ beta + v[-1]
        error = expit(eta) - target
        loss = np.logaddexp(0, eta).sum() - target @ eta + 0.5 * (beta @ beta) / c
        grad = np.r_[(X.T @ error + beta / c) * scale, error.sum()]
        return loss / len(target), grad / len(target)

    res = minimize(
        objective,
        np.zeros(X.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 360, "ftol": 1e-10, "gtol": 1e-6},
    )
    print(res.message, res.nit, flush=True)
    return lambda X: expit(X @ (res.x[:-1] * scale) + res.x[-1]), res.nit


def features(x):
    bins = {}
    for col, s in x.items():
        if s.dtype == object:
            bins[col] = s
        elif col == "monthly_income":
            bins[col] = s // 500
            bins["thousands"] = s // 1000
            bins["hundreds"] = s // 100 % 10
        else:
            bins[col] = np.floor(s)
            if s.dtype.kind == "f":
                bins[col + "_digit"] = np.rint(10 * s).astype(int) % 10
    return pd.DataFrame(bins)


def run(refined=False):
    prefix = "refined" if refined else "step"
    report = "refined.csv" if refined else "steps.csv"
    x, y, z, sample = load(ROOT / "data")
    f = features(x)
    t = features(z)
    nums = x.select_dtypes("number").columns
    rows = []
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(x, y)
    ):
        old = [np.load(CACHE / f"{k}{i}.npz") for k in "XCL"]
        assert all(np.array_equal(v["idx"], b) for v in old)
        base = sum(w * v["valid"].astype(float) for w, v in zip([0.4, 0.4, 0.2], old))
        auc = lambda p: roc_auc_score(y.iloc[b], p)
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=80).fit(f.iloc[a])
        avg, sd = x.iloc[a][nums].mean(), x.iloc[a][nums].std()

        def design(frame, tokens):
            return hstack(
                [enc.transform(tokens), csr_matrix(((frame[nums] - avg) / sd).values)],
                format="csr",
            )

        train = design(x.iloc[a], f.iloc[a])
        val = design(x.iloc[b], f.iloc[b])
        test = design(z, t)
        for c in [0.2] if refined else [0.02, 0.2]:
            if refined:
                predict, iterations = optimize(
                    train, y.iloc[a].to_numpy(dtype=float), c
                )
                p, q = predict(val), predict(test)
            else:
                model = LogisticRegression(C=c, solver="lbfgs", max_iter=160, tol=1e-5)
                model.fit(train, y.iloc[a])
                p, q = model.predict_proba(val)[:, 1], model.predict_proba(test)[:, 1]
                iterations = model.n_iter_[0]
            np.savez(CACHE / f"{prefix}{c}_{i}.npz", idx=b, valid=p, test=q)
            row = [i, c, iterations, auc(p), auc(base)] + [
                auc(base + w * (p - base)) - auc(base) for w in [0.1, 0.25, 0.5]
            ]
            print(row, flush=True)
            rows.append(row)
            pd.DataFrame(
                rows,
                columns="fold C iterations auc base delta10 delta25 delta50".split(),
            ).to_csv(ROOT / report, index=False)


if __name__ == "__main__":
    run()
    run(refined=True)
