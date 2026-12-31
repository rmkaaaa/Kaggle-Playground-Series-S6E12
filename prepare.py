from models import *
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def load_all():
    x, y, z, _ = load(ROOT / "data")
    return pd.concat([x, z], ignore_index=True), y.to_numpy()


def save(k, i, b, p, q):
    np.savez(CACHE / f"{k}{i}.npz", idx=b, valid=p, test=q)


def encoded():
    f, y = load_all()
    tokens = []
    for c, s in f.items():
        tokens.append(s)
        if s.dtype.kind == "f":
            tokens.extend([np.floor(s), np.rint(s * 10) % 10])
    inc = f.monthly_income
    tokens.extend([inc // 500, inc % 1000, inc // 100 % 10, inc // 10 % 10])
    codes = [pd.factorize(t)[0].astype("int32") for t in tokens]
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        features = np.zeros((len(f), len(codes)), dtype="float32", order="F")
        splits = [
            (a[j], a[k])
            for j, k in StratifiedKFold(5, shuffle=True, random_state=121 + i).split(
                a, y[a]
            )
        ]
        splits.append((a, np.r_[b, len(y) : len(f)]))
        for j, v in enumerate(codes):
            count = v.max() + 1
            for fit, apply in splits:
                n = np.bincount(v[fit], minlength=count)
                total = np.bincount(v[fit], weights=y[fit], minlength=count)
                features[apply, j] = logit((total + 40 * y[fit].mean()) / (n + 40))[
                    v[apply]
                ]
        raw = StandardScaler().fit(features[a]).transform(features).astype(float)
        m = LogisticRegression(solver="lbfgs", C=0.05, max_iter=250, tol=1e-6).fit(
            raw[a], y[a]
        )
        p = m.predict_proba(raw[b])[:, 1]
        print(i, roc_auc_score(y[b], p), flush=True)
        save("encoded", i, b, p, m.predict_proba(raw[len(y) :])[:, 1])


if __name__ == "__main__":
    encoded()
