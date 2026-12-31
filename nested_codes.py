"""Build validation encodings without using outer-fold labels, even for the meta training rows."""

from pool import *


def run():
    y, d, o = inputs()
    f, _ = load_all()
    features = []
    for c, s in f.items():
        features.append(s)
        if s.dtype.kind == "f":
            features.extend([np.floor(s), np.rint(s * 10) % 10])
    assert len(features) == 49
    codes = [pd.factorize(t)[0].astype("int32") for t in features]
    del f, features
    idx = splits(y)
    preds = np.zeros((len(y), 3))
    for i, b in enumerate(idx):
        a = np.flatnonzero(~np.isin(np.arange(len(y)), b))
        raw = np.zeros((len(y), len(codes)), dtype="float32", order="F")
        for j, k in enumerate(codes):
            n = k.max() + 1
            total = np.bincount(k[a], y[a], minlength=n)
            counts = np.bincount(k[a], minlength=n)
            raw[b, j] = logit((total + 30 * y[a].mean()) / (counts + 30))[k[b]]
            for t in idx:
                if t is b:
                    continue
                g = total - np.bincount(k[t], y[t], minlength=n)
                h = counts - np.bincount(k[t], minlength=n)
                raw[t, j] = logit((g + 30 * g.sum() / h.sum()) / (h + 30))[k[t]]
        for j, (n, add) in enumerate([(5, False), (7, False), (7, True)]):
            x = np.column_stack([d["aligned"][:, :n], raw] + ([o] if add else []))
            sc = StandardScaler().fit(x[a])
            m = LogisticRegression(C=0.05, solver="newton-cholesky", tol=1e-8).fit(
                sc.transform(x[a]), y[a]
            )
            preds[b, j] = m.predict_proba(sc.transform(x[b]))[:, 1]
            del x
        print(i, [roc_auc_score(y[b], p) for p in preds[b].T], flush=True)
    res = []
    for name, p in zip(["five_te", "seven_te", "joint_te"], preds.T):
        res.append([name, *metrics(y, p, idx)])
        np.save(CACHE / f"{name}.npy", p)
    pd.DataFrame(res, columns="mode auc fold1 fold2 fold3 fold4 fold5".split()).to_csv(
        "nested_codes.csv", index=False
    )


if __name__ == "__main__":
    run()
