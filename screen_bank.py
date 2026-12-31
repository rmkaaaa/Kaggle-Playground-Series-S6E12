"""Screen ridge strengths with a single Newton step from an aligned model consensus."""

from pool import *
from scipy.special import expit


def fast(x, y, idx, offset, cs):
    x = np.column_stack([StandardScaler().fit_transform(x), np.ones(len(y))])
    p = expit(offset)
    w = p * (1 - p)
    g = []
    h = []
    for b in idx:
        xb = x[b]
        g.append(xb.T @ (y[b] - p[b]))
        h.append(xb.T @ (xb * w[b, None]))
    ret = np.zeros((len(y), len(cs)))
    for i, b in enumerate(idx):
        rhs = sum(g) - g[i]
        B = sum(h) - h[i]
        pen = np.eye(B.shape[0])
        pen[-1, -1] = 0
        weights = np.column_stack([np.linalg.solve(B + pen / c, rhs) for c in cs])
        ret[b] = offset[b, None] + x[b] @ weights
    return ret


def matrix(d, o, mode):
    v = d["aligned"]
    if mode == "te5":
        return np.column_stack([v[:, :5], d["te"]])
    if mode == "te7":
        return np.column_stack([v, d["te"]])
    if mode == "public":
        return v
    if mode == "combined":
        return np.column_stack([v, o])
    if mode == "both":
        return np.column_stack([v, o, d["te"]])
    if mode == "calibration":
        return np.column_stack([v, o, d["hybrid"], d["normal"]])
    if mode == "conditional":
        mean = v.mean(1, keepdims=True)
        return np.column_stack([v, o, (v - mean) * mean, abs(v - mean), d["hybrid"]])
    if mode == "sparse":
        return np.column_stack([v, o[:, 8:11], o[:, 12:]])
    if mode == "nosteps":
        return np.column_stack([v, o[:, :8], o[:, 11:14]])
    raise ValueError(mode)


if __name__ == "__main__":
    y, d, o = inputs()
    idx = splits(y)
    d["te"] = np.load(CACHE / "te.npy")
    cs = [0.001, 0.01, 0.05, 0.5, 5]
    res = []
    for mode in [
        "public",
        "combined",
        "sparse",
        "nosteps",
        "te5",
        "te7",
        "both",
        "calibration",
        "conditional",
    ]:
        x = matrix(d, o, mode)
        out = fast(x, y, idx, d["aligned"][:, :5].mean(1), cs)
        for j, c in enumerate(cs):
            res.append([mode, c, roc_auc_score(y, out[:, j])])
        print(mode, np.round([a[-1] for a in res[-5:]], 8), flush=True)
        pd.DataFrame(res, columns=["mode", "C", "screen_auc"]).to_csv(
            "screen_bank.csv", index=False
        )
