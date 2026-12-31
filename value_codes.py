"""Smoothed per-value target encodings, using train-only groups for each validation fold."""

from bank import *


def run():
    f, y = load_all()
    cols = []
    for c, s in f.items():
        cols.append(s)
        if s.dtype.kind == "f":
            cols.extend([np.floor(s), np.rint(s * 10) % 10])
    print("columns", len(cols), flush=True)
    oof = np.zeros((len(y), len(cols)), dtype=np.float32)
    test = np.zeros((len(f) - len(y), len(cols)), dtype=np.float32)
    folds = splits(y)
    for j, s in enumerate(cols):
        v = pd.factorize(s)[0].astype("int32")
        k = v[: len(y)]
        n = v.max() + 1
        total = np.bincount(k, y, minlength=n)
        count = np.bincount(k, minlength=n)
        for b in folds:
            g = total - np.bincount(k[b], y[b], minlength=n)
            h = count - np.bincount(k[b], minlength=n)
            enc = logit(
                (g + 30 * (y.sum() - y[b].sum()) / (len(y) - len(b))) / (h + 30)
            )
            oof[b, j] = enc[k[b]]
            test[:, j] += enc[v[len(y) :]] / 5
    np.save(CACHE / "te.npy", oof)
    np.save(CACHE / "te_test.npy", test)


if __name__ == "__main__":
    run()
