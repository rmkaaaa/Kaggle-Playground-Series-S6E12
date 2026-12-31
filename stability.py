from candidates import *


def run_stability():
    _, y, _, _ = load(ROOT / "data")
    y = y.to_numpy()
    splits = [
        b for _, b in StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ]
    keys = base + allcases["combined"]
    x = getraw(keys, splits)
    rows = []
    for c in [0.01, 0.1, 0.5, 2]:
        a = meta(x[:, : len(base)], y, splits, c)
        b = meta(x, y, splits, c)
        values = metrics(y, b, splits)
        delta = values - metrics(y, a, splits)
        print(c, values[0], delta, flush=True)
        rows.append([c, values[0], *delta])
    pd.DataFrame(
        rows, columns="C auc delta fold1 fold2 fold3 fold4 fold5".split()
    ).to_csv("regularization.csv", index=False)


if __name__ == "__main__":
    run_stability()
