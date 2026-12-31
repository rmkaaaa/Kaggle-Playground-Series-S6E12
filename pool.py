"""Second level experiments. Every candidate is evaluated on identical rows."""

from bank import *
from concurrent.futures import ThreadPoolExecutor
import os


def inputs():
    y = (
        pd.read_csv(ROOT / "data/train.csv", usecols=["attrition"])
        .attrition.eq("Yes")
        .astype(int)
        .to_numpy()
    )
    d = dict(np.load(CACHE / "bank_train.npz"))
    return y, d, np.load(CACHE / "ours.npy")


def design(d, o, kind, n, local):
    v = d[kind][:, :n]
    if local == "none":
        return v
    if local == "original":
        return o[:, :14]
    if local == "own":
        return o
    if local == "income":
        return np.column_stack([v, o[:, :14]])
    if local == "full":
        return np.column_stack([v, o])
    if local == "small":
        return np.column_stack([v, o[:, [0, 1, 3, 7, 8, 9, 10, 11, 12, 13]], o[:, 14:]])
    if local == "residual":
        return np.column_stack([v, o[:, 8:11], o[:, 12:]])
    raise ValueError(local)


def compare(recipes, file, seed=42):
    y, d, o = inputs()
    idx = splits(y, seed)

    def one(rec):
        kind, n, local, c = rec
        x = design(d, o, kind, n, local)
        p = meta(x, y, idx, c)
        scores = metrics(y, p, idx)
        key = f"{kind}_{n}_{local}_{c}_{seed}"
        np.save(CACHE / f"{key}.npy", p)
        print(key, round(scores[0], 8), flush=True)
        return [kind, n, local, c, seed, *scores]

    with ThreadPoolExecutor(int(os.getenv("STACK_WORKERS", "3"))) as ex:
        rows = list(ex.map(one, recipes))
    table = pd.DataFrame(
        rows,
        columns="transform count local C seed auc fold1 fold2 fold3 fold4 fold5".split(),
    ).sort_values("auc", ascending=False)
    table.to_csv(ROOT / file, index=False)


if __name__ == "__main__":
    recipes = [("normal", 7, k, 0.5) for k in ["own", "original"]] + [
        ("aligned", n, "none", 0.5) for n in [5, 6]
    ]
    recipes += [
        (kind, 7, t, 0.5)
        for t in ["none", "income", "full"]
        for kind in ["normal", "logits", "aligned", "hybrid"]
    ]
    compare(recipes, "first_round.csv")
