"""OOF Judge by Takehiro Yasuda, including yekenot's RealMLP. No training labels from the archive."""

from candidates import *
from zipfile import ZipFile
from scipy.special import ndtri
from scipy.stats import rankdata
from pathlib import Path
import sys


def splits(y, seed=42):
    return [
        b for _, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)
    ]


def read(path):
    x, y, z, s = load(ROOT / "data")
    y = y.to_numpy()
    cols = []
    data = [[], []]
    scores = []
    with ZipFile(path) as src:
        for key in ["base", "gpt2_own", "yekenot_realmlp"]:
            for j, (suffix, ids) in enumerate([("oof", x.index), ("test", z.index)]):
                (fname,) = [
                    n
                    for n in src.namelist()
                    if Path(n).name == key + "_" + suffix + ".csv"
                ]
                t = pd.read_csv(src.open(fname))
                assert pd.Index(t.pop("id")).equals(ids)
                if "fold" in t:
                    fold = t.pop("fold").to_numpy()
                    assert j == 0 and all(
                        np.all(fold[b] == i) for i, b in enumerate(splits(y))
                    )
                if not j:
                    names = list(t.columns)
                    if key == "base":
                        assert names == [
                            "glmboost",
                            "realmlp",
                            "gpt2",
                            "gentf_random",
                            "gentf_fixed_bag4",
                        ]
                    elif key == "gpt2_own":
                        assert names == ["gpt2_llr"]
                    else:
                        assert names == ["attrition"]
                    cols += names
                    for col in names:
                        v = roc_auc_score(y, t[col])
                        print(col, v, flush=True)
                        assert 0.80 < v < 0.85
                        scores.append([key, col, v])
                assert list(t.columns) == names and np.isfinite(t.values).all()
                if key != "gpt2_own":
                    assert t.min().min() >= 0 and t.max().max() <= 1
                data[j].append(t.values)
    pd.DataFrame(scores, columns=["source", "model", "auc"]).to_csv(
        "individual.csv", index=False
    )
    for key, t in zip(["train", "test"], data):
        raw = np.column_stack(t)
        ranks = (rankdata(raw, axis=0) - 0.5) / len(raw)
        normal = ndtri(ranks)
        logits = logit(ranks)
        anchor = logit(np.clip(raw[:, [0, 1, 2, 3, 6]], 1e-7, 1 - 1e-7)).mean(axis=1)
        aligned = np.column_stack(
            [
                np.interp(r * len(raw) - 0.5, np.arange(len(raw)), np.sort(anchor))
                for r in ranks.T
            ]
        )
        hybrid = aligned.copy()
        hybrid[:, [0, 1, 2, 3, 6]] = logit(
            np.clip(raw[:, [0, 1, 2, 3, 6]], 1e-7, 1 - 1e-7)
        )
        hybrid[:, 5] = raw[:, 5]
        np.savez(
            CACHE / f"bank_{key}.npz",
            normal=normal,
            logits=logits,
            aligned=aligned,
            hybrid=hybrid,
        )
    keys = base + allcases["combined"]
    np.save(CACHE / "ours.npy", getraw(keys, splits(y, 1986)))
    for i in range(5):
        np.save(CACHE / f"ours_test{i}.npy", gettest(keys, i))


if __name__ == "__main__":
    read(sys.argv[1])
