from screen_bank import *

keys = [
    "X",
    "C",
    "L",
    "MLP",
    "TabM",
    "RealMLP",
    "contrast",
    "soft",
    "strong",
    "pairs0_",
    "pairs1_",
] + allcases["combined"]


def matrix_final(v, o):
    mean = v.mean(1, keepdims=True)
    gap = v[:, 2:6].mean(1, keepdims=True) - o[:, :3].mean(1, keepdims=True)
    a = o[:, 6:9]
    return np.column_stack(
        [
            v,
            o,
            gap * a,
            gap * o[:, 11:14],
            a * np.clip(mean, -5, 3),
            (v - mean) * v.std(1, keepdims=True),
        ]
    )


def run():
    y = (
        pd.read_csv("data/train.csv", usecols=["attrition"])
        .attrition.eq("Yes")
        .to_numpy(int)
    )
    v = np.load(CACHE / "bank_train.npz")["aligned"]
    o = getraw(keys, splits(y, 1986))
    x = matrix_final(v, o)
    offset = v.mean(1)
    scores = []
    for seed in (42, 1986, 781):
        idx = splits(y, seed)
        p = fast(x, y, idx, offset, [0.05])[:, 0]
        scores.append(metrics(y, p, idx))
        print(seed, scores[-1], flush=True)
    print("mean", np.mean(scores, 0)[0], flush=True)
    sc = StandardScaler().fit(x)
    z = np.column_stack([sc.transform(x), np.ones(len(x))])
    mu = expit(offset)
    reg = np.eye(z.shape[1]) * 20
    reg[-1, -1] = 0
    beta = np.linalg.solve(z.T @ (z * (mu * (1 - mu))[:, None]) + reg, z.T @ (y - mu))
    vt = np.load(CACHE / "bank_test.npz")["aligned"]
    predictions = []
    for i in range(5):
        t = sc.transform(matrix_final(vt, gettest(keys, i)))
        predictions.append(expit(vt.mean(1) + t @ beta[:-1] + beta[-1]))
    s = pd.read_csv("data/sample_submission.csv")
    s.attrition = np.mean(predictions, axis=0)
    s.to_csv("submission_consensus.csv", index=False)
    p = pd.read_csv("submission_consensus.csv")
    assert (
        p.columns.tolist() == ["id", "attrition"]
        and p.id.is_unique
        and p.id.equals(pd.read_csv("data/test.csv", usecols=["id"]).id)
    )
    assert len(p) == 299867 and p.attrition.between(0, 1).all()
    print(p.attrition.describe())


if __name__ == "__main__":
    run()
