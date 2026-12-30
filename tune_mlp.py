"""Screen hyperparameters on fold 0 and validate the selected setup on folds 1–4."""

from networks import arrays, simple, np, pd, StratifiedKFold, CACHE, ROOT, roc_auc_score

configs = [
    (96, 0.22, 0.004, 13, 0.02),
    (64, 0.10, 0.003, 16, 0.01),
    (128, 0.30, 0.005, 18, 0.04),
    (96, 0.15, 0.002, 24, 0.005),
    (128, 0.08, 0.003, 18, 0.01),
    (64, 0.35, 0.006, 22, 0.03),
]
x, y, z = arrays()
rows = []
for i, (a, b) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=1986).split(x[0], y)
):
    old = np.load(CACHE / f"MLP{i}.npz")
    assert np.array_equal(old["idx"], b)
    base = sum(
        w * np.load(CACHE / f"{k}{i}.npz")["valid"].astype(float)
        for k, w in zip("XCL", [0.4, 0.4, 0.2])
    )

    def score(p):
        return roc_auc_score(y[b], p)

    ref = score(base)
    for j in range(len(configs)) if i == 0 else [0, winner]:
        path = CACHE / f"trial{j}_fold{i}.npz"
        if j and not path.exists():
            p, q = simple("MLP", x, y, z, a, b, 409 + i, *configs[j])
            np.savez(path, idx=b, valid=p, test=q)
        p = np.load(path)["valid"] if j else old["valid"]
        row = [
            i,
            j,
            *configs[j],
            score(p),
            ref,
            score(0.97 * base + 0.03 * p) - ref,
            score(0.9 * base + 0.1 * p) - ref,
        ]
        print(row, flush=True)
        rows.append(row)
        pd.DataFrame(
            rows,
            columns="fold trial width dropout lr epochs decay auc base delta03 delta10".split(),
        ).to_csv(ROOT / "tuning.csv", index=False)
    if i == 0:
        winner = max(rows[1:], key=lambda r: r[-2])[1]
