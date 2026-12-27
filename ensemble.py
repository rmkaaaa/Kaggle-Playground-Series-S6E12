from models import (
    ROOT,
    OUT,
    CACHE,
    inputs,
    generate,
    kinds,
    np,
    pd,
    json,
    os,
    ThreadPoolExecutor,
)
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

labels = ["XGBoost", "CatBoost", "LightGBM"]
grid = (
    np.array(
        [(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)], dtype=float
    )
    / 20
)


def read_fold(i):
    valid, test = [], []
    for k in kinds:
        with np.load(CACHE / f"{k}{i}.npz") as f:
            if valid:
                assert np.array_equal(idx, f["idx"])
            idx = f["idx"]
            valid.append(f["valid"])
            test.append(f["test"])
    return (
        idx,
        np.column_stack(valid).astype(float),
        np.column_stack(test).astype(float),
    )


def transform(p, method):
    return p if method == "probability" else rankdata(p, axis=0) / len(p)


def curve(p, y):
    positive = y == 1
    n = positive.sum()
    offset = n * (n + 1) / 2
    scale = n * (len(y) - n)

    def auc(w):
        ranks = rankdata(p @ w)
        return (ranks[positive].sum() - offset) / scale

    return np.array([auc(w) for w in grid])


def blend():
    x, y, z, sample, cats = inputs()
    del x, z
    parts = [read_fold(i) for i in range(5)]
    p = np.zeros((len(y), 3))
    fold = np.full(len(y), -1)
    for i, (idx, pred, _) in enumerate(parts):
        p[idx] = pred
        fold[idx] = i
    assert (fold >= 0).all() and np.isfinite(p).all()
    np.savez(CACHE / "oof.npz", pred=p, fold=fold, target=y)
    pd.DataFrame(p - y[:, None], columns=labels).corr().to_csv(
        OUT / "error_correlation.csv"
    )
    pd.DataFrame(p, columns=labels).corr().to_csv(OUT / "prediction_correlation.csv")
    results = []

    def record(name, values):
        aucs = [roc_auc_score(y[idx], values[idx]) for idx, _, _ in parts]
        results.append(
            dict(
                method=name,
                mean_auc=np.mean(aucs),
                oof_auc=roc_auc_score(y, values),
                **{f"fold{i+1}": a for i, a in enumerate(aucs)},
            )
        )

    for j, name in enumerate(labels):
        record(name, p[:, j])
    options = {}
    for method in ["probability", "rank"]:
        mats = [transform(a, method) for _, a, _ in parts]
        with ThreadPoolExecutor(int(os.environ.get("WORKERS", 4))) as pool:
            table = np.stack(
                list(pool.map(lambda i: curve(mats[i], y[parts[i][0]]), range(5)))
            )
        search = pd.DataFrame(grid, columns=labels)
        for i, row in enumerate(table):
            search[f"fold{i+1}"] = row
        search["mean_auc"] = table.mean(axis=0)
        search.sort_values("mean_auc", ascending=False).to_csv(
            OUT / (method + "_grid.csv"), index=False
        )
        for tune in [False, True]:
            name = method + ("_weighted" if tune else "_equal")
            values = np.zeros(len(y))
            equal = np.ones(3) / 3
            weights = []
            for i, (idx, _, _) in enumerate(parts):
                w = (
                    grid[np.delete(table, i, axis=0).mean(axis=0).argmax()]
                    if tune
                    else equal
                )
                weights.append(w)
                values[idx] = mats[i] @ w
            record(name, values)
            w = grid[table.mean(axis=0).argmax()] if tune else equal
            options[name] = w
            pd.DataFrame(
                weights + [w], columns=labels, index=[1, 2, 3, 4, 5, "submission"]
            ).to_csv(OUT / (name + "_weights.csv"))
            print(name, w, results[-1]["mean_auc"], flush=True)
    report = pd.DataFrame(results).sort_values("mean_auc", ascending=False)
    report.to_csv(OUT / "comparison.csv", index=False)
    print(report.to_string(index=False))
    winner = next(n for n in report.method if n in options)
    w = options[winner]
    final = np.mean(
        [transform(q, winner.split("_")[0]) @ w for _, _, q in parts], axis=0
    )
    assert np.isfinite(final).all() and np.all((final >= 0) & (final <= 1))
    sample["attrition"] = final
    sample.to_csv(ROOT / "submission.csv")
    (OUT / "weights.json").write_text(
        json.dumps(dict(method=winner, weights=dict(zip(labels, w))), indent=2)
    )


if __name__ == "__main__":
    generate()
    blend()
