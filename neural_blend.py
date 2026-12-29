from models import (
    CACHE,
    ROOT,
    OUT,
    np,
    pd,
    json,
    os,
    ThreadPoolExecutor,
    generate,
    load,
)
from networks import networks, run
OUT = OUT / "neural"
OUT.mkdir(exist_ok=True)
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import itertools

labels = ["XGBoost", "CatBoost", "LightGBM"] + networks
base = np.array([0.4, 0.4, 0.2, 0, 0, 0])


def candidates():
    allocations = [base[:3]]
    for a, b in itertools.permutations(range(3), 2):
        w = base[:3].copy()
        w[a] += 0.1
        w[b] -= 0.1
        allocations.append(w)
    mix = set()
    for trees in allocations:
        for amounts in itertools.product(range(8), repeat=3):
            if sum(amounts) > 7:
                continue
            extra = np.array(amounts) * 0.05
            mix.add(tuple(np.round(np.r_[trees * (1 - extra.sum()), extra], 6)))
        for j in range(3):
            for pct in [1, 2, 3, 4, 6, 7, 8, 9, 12, 15, 40, 50, 60, 70, 80, 90]:
                extra = np.eye(3)[j] * pct / 100
                mix.add(tuple(np.round(np.r_[trees * (1 - extra.sum()), extra], 6)))
    return np.array(sorted(mix))


grid = candidates()


def read(i):
    valid, test = [], []
    for name in ["X", "C", "L"] + networks:
        with np.load(CACHE / f"{name}{i}.npz") as f:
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
    return rankdata(p, axis=0) / len(p) if method == "rank" else p


def curve(p, y):
    positive = y == 1
    n = positive.sum()
    offset = n * (n + 1) / 2
    scale = n * (len(y) - n)
    return np.array([(rankdata(p @ w)[positive].sum() - offset) / scale for w in grid])


def blend():
    _, y, _, sample = load(ROOT / "data")
    y = y.to_numpy()
    parts = [read(i) for i in range(5)]
    p = np.full((len(y), 6), np.nan)
    fold = np.full(len(y), -1)
    for i, (idx, pred, _) in enumerate(parts):
        p[idx] = pred
        fold[idx] = i
    assert np.isfinite(p).all()
    np.savez(CACHE / "oof.npz", pred=p, fold=fold, target=y, labels=np.array(labels))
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
    record("current", p @ base)
    print(pd.DataFrame(results).to_string(index=False), flush=True)
    weights = []
    groups = {"trees": grid[:, 3:].sum(1) == 0, "all": np.ones(len(grid), bool)}
    for j, name in enumerate(networks):
        groups[name] = np.delete(grid[:, 3:], j, axis=1).sum(1) == 0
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
        for family, mask in groups.items():
            tag = method + "_" + family
            values = np.zeros(len(y))
            for i in range(6):
                scores = table if i == 5 else np.delete(table, i, axis=0)
                w = grid[mask][scores[:, mask].mean(axis=0).argmax()]
                weights.append(
                    dict(
                        method=tag,
                        split="submission" if i == 5 else str(i + 1),
                        **dict(zip(labels, w)),
                    )
                )
                if i < 5:
                    values[parts[i][0]] = mats[i] @ w
            record(tag, values)
        print(method, "done", flush=True)
    report = pd.DataFrame(results).sort_values("mean_auc", ascending=False)
    report.to_csv(OUT / "comparison.csv", index=False)
    print(report.to_string(index=False))
    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False)
    winner = report.iloc[0].method
    if winner == "current":
        w = base
    elif winner in labels:
        w = np.eye(6)[labels.index(winner)]
    else:
        w = np.array(
            [
                r[l]
                for r in weights
                if r["method"] == winner and r["split"] == "submission"
                for l in labels
            ]
        )
    final = np.mean(
        [transform(q, winner.split("_")[0]) @ w for _, _, q in parts], axis=0
    )
    assert np.isfinite(final).all() and np.all((final >= 0) & (final <= 1))
    sample["attrition"] = final
    sample.to_csv(ROOT / "submission.csv")
    (OUT / "winner.json").write_text(
        json.dumps(dict(method=winner, weights=dict(zip(labels, w))), indent=2)
    )


if __name__ == "__main__":
    generate()
    for name in networks:
        run(name)
    blend()
