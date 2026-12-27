from experiment import *


def shortlist(k):
    df = pd.read_csv(OUT / f"{k}_screen.csv", keep_default_na=False)
    raw = df.native.eq("")
    keep = df.drop_pct.eq(0)
    empty = df.extra.eq("")
    masks = [
        raw & keep & empty,
        raw & ~keep & empty,
        raw & keep & ~empty,
        raw & ~keep & ~empty,
    ]
    if k == "C":
        masks += [df.native.eq("hot"), df.native.eq("ctr")]
    return [df.loc[m].iloc[0].to_dict() for m in masks if m.any()]


def choose(x, r, case):
    return columns(
        [c for c in x if not c.startswith("frac_")],
        r,
        int(case["drop_pct"]),
        case["extra"].split(),
    )


def fit(config, x, y, z, cats, threads=4):
    k = config["kind"]
    native = config["native"]
    raw = list(x.columns[:27])
    r = rank(k, x, y, raw, 4) if config["drop_pct"] else []
    cols = choose(x, r, config)
    estimator = model(k, config["params"], threads)
    estimator.fit(matrix(x, cols, cats, native), y, **catargs(cols, cats, native))
    return estimator.predict_proba(matrix(z, cols, cats, native))[:, 1], cols


def confirm(k, x, y, cats):
    idx, _ = train_test_split(
        np.arange(len(y)), train_size=150000, random_state=41, stratify=y
    )
    x, y = x.iloc[idx], y[idx]
    raw = [c for c in x if not c.startswith("frac_")]
    folds = [
        (a, b, rank(k, x.iloc[a], y[a], raw))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=312).split(x, y)
    ]

    def trial(row):
        native = row["native"]
        values = []
        for j, (a, b, r) in enumerate(folds):
            cols = choose(x, r, row)
            tr = matrix(x.iloc[a], cols, cats, native)
            va = matrix(x.iloc[b], cols, cats, native)
            m = model(k, settings(k, 530, native))
            m.fit(tr, y[a], **catargs(cols, cats, native))
            auc = roc_auc_score(y[b], m.predict_proba(va)[:, 1])
            values.append(auc)
            row[f"fold{j+1}"] = auc
        row["auc"] = np.mean(values)
        print(row, flush=True)
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(trial, shortlist(k)))
    pd.DataFrame(rows).sort_values("auc", ascending=False).to_csv(
        OUT / f"{k}_confirm.csv", index=False
    )


if __name__ == "__main__":
    x, y, z, s, cats = inputs()
    confirm(sys.argv[1], x, y, cats)
