from check import choose
from experiment import *

CAPS = [1500, 2000, 2500, 3000]
PATIENCE = 150


def fit_curve(k, native, cols, cats, a, b, c, d):
    config = settings(k, 3000, native)
    args = catargs(cols, cats, native)
    if k == "X":
        config.update(early_stopping_rounds=PATIENCE, eval_metric="logloss")
        args.update(eval_set=[(c, d)], verbose=False)
    if k == "C":
        config.update(eval_metric="Logloss")
        args.update(
            eval_set=(c, d), early_stopping_rounds=PATIENCE, use_best_model=False
        )
    if k == "L":
        import lightgbm as lgb

        args.update(
            eval_set=[(c, d)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
    m = model(k, config, int(os.environ.get("THREADS", 1)))
    m.fit(a, b, **args)
    if k == "C":
        hist = m.get_evals_result()["validation"]["Logloss"]
    if k == "X":
        hist = m.evals_result()["validation_0"]["logloss"]
    if k == "L":
        hist = m.evals_result_["valid_0"]["binary_logloss"]
    return m, np.asarray(hist)


def predict(m, k, z, n):
    kwargs = {
        "L": dict(num_iteration=n),
        "X": dict(iteration_range=(0, n)),
        "C": dict(ntree_end=n, thread_count=1),
    }
    return m.predict_proba(z, **kwargs[k])[:, 1]


def selected(k):
    return (
        pd.read_csv(OUT / f"{k}_confirm.csv", keep_default_na=False).iloc[0].to_dict()
    )


def runfold(k, i, x, y, cats):
    case = selected(k)
    native = case["native"]
    train, val = list(StratifiedKFold(5, shuffle=True, random_state=713).split(x, y))[i]
    a, b = train_test_split(
        train, test_size=0.06, random_state=39 + i, stratify=y[train]
    )
    raw = list(x.columns[:27])
    r = rank(k, x.iloc[a], y[a], raw) if case["drop_pct"] else []
    cols = choose(x, r, case)
    data = matrix(x, cols, cats, native)
    tr, stop, test = [data.iloc[j] if native else data[j] for j in [a, b, val]]
    m, h = fit_curve(k, native, cols, cats, tr, y[a], stop, y[b])
    print(k, i, "trained", len(h), "best", np.argmin(h) + 1, flush=True)
    rows = []
    cache = {}
    for cap in CAPS:
        n = int(np.argmin(h[:cap]) + 1)
        if n not in cache:
            cache[n] = predict(m, k, test, n)
        p = cache[n]
        rows.append(
            dict(
                kind=k,
                fold=i,
                cap=cap,
                trees=n,
                trained=len(h),
                inner_loss=h[n - 1],
                auc=roc_auc_score(y[val], p),
                loss=log_loss(y[val], p),
                removed=" ".join(c for c in raw if c not in cols),
            )
        )
    np.savez(
        OUT / f"{k}{i}.npz",
        idx=val,
        **{str(row["cap"]): cache[row["trees"]] for row in rows},
    )
    pd.DataFrame(rows).to_csv(OUT / f"{k}{i}.csv", index=False)
    print(k, i, "done", rows[-1]["auc"], flush=True)


def evaluate(k, x, y, cats):
    todo = [i for i in range(5) if not (OUT / f"{k}{i}.csv").exists()]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: runfold(k, i, x, y, cats), todo))
    df = pd.concat([pd.read_csv(OUT / f"{k}{i}.csv") for i in range(5)])
    rows = []
    for cap in CAPS:
        oof = np.full(len(y), np.nan)
        for i in range(5):
            with np.load(OUT / f"{k}{i}.npz") as f:
                oof[f["idx"]] = f[str(cap)]
        r = df[df.cap == cap]
        rows.append(
            dict(
                kind=k,
                cap=cap,
                trees=int(r.trees.median()),
                oof=roc_auc_score(y, oof),
                loss=log_loss(y, oof),
                std=r.auc.std(),
                **{f"fold{i+1}": v for i, v in enumerate(r.auc)},
            )
        )
    print(pd.DataFrame(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{k}_caps.csv", index=False)


if __name__ == "__main__":
    x, y, z, s, cats = inputs()
    evaluate(sys.argv[1], x, y, cats)
