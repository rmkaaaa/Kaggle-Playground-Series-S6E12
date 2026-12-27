from final import *
from check import fit


def refit(k, x, y, cats, control=False):
    case = selected(k)
    prefix = k + "_raw" if control else k
    if control:
        case.update(drop_pct=0, extra="", native="")
    grid = pd.read_csv(OUT / f"{k}_caps.csv").sort_values(
        ["oof", "cap"], ascending=[False, True]
    )
    cap = int(grid.iloc[0].cap)
    oof = np.zeros(len(y))

    def one(item):
        i, (a, b) = item
        record = pd.read_csv(OUT / f"{k}{i}.csv").query("cap==@cap").iloc[0]
        config = dict(case, params=settings(k, int(record.trees), case["native"]))
        pred, cols = fit(
            config, x.iloc[a], y[a], x.iloc[b], cats, threads=3 if k == "C" else 1
        )
        oof[b] = pred
        score = roc_auc_score(y[b], pred)
        print(k, i, score, flush=True)
        return dict(
            kind=k,
            cap=cap,
            fold=i,
            trees=record.trees,
            auc=score,
            columns=" ".join(cols),
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                one,
                enumerate(
                    StratifiedKFold(5, shuffle=True, random_state=713).split(x, y)
                ),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{prefix}_refit.csv", index=False)
    full = dict(
        kind=k,
        oof=roc_auc_score(y, oof),
        loss=log_loss(y, oof),
        cap=cap,
        trees=int(df.trees.median()),
        previous_oof=old.loc[k, "oof"],
    )
    full["gain"] = full["oof"] - full["previous_oof"]
    full["wins"] = sum(
        row["auc"] > old.loc[k, f"fold{i+1}"] for i, row in enumerate(rows)
    )
    pd.DataFrame([full]).to_csv(OUT / f"{prefix}_score.csv", index=False)
    print(full, flush=True)


if __name__ == "__main__":
    x, y, z, s, cats = inputs()
    refit(sys.argv[1], x, y, cats, "--control" in sys.argv)
