import argparse
from experiment import (
    ROOT,
    OUT,
    old,
    inputs,
    screen,
    rank,
    model,
    settings,
    matrix,
    catargs,
    train_test_split,
    log_loss,
    roc_auc_score,
    pd,
    json,
)
from check import confirm, fit
from final import evaluate, selected


def summarize():
    allrows = pd.concat([pd.read_csv(OUT / f"{k}_caps.csv") for k in "CLX"])
    allrows = allrows.sort_values(["oof", "cap"], ascending=[False, True])
    allrows.to_csv(OUT / "summary.csv", index=False)
    scores = pd.concat(
        [
            pd.read_csv(OUT / f"{k}{variant}_score.csv").assign(control=bool(variant))
            for k in "CLX"
            for variant in ("", "_raw")
        ]
    ).sort_values("oof", ascending=False)
    scores.to_csv(OUT / "refit_scores.csv", index=False)
    print(scores, flush=True)
    best = scores.iloc[0]
    k = best.kind
    config = dict(
        kind=k,
        trees=int(best.trees),
        cap=int(best.cap),
        **{name: selected(k)[name] for name in ["native", "drop_pct", "extra"]},
    )
    if best.control:
        config.update(native="", extra="", drop_pct=0)
    config["params"] = settings(k, config["trees"], config["native"])
    (OUT / "winner.json").write_text(json.dumps(config, indent=2))
    print(allrows[["kind", "cap", "trees", "oof", "loss"]])
    return config


def submit(config, x, y, z, s, cats, compare):
    if compare:
        a, b, c, d = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
        p, cols = fit(config, a, c, b, cats)
        row = dict(auc=roc_auc_score(d, p), loss=log_loss(d, p), columns=" ".join(cols))
        print(row, flush=True)
        pd.DataFrame([row]).to_csv(OUT / "holdout.csv", index=False)
    s["attrition"], cols = fit(config, x, y, z, cats)
    assert s.index.equals(z.index) and s.attrition.between(0, 1).all()
    (OUT / "columns.txt").write_text("\n".join(cols) + "\n")
    s.to_csv(ROOT / "submission.csv")
    print("submission.csv", len(s))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    x, y, z, s, cats = inputs()
    if args.full:
        for k in "XLC":
            if not (OUT / f"{k}_screen.csv").exists():
                screen(k, x, y, cats)
            if not (OUT / f"{k}_confirm.csv").exists():
                confirm(k, x, y, cats)
            evaluate(k, x, y, cats)
            from refit import refit

            if not (OUT / f"{k}_score.csv").exists():
                refit(k, x, y, cats)
            if not (OUT / f"{k}_raw_score.csv").exists():
                refit(k, x, y, cats, True)
        config = summarize()
    else:
        config = json.loads((ROOT / "reference/winner.json").read_text())
    submit(config, x, y, z, s, cats, args.compare or args.full)
