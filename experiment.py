import os

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from concurrent.futures import ThreadPoolExecutor
from data_io import load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
old = pd.read_csv(ROOT / "tuned_models.csv").set_index("kind")
rates = [0, 5, 10, 15, 20, 25]
workers = int(os.environ.get("WORKERS", 2))


def inputs():
    x, y, z, sample = load(ROOT / "data")
    cats = list(x.select_dtypes("object"))
    nums = list(x.select_dtypes("float"))
    for col in cats:
        levels = sorted(x[col].unique())
        for df in [x, z]:
            df[col] = pd.Categorical(df[col], categories=levels).codes
    for df in [x, z]:
        for col in nums:
            df["frac_" + col] = np.rint(df[col] * 10).astype(int) % 10
    return x.astype("float32"), y.to_numpy(), z.astype("float32"), sample, cats


def model(kind, par, threads=1):
    if kind == "L":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            **par, n_jobs=threads, verbosity=-1, random_state=42, force_col_wise=True
        )
    if kind == "X":
        from xgboost import XGBClassifier

        return XGBClassifier(**par, n_jobs=threads, tree_method="hist", random_state=42)
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        **par,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
        random_seed=42,
    )


def settings(k, n, native):
    p = json.loads(old.loc[k, "params"])
    p["n_estimators"] = n
    if native == "hot":
        p["one_hot_max_size"] = 30
    return p


def matrix(df, cols, cats, native):
    if not native:
        return np.ascontiguousarray(df[cols].to_numpy())
    return df[cols].astype({c: "int32" for c in cats if c in cols})


def catargs(cols, cats, native):
    return {"cat_features": [c for c in cats if c in cols]} if native else {}


def rank(k, x, y, cols, threads=1):
    m = model(k, settings(k, 240, ""), threads)
    m.fit(matrix(x, cols, [], ""), y)
    if k == "L":
        imp = m.booster_.feature_importance(importance_type="gain")
    elif k == "X":
        scores = m.get_booster().get_score(importance_type="total_gain")
        imp = [scores.get("f" + str(i), 0) for i in range(len(cols))]
    else:
        imp = m.feature_importances_
    return [cols[i] for i in np.argsort(imp, kind="stable")]


def columns(raw, ranking, rate, extra):
    remove = ranking[: round(len(raw) * rate / 100)]
    return [c for c in raw if c not in remove] + [
        f for f in extra if f[5:] not in remove
    ]


def screen(k, x, y, cats):
    use, _ = train_test_split(
        np.arange(len(y)), train_size=60000, stratify=y, random_state=21
    )
    x, y = x.iloc[use], y[use]
    raw = [c for c in x if not c.startswith("frac_")]
    frac = [c for c in x if c.startswith("frac_")]
    parts = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(x, y):
        parts.append((a, b, rank(k, x.iloc[a], y[a], raw)))
    pd.DataFrame([r for _, _, r in parts]).to_csv(OUT / f"{k}_ranks.csv", index=False)

    def task(case):
        rate, extra, native = case
        row = dict(kind=k, drop_pct=rate, extra=" ".join(extra), native=native)
        vals = []
        for j, (a, b, r) in enumerate(parts):
            cols = columns(raw, r, rate, extra)
            data = matrix(x, cols, cats, native)
            tr, va = (data.iloc[a], data.iloc[b]) if native else (data[a], data[b])
            m = model(k, settings(k, 240, native))
            m.fit(tr, y[a], **catargs(cols, cats, native))
            vals.append(roc_auc_score(y[b], m.predict_proba(va)[:, 1]))
            row[f"fold{j+1}"] = vals[-1]
        row["auc"] = np.mean(vals)
        print(k, rate, native, len(extra), row["auc"], flush=True)
        return row

    cases = [(p, f, "") for p in rates for f in [[], frac]] + [
        (0, [c], "") for c in frac
    ]
    if k == "C":
        cases += [(0, [], v) for v in ["hot", "ctr"]]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(task, cases))
        top = [
            r["extra"]
            for r in sorted(rows, key=lambda v: -v["auc"])
            if len(r["extra"].split()) == 1
        ][:3]
        best = max(
            [r for r in rows if not r["extra"] and not r["native"]],
            key=lambda r: r["auc"],
        )
        pairs = [top[:2], top[1:], top[::2], top]
        rows += list(
            pool.map(
                task, [(p, f, "") for p in sorted({0, best["drop_pct"]}) for f in pairs]
            )
        )
    pd.DataFrame(rows).sort_values("auc", ascending=False).to_csv(
        OUT / f"{k}_screen.csv", index=False
    )


if __name__ == "__main__":
    x, y, z, s, cats = inputs()
    screen(sys.argv[1], x, y, cats)
