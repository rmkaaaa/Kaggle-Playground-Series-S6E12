import os

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ThreadPoolExecutor
from data_io import load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
old = pd.read_csv(ROOT / "tuned_models.csv").set_index("kind")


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


CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
kinds = "XCL"
rounds = {"X": 1202, "C": 1585, "L": 1537}
extra = [
    "frac_work_life_balance_score",
    "frac_burnout_score",
    "frac_total_working_years",
]


def generate():
    x, y, z, s, cats = inputs()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=1986).split(x, y))

    def fit_one(task):
        k, i = task
        path = CACHE / f"{k}{i}.npz"
        if path.exists():
            return
        a, b = folds[i]
        cols = list(x.columns[:27]) + (extra if k == "L" else [])
        m = model(k, settings(k, rounds[k], ""))
        m.fit(matrix(x.iloc[a], cols, cats, ""), y[a])

        def predict(frame):
            return m.predict_proba(
                matrix(frame, cols, cats, ""),
                **({"thread_count": 1} if k == "C" else {}),
            )[:, 1]

        p = predict(x.iloc[b])
        q = predict(z)
        np.savez(path, idx=b, valid=p, test=q)
        print(k, i, roc_auc_score(y[b], p), flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 5))) as pool:
        list(pool.map(fit_one, [(k, i) for i in range(5) for k in "CXL"]))


if __name__ == "__main__":
    generate()
