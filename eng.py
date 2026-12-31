from networks import *
from pytabkit.models.realmlp import RealMLPConfig, fit, predict
import multiprocessing as mp


def prepare():
    x, y, z, _ = load(ROOT / "data")
    f = pd.concat([x, z], ignore_index=True)
    cats = list(f.select_dtypes("object"))
    n = f.drop(columns=cats).astype("float32")
    for c in f.select_dtypes("float"):
        n[c + "_floor"] = np.floor(f[c])
        n[c + "_digit"] = np.rint(f[c] * 10) % 10
    inc = f.monthly_income
    n["th"] = inc // 1000
    n["tail"] = inc % 1000
    n["hund"] = inc // 100 % 10
    n["ten"] = inc // 10 % 10
    n["one"] = inc % 10
    n["bal"] = (
        f.work_life_balance_score
        + 0.18 * f.overtime_hours_per_week
        + 0.015 * f.commute_minutes
        - 7.8
    )
    n["p"] = (
        f.work_life_balance_score
        + 0.13 * f.overtime_hours_per_week
        + 0.011 * f.commute_minutes
        + 0.23 * f.burnout_score
        - 8.3
    )
    return (
        torch.from_numpy(np.ascontiguousarray(n.values, dtype="float32")),
        torch.from_numpy(np.column_stack([pd.factorize(f[c])[0] + 1 for c in cats])),
        y.to_numpy(),
    )


def train(i):
    a, b = folds[i]
    cfg = RealMLPConfig(
        n_hidden_layers=2,
        hidden_width=96,
        plr_hidden_1=4,
        plr_hidden_2=2,
        n_epochs=24,
        batch_size=2048,
        predict_batch_size=4096,
        lr=0.035,
        p_drop=0.2,
        n_ens=1,
        verbosity=0,
    )
    m, _ = fit(
        cfg,
        x[a],
        cat[a],
        sizes,
        torch.tensor(y[a, None]),
        torch.arange(len(a))[None, :],
        n_classes=2,
        seed=751 + i,
        device="cpu",
    )

    def out(t):
        return predict(m, x[t], cat[t])[0].softmax(-1)[:, 1].detach().numpy()

    p = out(b)
    q = out(slice(len(y), None))
    print(i, roc_auc_score(y[b], p), flush=True)
    np.savez(CACHE / f"engineered{i}.npz", idx=b, valid=p, test=q)


if __name__ == "__main__":
    x, cat, y = prepare()
    sizes = (cat.max(dim=0).values + 1).tolist()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y))
    for i in range(5):
        train(i)
