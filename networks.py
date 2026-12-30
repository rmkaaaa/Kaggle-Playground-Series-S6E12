from models import ROOT, CACHE, load, StratifiedKFold, np, pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import torch
import torch.nn as nn
import sys, os

torch.set_num_threads(int(os.environ.get("NN_THREADS", 1)))
torch.set_num_interop_threads(1)
networks = ["MLP", "TabM", "RealMLP"]


def arrays():
    x, y, z, _ = load(ROOT / "data")
    cats = list(x.select_dtypes("object"))
    cont = [c for c in x.columns if c not in cats]

    def encode(frame):
        return np.column_stack(
            [
                pd.Categorical(frame[c], categories=sorted(x[c].unique())).codes.astype(
                    "int64"
                )
                + 1
                for c in cats
            ]
        )

    return (
        (x[cont].to_numpy("float32"), encode(x)),
        y.to_numpy(),
        (z[cont].to_numpy("float32"), encode(z)),
    )


def simple(
    name, x, y, z, a, b, seed, width=96, drop=0.22, lr=0.004, steps=13, decay=0.02
):
    torch.manual_seed(seed)
    scale = StandardScaler().fit(x[0][a])
    enc = OneHotEncoder(
        handle_unknown="ignore", sparse_output=False, dtype=np.float32
    ).fit(x[1][a])

    def transform(data, idx):
        matrix = np.concatenate(
            [scale.transform(data[0][idx]).clip(-6, 6), enc.transform(data[1][idx])],
            axis=1,
        )
        return torch.from_numpy(np.ascontiguousarray(matrix))

    features = transform(x, a)
    target = torch.from_numpy(y[a].astype("float32"))
    d = features.shape[1]
    if name == "MLP":
        net = nn.Sequential(
            nn.Linear(d, width),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width // 2, 1),
        )
        epochs = steps
    else:
        from tabm import TabM

        net = TabM.make(
            n_num_features=d,
            cat_cardinalities=None,
            d_out=1,
            k=4,
            n_blocks=2,
            d_block=64,
            dropout=0.15,
        )
        epochs = 12
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00025
    )

    def logits(xb):
        return net(xb).reshape(len(xb), -1)

    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(a)).split(2048):
            out = logits(features[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(
                out, target[idx, None].expand_as(out)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch % 4 == 0:
            print(name, seed, epoch, round(loss.item(), 5), flush=True)
    net.eval()

    @torch.no_grad()
    def pred(data, idx):
        return torch.cat(
            [
                logits(batch).sigmoid().mean(1)
                for batch in transform(data, idx).split(4096)
            ]
        ).numpy()

    return pred(x, b), pred(z, slice(None))


def real(x, y, z, a, b, seed):
    from pytabkit.models.realmlp import RealMLPConfig, fit, predict

    cfg = RealMLPConfig(
        n_hidden_layers=2,
        hidden_width=64,
        plr_hidden_1=4,
        plr_hidden_2=2,
        n_epochs=12,
        batch_size=2048,
        predict_batch_size=4096,
        lr=0.04,
        p_drop=0.15,
        n_ens=1,
        verbosity=0,
    )
    sizes = (x[1].max(axis=0) + 1).tolist()
    m, _ = fit(
        cfg,
        torch.tensor(x[0][a]),
        torch.tensor(x[1][a]),
        sizes,
        torch.tensor(y[a, None]),
        torch.arange(len(a))[None, :],
        n_classes=2,
        seed=seed,
        device="cpu",
    )

    def pred(data, idx):
        return (
            predict(m, torch.tensor(data[0][idx]), torch.tensor(data[1][idx]))[0]
            .softmax(-1)[:, 1]
            .detach()
            .numpy()
        )

    return pred(x, b), pred(z, slice(None))


def run(name, only=None):
    x, y, z = arrays()
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(x[0], y)
    ):
        path = CACHE / f"{name}{i}.npz"
        if path.exists() or (only is not None and i not in only):
            continue
        seed = 409 + i
        p, q = (
            real(x, y, z, a, b, seed)
            if name == "RealMLP"
            else simple(name, x, y, z, a, b, seed)
        )
        assert len(p) == len(b) and len(q) == len(z[0]) and np.isfinite(q).all()
        print("score", name, i, roc_auc_score(y[b], p), log_loss(y[b], p), flush=True)
        np.savez(path, idx=b, valid=p, test=q)


if __name__ == "__main__":
    run(sys.argv[1], list(map(int, sys.argv[2:])) or None)
