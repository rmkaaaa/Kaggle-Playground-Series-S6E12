from pool import *


def run():
    y = (
        pd.read_csv(ROOT / "data/train.csv", usecols=["attrition"])
        .attrition.eq("Yes")
        .to_numpy()
    )
    rows = []
    subsets = {}
    for seed in [42, 1986, 781]:
        idx = splits(y, seed)

        def p(key):
            return np.load(CACHE / f"aligned_7_{key}_{seed}.npy")

        joint = p("full_0.05")
        for ref in ["original_0.5", "none_0.5"]:
            prev = p(ref)
            base_auc = metrics(y, prev, idx)
            new_auc = metrics(y, joint, idx)
            delta = new_auc - base_auc
            rows.append(
                [seed, ref, base_auc[0], new_auc[0], *delta, int((delta[1:] > 0).sum())]
            )
            if seed == 42:
                rng = np.random.default_rng(77)
                vals = []
                for _ in range(300):
                    b = rng.choice(len(y), 59973, replace=False)
                    truth = y[b]
                    vals.append(
                        (
                            rankdata(joint[b])[truth].sum()
                            - rankdata(prev[b])[truth].sum()
                        )
                        / (truth.sum() * (~truth).sum())
                    )
                subsets[ref] = vals
                print(
                    ref,
                    np.quantile(vals, [0.05, 0.50, 0.95]),
                    (np.array(vals) > 0).sum(),
                    flush=True,
                )
    pd.DataFrame(
        rows,
        columns="seed reference ref_auc joint_auc delta fold1 fold2 fold3 fold4 fold5 wins".split(),
    ).to_csv("paired.csv", index=False)
    pd.DataFrame(subsets).to_csv("samples.csv", index=False)


if __name__ == "__main__":
    run()
