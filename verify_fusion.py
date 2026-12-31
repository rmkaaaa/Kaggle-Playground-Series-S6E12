from fusion import *


def verify():
    y, d, o = inputs()
    rows = []
    for kind in ["shift", "scale"]:
        x = fuse(d, o, kind)
        for seed in [42, 1986, 781]:
            idx = splits(y, seed)
            scores = metrics(y, meta(x, y, idx, 0.05), idx)
            base_pred = np.load(CACHE / f"aligned_7_full_0.05_{seed}.npy")
            diff = scores - metrics(y, base_pred, idx)
            print(kind, seed, scores[0], diff, flush=True)
            rows.append([kind, seed, scores[0], *diff])
            pd.DataFrame(
                rows,
                columns="kind seed auc delta fold1 fold2 fold3 fold4 fold5".split(),
            ).to_csv("interaction_check.csv", index=False)


if __name__ == "__main__":
    verify()
