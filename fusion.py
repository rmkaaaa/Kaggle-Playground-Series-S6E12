from screen_bank import *


def fuse(d, o, kind):
    v = d["aligned"]
    ref = v.mean(axis=1, keepdims=True)
    # GenTF and GPT-derived signals relative to the other predictive families.
    gen = v[:, [2, 3, 4, 5]].mean(axis=1, keepdims=True)
    tree = o[:, :3].mean(axis=1, keepdims=True)
    net = o[:, [4, 5, 6, 11]].mean(axis=1, keepdims=True)
    spread = gen - tree
    residuals = np.column_stack(
        [
            v[:, 4, None] - ref,
            v[:, 5, None] - ref,
            spread,
            tree - net,
            o[:, [3, 7]] - ref,
        ]
    )
    w = np.clip(ref, -5, 3)
    groups = {
        "base": [v, o],
        "diversity": [v, o, residuals * w, residuals * np.tanh(w + 1), abs(residuals)],
        "families": [
            v,
            o,
            spread * w,
            spread * w * w,
            abs(spread),
            spread * abs(spread),
        ],
        "compact": [v, tree, net, o[:, [3, 7, 11]], o[:, 8:11], o[:, 12:]],
        "salary": [v, o[:, 8:11], o[:, 14:]],
        "ranks": [v, o, d["normal"] - d["normal"].mean(axis=1, keepdims=True)],
        "scale": [v, o, (v - ref) * abs(v - ref), o[:, 8:11] * spread],
        "native": [v, o, d["hybrid"][:, [0, 1, 2, 3, 5, 6]]],
        "shift": [v, o, spread * o[:, 8:11], spread * o[:, 14:17], o[:, 8:11] * w],
    }
    return np.column_stack(groups[kind])


def screen():
    y, d, o = inputs()
    rows = []
    for mode in [
        "base",
        "diversity",
        "families",
        "compact",
        "salary",
        "ranks",
        "scale",
        "native",
        "shift",
    ]:
        x = fuse(d, o, mode)
        results = []
        cs = [0.005, 0.05, 0.5]
        for seed in [42, 1986, 781]:
            p = fast(x, y, splits(y, seed), d["aligned"].mean(1), cs)
            results.append([roc_auc_score(y, col) for col in p.T])
        print(mode, np.mean(results, axis=0), flush=True)
        for c, s in zip(cs, np.transpose(results)):
            rows.append([mode, c, *s, np.mean(s)])
        pd.DataFrame(
            rows, columns="mode C seed42 seed1986 seed781 mean".split()
        ).to_csv("fusion_screen.csv", index=False)


if __name__ == "__main__":
    screen()
