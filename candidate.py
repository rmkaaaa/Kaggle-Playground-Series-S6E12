"""Write the best nonzero neural blend on the full probability grid."""

from neural_blend import ROOT, OUT, read, labels, load, np, pd


def candidate():
    table = pd.read_csv(OUT / "probability_grid.csv")
    neural = table[labels[3:]].sum(axis=1) > 0
    top = table.loc[neural].nlargest(1, "mean_auc").iloc[0]
    weights = top[labels].to_numpy(dtype=float)
    _, _, _, sample = load(ROOT / "data")
    sample["attrition"] = np.mean([read(i)[2] @ weights for i in range(5)], axis=0)
    assert sample.attrition.between(0, 1).all()
    sample.to_csv(ROOT / "submission_mlp.csv", index=True)
    saved = pd.read_csv(ROOT / "submission_mlp.csv")
    assert saved.columns.equals(sample.reset_index().columns)
    assert saved.id.is_unique and pd.Index(saved.id).equals(sample.index)
    print(top.to_string())


if __name__ == "__main__":
    candidate()
