"""Mix the validated staircase model with the fixed tree baseline."""

from models import ROOT, CACHE, load, np, pd, roc_auc_score


def export():
    _, y, _, sample = load(ROOT / "data")
    seen = np.zeros(len(y), dtype=int)
    trees = np.zeros(len(y))
    pred = np.zeros(len(y))
    test = np.zeros(len(sample))
    for i in range(5):
        outputs = [np.load(CACHE / f"{k}{i}.npz") for k in ("X", "C", "L", "refined0.2_")]
        idx = outputs[0]["idx"]
        assert all(np.array_equal(idx, r["idx"]) for r in outputs)
        seen[idx] += 1
        trees[idx] = sum(
            w * r["valid"].astype(float) for w, r in zip([0.4, 0.4, 0.2], outputs)
        )
        pred[idx] = 0.75 * trees[idx] + 0.25 * outputs[3]["valid"]
        test += (
            sum(
                w * r["test"].astype(float)
                for w, r in zip([0.30, 0.30, 0.15, 0.25], outputs)
            )
            / 5
        )
    assert (seen == 1).all()
    print("Pooled AUC", roc_auc_score(y, trees), roc_auc_score(y, pred))
    sample["attrition"] = test
    path = ROOT / "submission_staircase.csv"
    sample.to_csv(path)
    out = pd.read_csv(path)
    assert out.columns.tolist() == ["id", "attrition"]
    assert out.id.is_unique and pd.Index(out.id).equals(sample.index)
    assert out.attrition.between(0, 1).all() and out.attrition.nunique() > 1
    print(len(out), out.attrition.mean())


if __name__ == "__main__":
    export()
