from pathlib import Path

import pandas as pd


def load(root=Path("data")):
    train, test, sample = [
        pd.read_csv(root / f"{name}.csv", index_col="id")
        for name in ("train", "test", "sample_submission")
    ]
    for frame in (train, test, sample):
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Invalid employee IDs")
    if (
        not test.index.equals(sample.index)
        or not train.index.intersection(test.index).empty
    ):
        raise ValueError("Check employee ID alignment")
    y = train.pop("attrition").map({"Yes": 1, "No": 0})
    if y.isna().any() or not train.columns.equals(test.columns):
        raise ValueError("Unexpected labels or feature columns")
    return train, y, test, sample


if __name__ == "__main__":
    x, y, test, _ = load()
    print(x.shape, test.shape, y.mean())
