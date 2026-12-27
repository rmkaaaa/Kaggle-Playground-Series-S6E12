import hashlib
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
for line in (root / "checksums.sha256").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    with (root / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Input differs: {name}")
sample = pd.read_csv(root / "data/sample_submission.csv")
out = pd.read_csv(root / "submission.csv")
assert sample.columns.equals(out.columns)
assert sample.id.equals(out.id) and out.id.is_unique
assert out.attrition.between(0, 1).all()
assert out.attrition.nunique() > 1
print("Verified", len(out), "rows")
