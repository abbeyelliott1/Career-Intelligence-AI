
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

root = PROJECT_ROOT / "data/raw/onet"

for path in sorted(root.iterdir()):
    if path.suffix.lower() not in {".csv", ".xlsx", ".txt"}:
        continue

    try:
        if path.suffix.lower() == ".xlsx":
            df = pd.read_excel(path, nrows=5)
        else:
            # Inspect the likely delimiter without loading the whole dataset.
            df = pd.read_csv(path, sep=None, engine="python", nrows=5)

        print(f"\n{'=' * 70}")
        print(f"FILE: {path.name}")
        print("COLUMNS:", df.columns.tolist())
        print(df.head(2).to_string(index=False))

    except Exception as exc:
        print(f"\nFILE: {path.name}")
        print(f"Could not inspect automatically: {exc}")
