
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

DATA_DIR = PROJECT_ROOT / "data/processed"

files = [
    "occupations.csv",
    "skills.csv",
    "education.csv",
    "career_dataset.csv",
]

for filename in files:
    path = DATA_DIR / filename

    print(f"\n{'=' * 60}")
    print(filename)
    print("=" * 60)

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:")
    print(df.columns.tolist())
    print("\nSample rows:")
    print(df.head(3).to_string(index=False))
    print("\nMissing values by column:")
    print(df.isna().sum().to_string())
