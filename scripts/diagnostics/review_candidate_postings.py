
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT
FILE = ROOT / "data" / "processed" / "job_postings.csv"

df = pd.read_csv(FILE).fillna("")

# Look for technical roles that may have been missed by title-only filtering.
title = df["title"].str.lower()
description = df["description_text"].str.lower()

title_relevant = title.str.contains(
    r"\b(data|analytics|machine learning|ai|artificial intelligence|"
    r"applied scientist|decision scientist|research scientist|"
    r"mlops|data platform|data infrastructure)\b",
    regex=True,
    na=False,
)

description_relevant = description.str.contains(
    r"\b(machine learning|artificial intelligence|data pipeline|"
    r"data warehouse|feature store|model training|model deployment|"
    r"data platform|analytics platform|statistical modeling)\b",
    regex=True,
    na=False,
)

candidates = df.loc[title_relevant | description_relevant].copy()

print(f"Broader candidate pool: {len(candidates):,}")

print("\n--- Potentially relevant titles by employer ---")
print(
    candidates.groupby("company").size()
    .sort_values(ascending=False)
    .to_string()
)

print("\n--- Titles for manual review ---")
for company, group in candidates.groupby("company"):
    print(f"\n### {company}")
    for title in group["title"].drop_duplicates().head(15):
        print(f"- {title}")

output = ROOT / "data" / "processed" / "broad_candidate_postings.csv"
candidates.to_csv(output, index=False)
print(f"\nSaved: {output}")
