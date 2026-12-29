
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT
INPUT_FILE = ROOT / "data" / "processed" / "job_postings.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "relevant_job_postings.csv"

df = pd.read_csv(INPUT_FILE).fillna("")

print("\n--- Dataset overview ---")
print(f"Total postings: {len(df):,}")
print(f"Employers: {df['company'].nunique():,}")
print(f"Missing titles: {df['title'].eq('').sum():,}")
print(f"Empty descriptions: {df['description_text'].eq('').sum():,}")
print(
    "Descriptions under 200 characters:",
    (df["description_text"].str.len() < 200).sum()
)

print("\n--- Postings by employer ---")
print(df["company"].value_counts().to_string())

print("\n--- Most common job titles ---")
print(df["title"].value_counts().head(40).to_string())

# Broad initial screen; this is a candidate filter, not a final classifier.
patterns = {
    "data_engineering": (
        r"\bdata engineer\b|\banalytics engineer\b|"
        r"\bdata platform engineer\b|\betl developer\b"
    ),
    "data_science_ml": (
        r"\bdata scientist\b|\bmachine learning\b|\bml engineer\b|"
        r"\bai engineer\b|\bapplied scientist\b|\bresearch scientist\b"
    ),
    "analytics_bi": (
        r"\bdata analyst\b|\bbusiness intelligence\b|\banalytics\b|"
        r"\bbi analyst\b|\bdecision scientist\b"
    ),
}

title = df["title"].str.lower()
matched = pd.Series(False, index=df.index)

for family, pattern in patterns.items():
    mask = title.str.contains(pattern, regex=True, na=False)
    df.loc[mask, "candidate_family"] = family
    matched |= mask
    print(f"\n{family}: {mask.sum():,} title matches")

relevant = df.loc[matched].copy()

# Exclude empty descriptions from the extraction-ready dataset,
# but retain all postings in the original dataset.
ready = relevant.loc[
    relevant["description_text"].str.strip().ne("")
].copy()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
ready.to_csv(OUTPUT_FILE, index=False)

print("\n--- Candidate dataset ---")
print(f"Matching titles: {len(relevant):,}")
print(f"With usable descriptions: {len(ready):,}")
print(f"Saved to: {OUTPUT_FILE}")

print("\n--- Candidate postings by employer ---")
if len(ready):
    print(ready["company"].value_counts().to_string())

print("\n--- Possible duplicate posting URLs ---")
urls = df["posting_url"].loc[df["posting_url"].ne("")]
print(f"Repeated URLs: {urls.duplicated().sum():,}")
