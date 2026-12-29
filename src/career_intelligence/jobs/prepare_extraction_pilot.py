
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT

INPUT_FILE = ROOT / "data" / "processed" / "broad_candidate_postings.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "extraction_pilot_50.csv"

SAMPLE_SIZE = 50
RANDOM_SEED = 42


def main():
    df = pd.read_csv(INPUT_FILE).fillna("")

    # Keep postings that have both a title and a usable description.
    df = df.loc[
        df["title"].str.strip().ne("")
        & df["description_text"].str.strip().ne("")
    ].copy()

    # Avoid duplicate records in the pilot.
    df = df.drop_duplicates(
        subset=["source", "board_token", "source_job_id"]
    )

    if len(df) < SAMPLE_SIZE:
        raise ValueError(
            f"Need {SAMPLE_SIZE} postings, but only found {len(df)}."
        )

    # First, select up to five postings from each employer.
    selected_parts = []

    for _, group in df.groupby("company", sort=True):
        n = min(5, len(group))
        selected_parts.append(
            group.sample(n=n, random_state=RANDOM_SEED)
        )

    selected = pd.concat(selected_parts).drop_duplicates()

    # Fill any remaining slots from the postings not yet selected.
    if len(selected) < SAMPLE_SIZE:
        remaining = df.drop(index=selected.index)
        extra = remaining.sample(
            n=SAMPLE_SIZE - len(selected),
            random_state=RANDOM_SEED,
        )
        selected = pd.concat([selected, extra])

    # Shuffle the final sample so it isn't grouped by employer.
    selected = selected.sample(
        frac=1,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    selected.to_csv(OUTPUT_FILE, index=False)

    print("\n--- Extraction pilot prepared ---")
    print(f"Rows selected: {len(selected)}")
    print(f"Employers represented: {selected['company'].nunique()}")

    print("\n--- Postings per employer ---")
    print(selected["company"].value_counts().to_string())

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
