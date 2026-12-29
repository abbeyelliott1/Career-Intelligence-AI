from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import re
import pandas as pd

RAW_ONET = PROJECT_ROOT / "data/raw/onet"
RAW_BLS = PROJECT_ROOT / "data/raw/bls"
PROCESSED = PROJECT_ROOT / "data/processed"

PROCESSED.mkdir(parents=True, exist_ok=True)


def clean_onet_code(value):
    """Convert 13-2011.00 to the broader SOC code 13-2011."""
    if pd.isna(value):
        return None

    match = re.search(r"(\d{2}-\d{4})", str(value))
    return match.group(1) if match else None


def clean_bls_code(value):
    """Handle BLS codes, including Excel-style values such as ='13-2011'."""
    if pd.isna(value):
        return None

    match = re.search(r"(\d{2}-\d{4})", str(value))
    return match.group(1) if match else None


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def save_data(df, filename):
    path = PROCESSED / filename
    df.to_csv(path, index=False)
    print(f"Saved {path} | Rows: {len(df):,}")


# --------------------------------------------------
# 1. OCCUPATIONS
# --------------------------------------------------

occupations = read_csv(RAW_ONET / "occupation_data.csv")

occupations["SOC Code"] = (
    occupations["O*NET-SOC Code"].apply(clean_onet_code)
)

# Several detailed O*NET occupations can map to one broader SOC code.
# Keep one representative title and description for the initial dataset.
occupations = (
    occupations.dropna(subset=["SOC Code"])
    .sort_values("O*NET-SOC Code")
    .drop_duplicates(subset=["SOC Code"])
    [["SOC Code", "Title", "Description"]]
    .reset_index(drop=True)
)

save_data(occupations, "occupations.csv")


# --------------------------------------------------
# 2. SKILLS
# --------------------------------------------------

skills = read_csv(RAW_ONET / "essential_skills.csv")

skills["SOC Code"] = skills["O*NET-SOC Code"].apply(clean_onet_code)
skills["Data Value"] = pd.to_numeric(
    skills["Data Value"], errors="coerce"
)

# Preserve the scale: importance and level are different measures.
skills = skills.dropna(
    subset=["SOC Code", "Element Name", "Data Value"]
)

skills = (
    skills.groupby(
        ["SOC Code", "Element ID", "Element Name",
         "Scale ID", "Scale Name"],
        as_index=False
    )
    .agg(
        Data_Value=("Data Value", "mean"),
        Source_Records=("Data Value", "count")
    )
)

save_data(skills, "skills.csv")


# --------------------------------------------------
# 3. EDUCATION
# --------------------------------------------------

education = read_csv(RAW_ONET / "education.csv")

education["SOC Code"] = education["O*NET-SOC Code"].apply(
    clean_onet_code
)
education["Data Value"] = pd.to_numeric(
    education["Data Value"], errors="coerce"
)

education = education.dropna(
    subset=["SOC Code", "Data Value"]
)

education = (
    education.groupby(
        ["SOC Code", "Element ID", "Element Name",
         "Scale ID", "Scale Name", "Category"],
        as_index=False,
        dropna=False
    )
    .agg(
        Data_Value=("Data Value", "mean"),
        Source_Records=("Data Value", "count")
    )
)

save_data(education, "education.csv")


# --------------------------------------------------
# 4. EMPLOYMENT PROJECTIONS
# --------------------------------------------------

projections = read_csv(RAW_BLS / "Employment Projections.csv")

projections["SOC Code"] = projections[
    "Occupation Code"
].apply(clean_bls_code)

numeric_columns = [
    "Employment 2025",
    "Employment 2035",
    "Employment Change, 2025-2035",
    "Employment Percent Change, 2025-2035",
    "Occupational Openings, 2025-2035 Annual Average",
    "Median Annual Wage 2025"
]

for column in numeric_columns:
    projections[column] = pd.to_numeric(
        projections[column]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip(),
        errors="coerce"
    )

projections = projections.dropna(subset=["SOC Code"])

# Keep a single row per code for the initial occupation-level dataset.
# Report duplicates first so we can inspect them if needed.
duplicate_codes = projections[
    projections.duplicated("SOC Code", keep=False)
]

print(
    "\nDuplicate SOC codes in projections:",
    duplicate_codes["SOC Code"].nunique()
)

projections = projections.drop_duplicates(
    subset=["SOC Code"], keep="first"
)

save_data(projections, "employment_projections.csv")


# --------------------------------------------------
# 5. JOIN OCCUPATIONS TO EMPLOYMENT PROJECTIONS
# --------------------------------------------------

career_dataset = occupations.merge(
    projections,
    on="SOC Code",
    how="left",
    suffixes=("_ONET", "_BLS"),
    indicator=True
)

matched = (career_dataset["_merge"] == "both").sum()
unmatched = (career_dataset["_merge"] == "left_only").sum()
total = len(career_dataset)

print("\n--- JOIN QUALITY CHECK ---")
print(f"O*NET occupations: {total:,}")
print(f"Matched to BLS projections: {matched:,}")
print(f"Unmatched: {unmatched:,}")
print(f"Match rate: {matched / total:.1%}" if total else "No occupations")

career_dataset = career_dataset.drop(columns=["_merge"])

save_data(career_dataset, "career_dataset.csv")


# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------

print("\n--- PROCESSING SUMMARY ---")
print(f"Occupations: {len(occupations):,}")
print(f"Skill records: {len(skills):,}")
print(f"Education records: {len(education):,}")
print(f"Projection records: {len(projections):,}")
print(f"Output directory: {PROCESSED.resolve()}")
