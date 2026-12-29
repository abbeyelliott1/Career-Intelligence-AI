
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT
RAW = ROOT / "data" / "raw" / "onet"
OUT = ROOT / "data" / "processed" / "occupation_intelligence"
OUT.mkdir(parents=True, exist_ok=True)

CODE = "O*NET-SOC Code"


def load(name):
    path = RAW / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing expected file: {path}")
    return pd.read_csv(path, low_memory=False)


def normalize(df):
    df = df.copy()
    df["ONET_SOC_Code"] = df[CODE].astype("string").str.strip()
    # Base six-digit SOC code, retained separately from the O*NET code.
    df["SOC_Code"] = df["ONET_SOC_Code"].str.split(".").str[0]
    return df


def save(df, name):
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {path.relative_to(ROOT)}: {len(df):,} rows")


# 1. Canonical occupation catalog
occupations = normalize(load("occupation_data"))

zones = normalize(load("job_zones"))
zones = zones[["ONET_SOC_Code", "Job Zone"]].drop_duplicates(
    subset=["ONET_SOC_Code"]
)

catalog = occupations[
    ["ONET_SOC_Code", "SOC_Code", "Title", "Description"]
].drop_duplicates(subset=["ONET_SOC_Code"])

catalog = catalog.merge(zones, on="ONET_SOC_Code", how="left")
save(catalog, "occupation_catalog")


# 2. Unified quantitative occupational requirements
requirement_files = {
    "essential_skills": "skill",
    "transferable_skills": "transferable_skill",
    "abilities": "ability",
    "knowledge": "knowledge",
    "work_activities": "work_activity",
}

all_requirements = []

for filename, feature_type in requirement_files.items():
    df = normalize(load(filename))

    df = df[df["Scale ID"].isin(["IM", "LV"])].copy()
    df["Data Value"] = pd.to_numeric(df["Data Value"], errors="coerce")

    keys = ["ONET_SOC_Code", "Element ID", "Element Name"]
    wide = df.pivot_table(
        index=keys,
        columns="Scale ID",
        values="Data Value",
        aggfunc="first"
    ).reset_index()

    wide = wide.rename(columns={
        "IM": "Importance",
        "LV": "Level"
    })
    wide["Feature Type"] = feature_type

    all_requirements.append(wide)

requirements = pd.concat(all_requirements, ignore_index=True)
requirements = requirements.merge(
    catalog[["ONET_SOC_Code", "SOC_Code", "Title"]],
    on="ONET_SOC_Code",
    how="left",
    suffixes=("", "_catalog")
)
save(requirements, "occupation_skill_requirements")


# 3. Occupation-associated software and technologies
software = normalize(load("software_skills"))
software_cols = [
    "ONET_SOC_Code", "SOC_Code", "Title", "Workplace Example",
    "Element Name", "Hot Technology", "In Demand"
]
software = software[
    [c for c in software_cols if c in software.columns]
].drop_duplicates()
save(software, "occupation_technology")


# 4. Tasks
tasks = normalize(load("task_statements"))
task_cols = [
    "ONET_SOC_Code", "SOC_Code", "Title", "Task ID",
    "Task", "Task Type", "Incumbents Responding"
]
tasks = tasks[[c for c in task_cols if c in tasks.columns]]
save(tasks, "occupation_tasks")


# 5. Work activities are already included in the quantitative
# requirements table; keep a dedicated, easy-to-query copy too.
activities = requirements[
    requirements["Feature Type"] == "work_activity"
].copy()
save(activities, "occupation_work_activities")


# 6. Education distributions and category descriptions
education = normalize(load("education"))
education_cols = [
    "ONET_SOC_Code", "SOC_Code", "Title", "Element ID",
    "Element Name", "Scale ID", "Category", "Data Value"
]
education = education[
    [c for c in education_cols if c in education.columns]
]
education = education.merge(
    load("education_categories")[
        ["Element ID", "Category", "Category Description"]
    ].drop_duplicates(),
    on=["Element ID", "Category"],
    how="left"
)
save(education, "occupation_education_distribution")


# 7. Alternate job titles
titles = normalize(load("job_titles"))
title_cols = [
    "ONET_SOC_Code", "SOC_Code", "Title",
    "Job Title", "Short Title", "Source(s)"
]
titles = titles[[c for c in title_cols if c in titles.columns]]
save(titles, "occupation_aliases")


# 8. Basic integrity checks
print("\n--- Data quality summary ---")
print(f"Occupations: {catalog['ONET_SOC_Code'].nunique():,}")
print(f"Occupations with job zones: {catalog['Job Zone'].notna().sum():,}")
print(f"Requirement records: {len(requirements):,}")
print(f"Distinct O*NET codes in requirements: "
      f"{requirements['ONET_SOC_Code'].nunique():,}")
print(f"Software records: {len(software):,}")
print(f"Task records: {len(tasks):,}")
print(f"Education rows without category descriptions: "
      f"{education['Category Description'].isna().sum():,}")
