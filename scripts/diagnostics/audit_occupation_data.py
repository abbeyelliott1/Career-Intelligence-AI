
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT
DATA = ROOT / "data" / "processed" / "occupation_intelligence"

catalog = pd.read_csv(DATA / "occupation_catalog.csv")
requirements = pd.read_csv(DATA / "occupation_skill_requirements.csv")
education = pd.read_csv(DATA / "occupation_education_distribution.csv")
software = pd.read_csv(DATA / "occupation_technology.csv")

print("\n--- Requirements by feature type ---")
print(
    requirements.groupby("Feature Type").agg(
        rows=("ONET_SOC_Code", "size"),
        occupations=("ONET_SOC_Code", "nunique"),
        missing_importance=("Importance", lambda s: s.isna().sum()),
        missing_level=("Level", lambda s: s.isna().sum()),
    ).to_string()
)

print("\n--- Occupations without job zones ---")
print(
    catalog.loc[catalog["Job Zone"].isna(),
                ["ONET_SOC_Code", "Title"]].head(15).to_string(index=False)
)

print("\n--- Education rows without category descriptions ---")
print(
    education.loc[
        education["Category Description"].isna()
    ].groupby(["Element ID", "Scale ID"]).size()
     .sort_values(ascending=False)
     .head(15)
     .to_string()
)

print("\n--- Software data coverage ---")
print(f"Rows: {len(software):,}")
print(f"Occupations: {software['ONET_SOC_Code'].nunique():,}")
print(
    "In-demand flag values:",
    software["In Demand"].value_counts(dropna=False).to_dict()
)
print(
    "Hot technology flag values:",
    software["Hot Technology"].value_counts(dropna=False).to_dict()
)

print("\n--- Duplicate occupation catalog codes ---")
print(
    catalog["ONET_SOC_Code"].duplicated().sum()
)

education_raw = pd.read_csv(ROOT / "data" / "raw" / "onet" / "education.csv")
education_categories = pd.read_csv(
    ROOT / "data" / "raw" / "onet" / "education_categories.csv"
)

print("\n--- Education source values for 2.D.4.a ---")
print(
    education_raw.loc[
        education_raw["Element ID"].eq("2.D.4.a"),
        ["Element ID", "Element Name", "Scale ID", "Scale Name", "Category"]
    ]
    .drop_duplicates()
    .head(25)
    .to_string(index=False)
)

print("\n--- Matching category definitions ---")
print(
    education_categories.loc[
        education_categories["Element ID"].eq("2.D.4.a")
    ]
    .to_string(index=False)
)
