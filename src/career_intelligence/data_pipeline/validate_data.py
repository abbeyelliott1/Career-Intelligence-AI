from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

DATA_DIR = PROJECT_ROOT / "data/processed"

career = pd.read_csv(DATA_DIR / "career_dataset.csv")
projections = pd.read_csv(
    DATA_DIR / "employment_projections.csv"
)
skills = pd.read_csv(DATA_DIR / "skills.csv")
education = pd.read_csv(DATA_DIR / "education.csv")

print("\n=== 1. DATASET OVERVIEW ===")
print("Career dataset shape:", career.shape)
print("Unique SOC codes:", career["SOC Code"].nunique())

print("\n=== 2. MISSING VALUES ===")
important_columns = [
    "Title",
    "Description",
    "Employment Percent Change, 2025-2035",
    "Median Annual Wage 2025",
    "Occupational Openings, 2025-2035 Annual Average"
]

for column in important_columns:
    if column in career.columns:
        print(
            f"{column}: "
            f"{career[column].isna().sum():,} missing "
            f"({career[column].isna().mean():.1%})"
        )

print("\n=== 3. EMPLOYMENT GROWTH ===")
growth_col = "Employment Percent Change, 2025-2035"
growth = pd.to_numeric(career[growth_col], errors="coerce")

print(growth.describe())
print("Missing growth targets:", growth.isna().sum())

print("\n=== 4. PROPOSED TARGET DISTRIBUTION ===")
# Temporary thresholds for exploration only.
# We'll review the distribution before finalizing these.
growth_category = pd.cut(
    growth,
    bins=[-float("inf"), 0, 5, float("inf")],
    labels=["Declining", "Slow growth", "Fast growth"],
    right=False
)

print(growth_category.value_counts(dropna=False))

print("\n=== 5. JOINED VS UNMATCHED OCCUPATIONS ===")
matched = career[
    career["Employment Percent Change, 2025-2035"].notna()
]
unmatched = career[
    career["Employment Percent Change, 2025-2035"].isna()
]

print("Matched:", len(matched))
print("Unmatched:", len(unmatched))

print("\nUnmatched examples:")
print(unmatched[["SOC Code", "Title"]].head(20).to_string(index=False))

print("\n=== 6. SKILL DATA ===")
print("Rows:", len(skills))
print("Unique SOC codes:", skills["SOC Code"].nunique())
print("Unique skill names:", skills["Element Name"].nunique())
print("\nScale types:")
print(skills["Scale Name"].value_counts(dropna=False))

print("\n=== 7. EDUCATION DATA ===")
print("Rows:", len(education))
print("Unique SOC codes:", education["SOC Code"].nunique())
print("\nEducation categories:")
print(
    education["Category"].value_counts(dropna=False).head(15)
)

print("\n=== 8. DUPLICATE CHECKS ===")
print(
    "Duplicate career SOC codes:",
    career["SOC Code"].duplicated().sum()
)

print(
    "Duplicate projection SOC codes:",
    projections["SOC Code"].duplicated().sum()
)
