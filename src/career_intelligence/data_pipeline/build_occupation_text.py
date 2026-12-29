from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

ROOT = PROJECT_ROOT

DATA = ROOT / "data" / "processed" / "occupation_intelligence"
OUTPUT = ROOT / "data" / "processed" / "occupation_profiles.csv"

KEY = "ONET_SOC_Code"


def load_data(filename):
    return pd.read_csv(
        DATA / filename,
        dtype={KEY: str, "SOC_Code": str}
    )


def join_unique(values, limit=None):
    """Clean, deduplicate, and combine text values."""
    items = (
        values.dropna()
        .astype(str)
        .str.strip()
    )

    items = items[items != ""]
    items = items.drop_duplicates()

    if limit is not None:
        items = items.head(limit)

    return "; ".join(items)


def aggregate_text(df, column, output_name, limit=None):
    """Aggregate multiple records into one row per occupation."""
    return (
        df.groupby(KEY)[column]
        .apply(lambda values: join_unique(values, limit))
        .reset_index(name=output_name)
    )


def build_profiles():

    # 1. Load source datasets
    catalog = load_data("occupation_catalog.csv")
    aliases = load_data("occupation_aliases.csv")
    skills = load_data("occupation_skill_requirements.csv")
    tasks = load_data("occupation_tasks.csv")
    technology = load_data("occupation_technology.csv")
    activities = load_data("occupation_work_activities.csv")
    education = load_data("occupation_education_distribution.csv")

    # Validate the occupation catalog
    if catalog[KEY].isna().any():
        raise ValueError("Missing occupation identifiers.")

    if catalog[KEY].duplicated().any():
        raise ValueError("Duplicate occupation identifiers.")

    # 2. Alternative job titles
    alias_summary = aggregate_text(
        aliases,
        "Job Title",
        "Alternative_Titles",
        limit=20
    )

    # 3. Occupational skills, abilities, and knowledge
    skills["Importance"] = pd.to_numeric(
        skills["Importance"],
        errors="coerce"
    )

    skills = skills.dropna(subset=["Importance"])

    skills = skills.sort_values(
        [KEY, "Feature Type", "Importance"],
        ascending=[True, True, False]
    )

    # Preserve representation across different feature types
    top_skills = (
        skills.groupby([KEY, "Feature Type"])
        .head(6)
    )

    skill_summary = aggregate_text(
        top_skills,
        "Element Name",
        "Key_Competencies"
    )

    # 4. Occupational tasks
    # Prioritize core tasks over supplemental tasks
    tasks["Core_Priority"] = (
        tasks["Task Type"].eq("Core").astype(int)
    )

    tasks = tasks.sort_values(
        [KEY, "Core_Priority", "Task ID"],
        ascending=[True, False, True]
    )

    task_summary = aggregate_text(
        tasks,
        "Task",
        "Key_Tasks",
        limit=8
    )

    # 5. Associated technologies
    technology["Technology_Priority"] = (
        technology["In Demand"].eq("Y").astype(int) * 2
        + technology["Hot Technology"].eq("Y").astype(int)
    )

    technology = technology.sort_values(
        [KEY, "Technology_Priority"],
        ascending=[True, False]
    )

    technology_summary = aggregate_text(
        technology,
        "Workplace Example",
        "Key_Technologies",
        limit=15
    )

    # 6. Work activities
    activities["Importance"] = pd.to_numeric(
        activities["Importance"],
        errors="coerce"
    )

    activities = activities.dropna(subset=["Importance"])

    activities = activities.sort_values(
        [KEY, "Importance"],
        ascending=[True, False]
    )

    activity_summary = aggregate_text(
        activities,
        "Element Name",
        "Key_Work_Activities",
        limit=8
    )

    # 7. Most commonly reported education requirement
    education = education[
        education["Scale ID"].eq("RL")
    ].copy()

    education["Data Value"] = pd.to_numeric(
        education["Data Value"],
        errors="coerce"
    )

    education = education.dropna(subset=["Data Value"])

    education_summary = (
        education.sort_values(
            [KEY, "Data Value"],
            ascending=[True, False]
        )
        .drop_duplicates(KEY)
        [[KEY, "Category Description", "Data Value"]]
        .rename(columns={
            "Category Description": "Typical_Education",
            "Data Value": "Education_Response_Percentage"
        })
    )

    # 8. Merge occupational attributes
    profiles = catalog.copy()

    summaries = [
        alias_summary,
        skill_summary,
        task_summary,
        technology_summary,
        activity_summary,
        education_summary
    ]

    for summary in summaries:
        profiles = profiles.merge(
            summary,
            on=KEY,
            how="left",
            validate="one_to_one"
        )

    text_columns = [
        "Title",
        "Description",
        "Alternative_Titles",
        "Key_Competencies",
        "Key_Tasks",
        "Key_Technologies",
        "Key_Work_Activities",
        "Typical_Education"
    ]

    profiles[text_columns] = (
        profiles[text_columns].fillna("")
    )

    # 9. Create consolidated occupational text
    profiles["Occupation_Text"] = (
        "Occupation: " + profiles["Title"]
        + "\nDescription: " + profiles["Description"]
        + "\nAlternative titles: " + profiles["Alternative_Titles"]
        + "\nCompetencies: " + profiles["Key_Competencies"]
        + "\nTasks: " + profiles["Key_Tasks"]
        + "\nTechnologies: " + profiles["Key_Technologies"]
        + "\nWork activities: " + profiles["Key_Work_Activities"]
    )

    # 10. Validate the final dataset
    assert len(profiles) == len(catalog)
    assert profiles[KEY].is_unique

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(OUTPUT, index=False)

    print(f"Occupations: {len(profiles):,}")
    print(f"Columns: {profiles.shape[1]}")
    print(f"Saved to: {OUTPUT}")

    print("\n--- Data Coverage ---")

    for column in text_columns:
        coverage = profiles[column].ne("").mean()
        print(f"{column}: {coverage:.1%}")

    return profiles


if __name__ == "__main__":
    build_profiles()