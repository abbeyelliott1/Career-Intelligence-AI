import hashlib
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd


ROOT = PROJECT_ROOT

DATA = (
    ROOT / "data" / "processed"
    / "occupation_intelligence"
)

OUTPUT = ROOT / "data" / "processed"

KEY = "ONET_SOC_Code"


# --------------------------------------------------
# 1. TEXT UTILITIES
# --------------------------------------------------

def clean_text(series):

    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def text_identifier(value):

    normalized = str(value).strip().casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:20]


def join_unique(values):

    values = {
        str(value).strip()
        for value in values
        if pd.notna(value) and str(value).strip()
    }

    return "; ".join(sorted(values))


# --------------------------------------------------
# 2. BUILD COMPETENCY CONCEPTS
# --------------------------------------------------

def build_competencies():

    skills = pd.read_csv(
        DATA / "occupation_skill_requirements.csv",
        dtype={KEY: str, "Element ID": str}
    )

    activities = pd.read_csv(
        DATA / "occupation_work_activities.csv",
        dtype={KEY: str, "Element ID": str}
    )

    combined = pd.concat(
        [skills, activities],
        ignore_index=True
    )

    combined["Label"] = clean_text(
        combined["Element Name"]
    )

    combined["Feature_Type"] = clean_text(
        combined["Feature Type"]
    ).str.lower()

    combined["Source_ID"] = clean_text(
        combined["Element ID"]
    )

    combined[KEY] = clean_text(combined[KEY])

    combined = combined[
        combined["Label"].ne("")
        & combined["Source_ID"].ne("")
        & combined["Feature_Type"].ne("")
        & combined[KEY].ne("")
    ].copy()

    combined["Concept_ID"] = (
        "competency:"
        + combined["Feature_Type"]
        + ":"
        + combined["Source_ID"]
    )

    combined["Concept_Type"] = "competency"
    combined["Context"] = ""

    return combined[
        [
            "Concept_ID",
            "Concept_Type",
            "Feature_Type",
            "Label",
            "Context",
            KEY
        ]
    ]


# --------------------------------------------------
# 3. BUILD TECHNOLOGY CONCEPTS
# --------------------------------------------------

def build_technologies():

    technologies = pd.read_csv(
        DATA / "occupation_technology.csv",
        dtype={KEY: str}
    )

    technologies["Label"] = clean_text(
        technologies["Workplace Example"]
    )

    technologies["Context"] = clean_text(
        technologies["Element Name"]
    )

    technologies[KEY] = clean_text(
        technologies[KEY]
    )

    technologies = technologies[
        technologies["Label"].ne("")
        & technologies[KEY].ne("")
    ].copy()

    technologies["Concept_ID"] = (
        "technology:"
        + technologies["Label"].apply(
            text_identifier
        )
    )

    technologies["Concept_Type"] = "technology"
    technologies["Feature_Type"] = "technology"

    return technologies[
        [
            "Concept_ID",
            "Concept_Type",
            "Feature_Type",
            "Label",
            "Context",
            KEY
        ]
    ]


# --------------------------------------------------
# 4. BUILD OCCUPATIONAL TASK CONCEPTS
# --------------------------------------------------

def build_tasks():

    tasks = pd.read_csv(
        DATA / "occupation_tasks.csv",
        dtype={KEY: str, "Task ID": str}
    )

    tasks["Label"] = clean_text(
        tasks["Task"]
    )

    tasks["Source_ID"] = clean_text(
        tasks["Task ID"]
    )

    tasks[KEY] = clean_text(tasks[KEY])

    tasks = tasks[
        tasks["Label"].ne("")
        & tasks["Source_ID"].ne("")
        & tasks[KEY].ne("")
    ].copy()

    tasks["Concept_ID"] = (
        "task:"
        + tasks["Source_ID"]
        + ":"
        + tasks["Label"].apply(text_identifier)
    )

    tasks["Concept_Type"] = "task"

    tasks["Feature_Type"] = clean_text(
        tasks["Task Type"]
    ).str.lower()

    tasks["Context"] = ""

    return tasks[
        [
            "Concept_ID",
            "Concept_Type",
            "Feature_Type",
            "Label",
            "Context",
            KEY
        ]
    ]


# --------------------------------------------------
# 5. BUILD UNIFIED CATALOG
# --------------------------------------------------

def build_catalog():

    competencies = build_competencies()
    technologies = build_technologies()
    tasks = build_tasks()

    combined = pd.concat(
        [
            competencies,
            technologies,
            tasks
        ],
        ignore_index=True
    )

    combined = combined.sort_values(
        ["Concept_ID", "Label", "Context"]
    )

    # Build relationships between concepts and occupations
    mapping = combined[
        ["Concept_ID", KEY]
    ].drop_duplicates()

    # Create one record per standardized concept
    catalog = (
        combined.groupby(
            "Concept_ID",
            as_index=False
        )
        .agg(
            Concept_Type=("Concept_Type", "first"),
            Feature_Type=("Feature_Type", join_unique),
            Label=("Label", "first"),
            Context=("Context", join_unique)
        )
    )

    occupation_counts = (
        mapping.groupby("Concept_ID")[KEY]
        .nunique()
        .reset_index(name="Occupation_Count")
    )

    catalog = catalog.merge(
        occupation_counts,
        on="Concept_ID",
        how="left",
        validate="one_to_one"
    )

    # Text used by our future NLP normalization model
    catalog["Search_Text"] = (
        catalog["Label"]
        + catalog["Context"].apply(
            lambda value: (
                f". Category: {value}"
                if value else ""
            )
        )
    )

    # Validate dataset integrity
    assert catalog["Concept_ID"].is_unique

    assert mapping["Concept_ID"].isin(
        catalog["Concept_ID"]
    ).all()

    assert not mapping.duplicated(
        ["Concept_ID", KEY]
    ).any()

    # Save results
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    catalog_path = OUTPUT / "skill_concept_catalog.csv"

    mapping_path = (
        OUTPUT / "occupation_concept_mapping.csv"
    )

    catalog.to_csv(
        catalog_path,
        index=False
    )

    mapping.to_csv(
        mapping_path,
        index=False
    )

    print("\n--- CONCEPT CATALOG COMPLETE ---")
    print(f"Unique concepts: {len(catalog):,}")
    print(f"Occupation-concept relationships: {len(mapping):,}")

    print("\n--- CONCEPT TYPE DISTRIBUTION ---")
    print(catalog["Concept_Type"].value_counts())

    print("\n--- COMPETENCY TYPE DISTRIBUTION ---")
    print(
        catalog[
            catalog["Concept_Type"].eq("competency")
        ]["Feature_Type"].value_counts()
    )

    print("\nSaved catalog:", catalog_path)
    print("Saved mapping:", mapping_path)

    return catalog, mapping


if __name__ == "__main__":
    build_catalog()