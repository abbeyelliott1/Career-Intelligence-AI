
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import re

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data/processed"
RAW_ONET = PROJECT_ROOT / "data/raw/onet"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

GROWTH_COL = "Employment Percent Change, 2025-2035"
RANDOM_STATE = 42

# --------------------------------------------------
# 2. LOAD AND PREPARE CAREER DATA
# --------------------------------------------------

career = pd.read_csv(DATA_DIR / "career_dataset.csv")

career[GROWTH_COL] = pd.to_numeric(
    career[GROWTH_COL], errors="coerce"
)

career["Growth Category"] = pd.cut(
    career[GROWTH_COL],
    bins=[-float("inf"), 0, 5, float("inf")],
    labels=["Declining", "Slow growth", "Fast growth"],
    right=False,
)

# --------------------------------------------------
# 3. LOAD O*NET FEATURE GROUPS
# --------------------------------------------------

def clean_onet_code(value):
    if pd.isna(value):
        return None

    match = re.search(r"(\d{2}-\d{4})", str(value))
    return match.group(1) if match else None


def load_onet_features(filename, domain):
    df = pd.read_csv(
        RAW_ONET / filename,
        encoding="utf-8-sig",
    )

    df["SOC Code"] = df["O*NET-SOC Code"].apply(
        clean_onet_code
    )

    df["Data Value"] = pd.to_numeric(
        df["Data Value"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "SOC Code",
            "Element Name",
            "Scale Name",
            "Data Value",
        ]
    )

    df["Feature"] = (
        domain
        + "__"
        + df["Element Name"].astype(str)
        + "__"
        + df["Scale Name"].astype(str)
    )

    df = df.groupby(
        ["SOC Code", "Feature"],
        as_index=False,
    )["Data Value"].mean()

    return df.pivot(
        index="SOC Code",
        columns="Feature",
        values="Data Value",
    )


feature_tables = [
    load_onet_features("essential_skills.csv", "Skill"),
    load_onet_features("abilities.csv", "Ability"),
    load_onet_features("knowledge.csv", "Knowledge"),
]

features = pd.concat(
    feature_tables,
    axis=1,
    join="outer",
).reset_index()

features.columns.name = None

# Merge features with the target dataset.
dataset = career[
    ["SOC Code", "Title", GROWTH_COL, "Growth Category"]
].merge(
    features,
    on="SOC Code",
    how="inner",
)

dataset = dataset.dropna(
    subset=["Growth Category"]
).reset_index(drop=True)

# Identify each feature domain by its prefix.
skill_columns = [
    c for c in features.columns
    if c.startswith("Skill__")
]

ability_columns = [
    c for c in features.columns
    if c.startswith("Ability__")
]

knowledge_columns = [
    c for c in features.columns
    if c.startswith("Knowledge__")
]

feature_groups = {
    "Skills only": skill_columns,
    "Abilities only": ability_columns,
    "Knowledge only": knowledge_columns,
    "Skills + abilities": skill_columns + ability_columns,
    "Skills + knowledge": skill_columns + knowledge_columns,
    "Abilities + knowledge": ability_columns + knowledge_columns,
    "All feature groups": (
        skill_columns + ability_columns + knowledge_columns
    ),
}

print("=== DATASET SUMMARY ===")
print("Modeling rows:", len(dataset))
print("Skill features:", len(skill_columns))
print("Ability features:", len(ability_columns))
print("Knowledge features:", len(knowledge_columns))
print("Total features:", len(
    skill_columns + ability_columns + knowledge_columns
))
print("\nTarget distribution:")
print(dataset["Growth Category"].value_counts())

# --------------------------------------------------
# 4. CREATE ONE SHARED TRAIN/TEST SPLIT
# --------------------------------------------------

y = dataset["Growth Category"].astype(str)

train_idx, test_idx = train_test_split(
    dataset.index,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

y_train = y.loc[train_idx]
y_test = y.loc[test_idx]

# --------------------------------------------------
# 5. DEFINE THE RANDOM FOREST
# --------------------------------------------------

def make_model():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])


# --------------------------------------------------
# 6. TRAIN AND EVALUATE EACH FEATURE GROUP
# --------------------------------------------------

results = []
all_importances = []

# Include the majority-class baseline for comparison.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(
    dataset.loc[train_idx, skill_columns],
    y_train,
)

baseline_predictions = baseline.predict(
    dataset.loc[test_idx, skill_columns]
)

results.append({
    "Feature Group": "Majority-class baseline",
    "Feature Count": 0,
    "Accuracy": accuracy_score(
        y_test, baseline_predictions
    ),
    "Balanced Accuracy": balanced_accuracy_score(
        y_test, baseline_predictions
    ),
    "Macro F1": f1_score(
        y_test, baseline_predictions, average="macro"
    ),
})

for group_name, columns in feature_groups.items():
    if not columns:
        print(f"Skipping {group_name}: no features found.")
        continue

    X_train = dataset.loc[train_idx, columns]
    X_test = dataset.loc[test_idx, columns]

    model = make_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    results.append({
        "Feature Group": group_name,
        "Feature Count": len(columns),
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
    })

    # Save feature importance for later investigation.
    forest = model.named_steps["random_forest"]

    for feature, importance in zip(
        columns, forest.feature_importances_
    ):
        all_importances.append({
            "Feature Group": group_name,
            "Feature": feature,
            "Importance": importance,
        })

    print(
        f"{group_name}: "
        f"Accuracy={accuracy:.3f}, "
        f"Balanced Accuracy={balanced_accuracy:.3f}, "
        f"Macro F1={macro_f1:.3f}, "
        f"Features={len(columns)}"
    )

# --------------------------------------------------
# 7. SAVE AND DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    "Macro F1",
    ascending=False,
)

results_path = MODEL_DIR / "feature_group_comparison.csv"
results_df.to_csv(results_path, index=False)

importance_df = pd.DataFrame(all_importances)

importance_path = MODEL_DIR / "feature_group_importance.csv"
importance_df.to_csv(importance_path, index=False)

print("\n=== FEATURE GROUP COMPARISON ===")
print(results_df.to_string(index=False))

print("\nSaved comparison to:")
print(results_path.resolve())

print("\nSaved feature importances to:")
print(importance_path.resolve())
