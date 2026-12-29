from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import re
import pandas as pd
import datetime
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA_DIR = PROJECT_ROOT / "data/processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

career = pd.read_csv(DATA_DIR / "career_dataset.csv")
skills = pd.read_csv(DATA_DIR / "skills.csv")

growth_col = "Employment Percent Change, 2025-2035"

career[growth_col] = pd.to_numeric(
    career[growth_col], errors="coerce"
)

# --------------------------------------------------
# 2. CREATE THE TARGET
# --------------------------------------------------

# Exploratory thresholds:
# Below 0% = Declining
# 0% to below 5% = Slow growth
# 5% or above = Fast growth

career["Growth Category"] = pd.cut(
    career[growth_col],
    bins=[-float("inf"), 0, 5, float("inf")],
    labels=["Declining", "Slow growth", "Fast growth"],
    right=False,
)

# --------------------------------------------------
# 3. PREPARE SKILL FEATURES
# --------------------------------------------------

# Each occupation gets one feature for each skill/scale pair.
# Example: "Active Listening__Importance"
#          "Active Listening__Level"
RAW_ONET = PROJECT_ROOT / "data/raw/onet"


def clean_onet_code(value):
    if pd.isna(value):
        return None

    match = re.search(r"(\d{2}-\d{4})", str(value))
    return match.group(1) if match else None


def load_onet_features(filename, domain):
    df = pd.read_csv(RAW_ONET / filename, encoding="utf-8-sig")

    df["SOC Code"] = df["O*NET-SOC Code"].apply(
        clean_onet_code
    )
    df["Data Value"] = pd.to_numeric(
        df["Data Value"], errors="coerce"
    )

    df = df.dropna(
        subset=["SOC Code", "Element Name", "Scale Name", "Data Value"]
    )

    # Keep importance and level as separate features.
    df["Feature"] = (
        domain + "__"
        + df["Element Name"].astype(str)
        + "__"
        + df["Scale Name"].astype(str)
    )

    # Average repeated observations for each occupation/feature.
    df = df.groupby(
        ["SOC Code", "Feature"], as_index=False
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

skill_features = pd.concat(
    feature_tables, axis=1, join="outer"
).reset_index()

skill_features.columns.name = None

print("Occupations with O*NET features:", len(skill_features))
print("Number of features:", skill_features.shape[1] - 1)
print(
    "Missing feature values:",
    int(skill_features.drop(columns=["SOC Code"]).isna().sum().sum())
)

# --------------------------------------------------
# 4. BUILD THE MODELING DATASET
# --------------------------------------------------

dataset = career[
    ["SOC Code", "Title", growth_col, "Growth Category"]
].merge(
    skill_features,
    on="SOC Code",
    how="inner",
)

dataset = dataset.dropna(subset=["Growth Category"])

feature_columns = [
    column for column in skill_features.columns
    if column != "SOC Code"
]

X = dataset[feature_columns]
y = dataset["Growth Category"].astype(str)

print("\n=== MODELING DATASET ===")
print("Rows:", len(dataset))
print("Features:", len(feature_columns))
print("\nTarget distribution:")
print(y.value_counts())

if len(dataset) < 50 or y.nunique() < 2:
    raise ValueError(
        "Not enough usable data or target classes to train the model."
    )

# --------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
    "Majority-class baseline": DummyClassifier(
        strategy="most_frequent"
    ),
    "Decision tree": DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    ),
}
# --------------------------------------------------
# 7. TRAIN, EVALUATE, AND TRACK EXPERIMENTS
# --------------------------------------------------

history_path = MODEL_DIR / "training_history.csv"

# Change this label when you change the feature engineering.
# Examples: "skills_v1", "skills_abilities_knowledge_v2"
FEATURE_SET = "skills_abilities_knowledge_v2"

run_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat(
    timespec="seconds"
)

results = []
history_rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    result = {
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
    }
    results.append(result)

    print(f"\n{'=' * 55}")
    print(name)
    print(f"{'=' * 55}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Balanced accuracy: {balanced_accuracy:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["Declining", "Slow growth", "Fast growth"],
        zero_division=0,
    ))

    history_rows.append({
        "Run Timestamp UTC": run_timestamp,
        "Feature Set": FEATURE_SET,
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Train Rows": len(X_train),
        "Test Rows": len(X_test),
        "Feature Count": len(feature_columns),
        "Random State": 42,
        "Growth Thresholds": "Declining < 0%; Slow 0-<5%; Fast >=5%",
    })

    if name == "Random forest":
        print("Confusion matrix:")
        print(confusion_matrix(
            y_test,
            predictions,
            labels=["Declining", "Slow growth", "Fast growth"],
        ))

        importance = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)

        print("\nTop 10 features:")
        print(importance.head(10).to_string(index=False))

        importance.to_csv(
            MODEL_DIR / "feature_importance.csv",
            index=False,
        )

# --------------------------------------------------
# 8. SAVE CURRENT RESULTS AND APPEND HISTORY
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    "Macro F1", ascending=False
)

# This file represents only the most recent run.
results_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False,
)

# This file preserves every run.
history_df = pd.DataFrame(history_rows)

if history_path.exists():
    all_history = pd.read_csv(history_path)

    # Recover from a CSV that was previously created without headers.
    expected_columns = history_df.columns.tolist()

    if "Macro F1" not in all_history.columns:
        if len(all_history.columns) == len(expected_columns):
            # The existing first row was incorrectly used as the header.
            all_history.columns = expected_columns
            all_history = pd.concat(
                [all_history, history_df],
                ignore_index=True,
            )
        else:
            raise ValueError(
                "The existing training history has an unexpected "
                "number of columns. Back it up before repairing it."
            )
    else:
        all_history = pd.concat(
            [all_history, history_df],
            ignore_index=True,
        )
else:
    all_history = history_df.copy()

# Save the complete history with the correct headers.
all_history.to_csv(history_path, index=False)

print("\n=== CURRENT RUN COMPARISON ===")
print(results_df.to_string(index=False))

print("\n=== EXPERIMENT HISTORY ===")
print(f"Saved this run to: {history_path.resolve()}")
print(f"Models recorded this run: {len(history_rows)}")
print(f"Total experiment records: {len(all_history)}")

all_history["Macro F1"] = pd.to_numeric(
    all_history["Macro F1"], errors="coerce"
)

print("\nBest historical runs by Macro F1:")
print(
    all_history
    .dropna(subset=["Macro F1"])
    .sort_values("Macro F1", ascending=False)
    [[
        "Run Timestamp UTC",
        "Feature Set",
        "Model",
        "Accuracy",
        "Balanced Accuracy",
        "Macro F1",
        "Feature Count",
    ]]
    .head(10)
    .to_string(index=False)
)
