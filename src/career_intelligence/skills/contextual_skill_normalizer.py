import pandas as pd

from career_intelligence.config import PROJECT_ROOT
from career_intelligence.skills import skill_normalizer


DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "occupation_intelligence"
)

DEFAULT_CONTEXT_WEIGHT = 0.25
DEFAULT_POOL_SIZE = 30


# --------------------------------------------------
# 1. BUILD OCCUPATIONAL IMPORTANCE INDEX
# --------------------------------------------------

def build_context_index(requirements):

    requirements = requirements.copy()

    requirements["Importance"] = pd.to_numeric(
        requirements["Importance"],
        errors="coerce"
    )

    requirements = requirements.dropna(
        subset=[
            "ONET_SOC_Code",
            "Feature Type",
            "Element ID",
            "Importance"
        ]
    )

    # O*NET importance is measured on a 1–5 scale.
    requirements = requirements[
        requirements["Importance"].between(1, 5)
    ].copy()

    requirements["Concept_ID"] = (
        "competency:"
        + requirements["Feature Type"].str.strip()
        + ":"
        + requirements["Element ID"].str.strip()
    )

    # Prevent overlapping source files from counting
    # identical observations more than once.
    requirements = requirements[
        [
            "ONET_SOC_Code",
            "Concept_ID",
            "Importance"
        ]
    ].drop_duplicates()

    occupation_importance = (
        requirements.groupby(
            ["ONET_SOC_Code", "Concept_ID"],
            as_index=False
        )["Importance"]
        .mean()
        .rename(columns={
            "Importance": "Context_Importance"
        })
    )

    # Compare with the importance of the same concept
    # in other occupations, excluding the current one.
    grouped = occupation_importance.groupby(
        "Concept_ID"
    )["Context_Importance"]

    totals = grouped.transform("sum")
    counts = grouped.transform("count")

    occupation_importance["Reference_Importance"] = (
        (
            totals
            - occupation_importance["Context_Importance"]
        )
        / (counts - 1).where(counts > 1)
    )

    return occupation_importance


def load_context_index():

    columns = [
        "ONET_SOC_Code",
        "Feature Type",
        "Element ID",
        "Importance"
    ]

    filenames = [
        "occupation_skill_requirements.csv",
        "occupation_work_activities.csv"
    ]

    frames = []

    for filename in filenames:

        path = DATA_DIR / filename

        frame = pd.read_csv(
            path,
            usecols=columns,
            dtype={
                "ONET_SOC_Code": str,
                "Feature Type": str,
                "Element ID": str
            }
        )

        frames.append(frame)

    requirements = pd.concat(
        frames,
        ignore_index=True
    )

    return build_context_index(requirements)


# --------------------------------------------------
# 2. CONTEXTUAL RANKING
# --------------------------------------------------

def rank_contextual_concepts(
    query,
    query_vector,
    catalog,
    embeddings,
    context_index,
    occupation_code=None,
    top_k=5,
    pool_size=DEFAULT_POOL_SIZE,
    context_weight=DEFAULT_CONTEXT_WEIGHT
):

    if not 0 <= context_weight <= 1:
        raise ValueError(
            "Context weight must be between 0 and 1."
        )

    if top_k < 1 or pool_size < top_k:
        raise ValueError(
            "Pool size must be at least top_k, "
            "and top_k must be positive."
        )

    # Stage 1: Retrieve semantically relevant concepts
    # using the existing baseline model.
    results = skill_normalizer.rank_concepts(
        query,
        query_vector,
        catalog,
        embeddings,
        top_k=pool_size
    ).copy()

    results["Semantic_Rank"] = range(
        1, len(results) + 1
    )

    # Stage 2: Retrieve importance scores for the
    # supplied occupational context.
    if occupation_code is None:

        context = context_index.iloc[0:0]

    else:

        context = context_index[
            context_index["ONET_SOC_Code"]
            == occupation_code
        ]

    context = context[
        [
            "Concept_ID",
            "Context_Importance",
            "Reference_Importance"
        ]
    ]

    results = results.merge(
        context,
        on="Concept_ID",
        how="left",
        validate="one_to_one"
    )

    # Stage 3: Calculate occupation-specific relevance.
    results["Context_Available"] = (
        results["Context_Importance"].notna()
        & results["Reference_Importance"].notna()
    )

    results["Context_Relevance"] = (
        (
            results["Context_Importance"]
            - results["Reference_Importance"]
        ) / 4
    ).fillna(0.0)

    results["Context_Adjustment"] = (
        context_weight
        * results["Context_Relevance"]
    )

    # Preserve direct standardized label matches.
    results.loc[
        results["Exact_Match"],
        "Context_Adjustment"
    ] = 0.0

    # Stage 4: Combine semantic and contextual evidence.
    results["Contextual_Score"] = (
        results["Semantic_Similarity"]
        + results["Context_Adjustment"]
    )

    results = results.sort_values(
        [
            "Exact_Match",
            "Contextual_Score",
            "Semantic_Rank"
        ],
        ascending=[False, False, True]
    )

    results = results.head(top_k).reset_index(drop=True)

    results["Contextual_Rank"] = range(
        1, len(results) + 1
    )

    return results