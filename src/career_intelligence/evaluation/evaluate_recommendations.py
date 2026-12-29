from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import joblib
import pandas as pd

from career_intelligence.retrieval import hybrid_matcher
from career_intelligence.retrieval import semantic_matcher
from career_intelligence.retrieval import tfidf_matcher

from sentence_transformers import SentenceTransformer


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "models" / "evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. DEFINE DEVELOPMENT EVALUATION PROFILES
# --------------------------------------------------

PROFILES = [
    {
        "name": "Data Analytics",
        "text": (
            "I use Python, SQL, statistical analysis, "
            "predictive modeling, and machine learning "
            "to identify patterns in large datasets."
        ),
        "expected": "Data Scientists"
    },
    {
        "name": "Marketing",
        "text": (
            "I analyze consumer behavior, evaluate "
            "advertising campaigns, conduct market research, "
            "and identify opportunities to increase sales."
        ),
        "expected": (
            "Market Research Analysts and Marketing Specialists"
        )
    },
    {
        "name": "Healthcare",
        "text": (
            "I provide direct patient care, monitor vital signs, "
            "administer medications, document patient conditions, "
            "and coordinate with physicians."
        ),
        "expected": "Registered Nurses"
    },
    {
        "name": "Accounting",
        "text": (
            "I prepare financial statements, reconcile accounts, "
            "review financial records, perform audits, "
            "and ensure regulatory compliance."
        ),
        "expected": "Accountants and Auditors"
    },
    {
        "name": "Software Engineering",
        "text": (
            "I design and build applications, develop backend "
            "services, write automated tests, debug code, "
            "and maintain software systems."
        ),
        "expected": "Software Developers"
    },
    {
        "name": "Graphic Design",
        "text": (
            "I create visual layouts, digital illustrations, "
            "brand identities, typography, and marketing assets "
            "using creative design software."
        ),
        "expected": "Graphic Designers"
    },
    {
        "name": "Electrical Trades",
        "text": (
            "I install electrical wiring, troubleshoot circuits, "
            "read technical diagrams, and repair electrical "
            "equipment in residential and commercial buildings."
        ),
        "expected": "Electricians"
    },
    {
        "name": "Cybersecurity",
        "text": (
            "I monitor cybersecurity threats, investigate "
            "security incidents, assess vulnerabilities, "
            "and protect enterprise information systems."
        ),
        "expected": "Information Security Analysts"
    },
    {
        "name": "Mechanical Engineering",
        "text": (
            "I design mechanical systems, use CAD software, "
            "evaluate equipment performance, develop prototypes, "
            "and perform engineering calculations."
        ),
        "expected": "Mechanical Engineers"
    },
    {
        "name": "Human Resources",
        "text": (
            "I coordinate recruitment, screen candidates, "
            "support employee onboarding, maintain personnel "
            "records, and administer employee policies."
        ),
        "expected": "Human Resources Specialists"
    }
]


# --------------------------------------------------
# 2. EVALUATION FUNCTIONS
# --------------------------------------------------

def evaluate_ranking(results, expected_code):

    ranked_codes = results["ONET_SOC_Code"].tolist()

    if expected_code in ranked_codes:
        rank = ranked_codes.index(expected_code) + 1
    else:
        rank = None

    return {
        "Expected_Rank": rank,
        "Hit@1": int(rank == 1),
        "Hit@5": int(rank is not None and rank <= 5),
        "Hit@10": int(rank is not None and rank <= 10),
        "Reciprocal_Rank": (
            1 / rank if rank is not None else 0
        )
    }


# --------------------------------------------------
# 3. RUN MODEL COMPARISON
# --------------------------------------------------

def main():

    profiles = pd.read_csv(
        semantic_matcher.DATA_PATH,
        dtype={"ONET_SOC_Code": str}
    )

    # Ensure benchmark occupations exist
    title_to_code = profiles.set_index(
        "Title"
    )["ONET_SOC_Code"]

    for profile in PROFILES:

        matches = profiles[
            profiles["Title"].eq(profile["expected"])
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one occupation for "
                f"{profile['expected']}. Found {len(matches)}."
            )

    print("Loading TF-IDF model...")

    tfidf_artifact = joblib.load(
        tfidf_matcher.MODEL_PATH
    )

    # Verify both models use the same occupational corpus
    comparison_columns = [
        "ONET_SOC_Code",
        "Occupation_Text"
    ]

    pd.testing.assert_frame_equal(
        tfidf_artifact["profiles"][comparison_columns]
        .reset_index(drop=True),
        profiles[comparison_columns]
        .reset_index(drop=True),
        check_dtype=False
    )

    print("Loading semantic model...")

    transformer = SentenceTransformer(
        semantic_matcher.MODEL_NAME,
        device="cpu",
        model_kwargs={"use_safetensors": True}
    )

    records = []

    for profile in PROFILES:

        print(f"\nEvaluating: {profile['name']}")

        expected_code = title_to_code.loc[
            profile["expected"]
        ]

        tfidf_results = tfidf_matcher.recommend_careers(
            profile["text"],
            tfidf_artifact,
            top_k=50
        )

        semantic_results = semantic_matcher.recommend_careers(
            transformer,
            profiles,
            profile["text"],
            top_k=50
        )

        hybrid_results = hybrid_matcher.fuse_rankings(
            tfidf_results,
            semantic_results,
            top_k=10
        )

        for model_name, results in [
            ("TF-IDF", tfidf_results.head(10)),
            ("Semantic", semantic_results.head(10)),
            ("Hybrid", hybrid_results)
        ]:

            metrics = evaluate_ranking(
                results,
                expected_code
            )

            records.append({
                "Profile": profile["name"],
                "Model": model_name,
                "Expected_Occupation": profile["expected"],
                "Top_Recommendation": (
                    results.iloc[0]["Title"]
                    if not results.empty else None
                ),
                **metrics
            })

    detailed_results = pd.DataFrame(records)

    assert len(detailed_results) == len(PROFILES) * 3, (
        "Evaluation is incomplete."
    )

    print(f"\nTotal evaluations: {len(detailed_results)}")

    # Calculate overall model performance
    summary = (
        detailed_results.groupby("Model")[
            [
                "Hit@1",
                "Hit@5",
                "Hit@10",
                "Reciprocal_Rank"
            ]
        ]
        .mean()
        .rename(columns={
            "Reciprocal_Rank": "MRR@10"
        })
        .reset_index()
    )

    detailed_results.to_csv(
        OUTPUT / "recommendation_results.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "recommendation_model_comparison.csv",
        index=False
    )

    print("\n--- DETAILED EVALUATION RESULTS ---")

    print(
        detailed_results[
            [
                "Profile",
                "Model",
                "Expected_Occupation",
                "Top_Recommendation",
                "Expected_Rank"
            ]
        ].to_string(index=False)
    )

    print("\n--- MODEL PERFORMANCE COMPARISON ---")
    print(summary.to_string(index=False))

    print(f"\nEvaluation results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()