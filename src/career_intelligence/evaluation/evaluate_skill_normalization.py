from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd

from sentence_transformers import SentenceTransformer

from career_intelligence.config import PROJECT_ROOT
from career_intelligence.skills import skill_normalizer
from career_intelligence.retrieval import semantic_matcher

ROOT = PROJECT_ROOT

OUTPUT = ROOT / "models" / "evaluation"


# --------------------------------------------------
# 1. DEVELOPMENT BENCHMARK
# --------------------------------------------------

CASES = [
    {
        "domain": "Sales",
        "query": (
            "I negotiate contracts and close sales "
            "deals with customers"
        ),
        "expected": [
            "Negotiation",
            "Sales and Marketing",
            "Selling or Influencing Others"
        ]
    },
    {
        "domain": "Healthcare",
        "query": (
            "I monitor patient conditions and "
            "recognize symptoms of illness"
        ),
        "expected": [
            "Monitoring",
            "Medicine and Dentistry",
            "Problem Sensitivity"
        ]
    },
    {
        "domain": "Education",
        "query": (
            "I explain complex concepts and develop "
            "lessons for students"
        ),
        "expected": [
            "Instructing",
            "Education and Training",
            "Training and Teaching Others"
        ]
    },
    {
        "domain": "Accounting",
        "query": (
            "I reconcile financial accounts and "
            "review accounting records"
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources",
            "Documenting/Recording Information"
        ]
    },
    {
        "domain": "Technology",
        "query": (
            "I debug software applications and "
            "develop computer programs"
        ),
        "expected": [
            "Programming",
            "Troubleshooting",
            "Computers and Electronics"
        ]
    },
    {
        "domain": "Electrical Trades",
        "query": (
            "I install electrical wiring and "
            "repair broken equipment"
        ),
        "expected": [
            "Installation",
            "Repairing",
            "Equipment Maintenance"
        ]
    },
    {
        "domain": "Sales",
        "query": (
            "I identify customer needs, explain product "
            "benefits, and convince prospective buyers"
        ),
        "expected": [
            "Persuasion",
            "Sales and Marketing",
            "Customer and Personal Service"
        ]
    },
    {
        "domain": "Healthcare",
        "query": (
            "I evaluate changes in a person's health "
            "and detect potential medical problems"
        ),
        "expected": [
            "Medicine and Dentistry",
            "Problem Sensitivity"
        ]
    },
    {
        "domain": "Education",
        "query": (
            "I adapt my teaching methods based on "
            "how well learners understand new material"
        ),
        "expected": [
            "Instructing",
            "Learning Strategies",
            "Education and Training"
        ]
    },
    {
        "domain": "Accounting",
        "query": (
            "I examine company expenses, prepare "
            "financial reports, and manage budgets"
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources"
        ]
    },
    {
        "domain": "Technology",
        "query": (
            "I identify why information systems fail "
            "and determine how to correct them"
        ),
        "expected": [
            "Troubleshooting",
            "Systems Analysis",
            "Complex Problem Solving"
        ]
    },
    {
        "domain": "Electrical Trades",
        "query": (
            "I troubleshoot malfunctioning machinery "
            "and replace damaged components"
        ),
        "expected": [
            "Troubleshooting",
            "Repairing",
            "Equipment Maintenance"
        ]
    }
]


# --------------------------------------------------
# 2. EVALUATION METRICS
# --------------------------------------------------

def evaluate_results(results, expected):

    ranked = results["Label"].tolist()

    expected_set = set(expected)

    found = expected_set.intersection(ranked)

    matching_ranks = [
        index + 1
        for index, label in enumerate(ranked)
        if label in expected_set
    ]

    first_rank = (
        min(matching_ranks)
        if matching_ranks else None
    )

    return {
        "Hit@5": int(bool(found)),
        "Anchor_Recall@5": (
            len(found) / len(expected_set)
        ),
        "MRR@5": (
            1 / first_rank if first_rank else 0
        ),
        "Expected_Found": "; ".join(sorted(found)),
        "Expected_Not_Found": "; ".join(
            sorted(expected_set - found)
        )
    }


# --------------------------------------------------
# 3. RUN EVALUATION
# --------------------------------------------------

def main():

    catalog = skill_normalizer.load_catalog(
        "competency"
    )

    available_labels = set(catalog["Label"])

    # Confirm all evaluation labels exist
    for case in CASES:

        missing = (
            set(case["expected"]) - available_labels
        )

        if missing:
            raise ValueError(
                f"Unknown benchmark labels: {missing}"
            )

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        skill_normalizer.MODEL_NAME,
        device="cpu",
        model_kwargs={"use_safetensors": True}
    )

    embeddings = skill_normalizer.load_embeddings(
        model,
        catalog,
        "competency"
    )

    queries = [
        case["query"] for case in CASES
    ]

    query_vectors, _ = semantic_matcher.embed_documents(
        model,
        queries
    )

    records = []

    for case, vector in zip(
        CASES,
        query_vectors
    ):

        results = skill_normalizer.rank_concepts(
            case["query"],
            vector,
            catalog,
            embeddings,
            top_k=5
        )

        metrics = evaluate_results(
            results,
            case["expected"]
        )

        records.append({
            "Domain": case["domain"],
            "Query": case["query"],
            "Expected_Concepts": "; ".join(
                case["expected"]
            ),
            "Retrieved_Concepts": "; ".join(
                results["Label"]
            ),
            **metrics
        })

    detailed = pd.DataFrame(records)

    summary = (
        detailed.groupby("Domain")[
            [
                "Hit@5",
                "Anchor_Recall@5",
                "MRR@5"
            ]
        ]
        .mean()
        .reset_index()
    )

    overall = detailed[
        [
            "Hit@5",
            "Anchor_Recall@5",
            "MRR@5"
        ]
    ].mean()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    detailed.to_csv(
        OUTPUT / "skill_normalization_baseline.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "skill_normalization_by_domain.csv",
        index=False
    )

    print("\n--- EVALUATION BY DOMAIN ---")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n--- OVERALL BASELINE PERFORMANCE ---")

    print(overall.round(4).to_string())

    print(f"\nProfiles evaluated: {len(detailed)}")

    print(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()