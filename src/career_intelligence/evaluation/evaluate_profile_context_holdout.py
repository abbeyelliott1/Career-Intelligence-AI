"""Holdout evaluation for profile-aware skill normalization."""

import pandas as pd

from sentence_transformers import SentenceTransformer

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.skills import (
    skill_normalizer,
    profile_context
)

from career_intelligence.retrieval import semantic_matcher

from career_intelligence.evaluation.evaluate_profile_context import (
    evaluate_results
)


OUTPUT = PROJECT_ROOT / "models" / "evaluation"

# Freeze the weight selected during development.
CONTEXT_WEIGHTS = [
    0.0,
    0.65
]


HOLDOUT_CASES = [

    {
        "domain": "Legal",
        "case_type": "Ambiguous",
        "activity": "review cases",
        "background": (
            "I research legal precedents, review court "
            "documents and assist attorneys."
        ),
        "expected": [
            "Law and Government",
            "Reading Comprehension",
            "Analyzing Data or Information"
        ]
    },

    {
        "domain": "Healthcare",
        "case_type": "Ambiguous",
        "activity": "review cases",
        "background": (
            "I review patient histories, symptoms, "
            "diagnostic findings and treatment records."
        ),
        "expected": [
            "Medicine and Dentistry",
            "Problem Sensitivity",
            "Analyzing Data or Information"
        ]
    },

    {
        "domain": "Information Technology",
        "case_type": "Ambiguous",
        "activity": "design systems",
        "background": (
            "I build software architectures, integrate "
            "applications and design information systems."
        ),
        "expected": [
            "Systems Analysis",
            "Technology Design",
            "Computers and Electronics"
        ]
    },

    {
        "domain": "Mechanical Engineering",
        "case_type": "Ambiguous",
        "activity": "design systems",
        "background": (
            "I develop mechanical assemblies, analyze "
            "engineering specifications and design equipment."
        ),
        "expected": [
            "Engineering and Technology",
            "Design",
            "Technology Design"
        ]
    },

    {
        "domain": "Finance",
        "case_type": "Ambiguous",
        "activity": "manage resources",
        "background": (
            "I allocate budgets, monitor expenditures "
            "and manage organizational finances."
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources"
        ]
    },

    {
        "domain": "Human Resources",
        "case_type": "Ambiguous",
        "activity": "manage resources",
        "background": (
            "I supervise employees, coordinate staffing "
            "and manage workforce requirements."
        ),
        "expected": [
            "Management of Personnel Resources",
            "Administration and Management"
        ]
    },

    {
        "domain": "Marketing",
        "case_type": "Ambiguous",
        "activity": "prepare reports",
        "background": (
            "I analyze customer behavior, assess marketing "
            "campaigns and communicate market research."
        ),
        "expected": [
            "Sales and Marketing",
            "Analyzing Data or Information",
            "Interpreting the Meaning of Information for Others"
        ]
    },

    {
        "domain": "Accounting",
        "case_type": "Ambiguous",
        "activity": "prepare reports",
        "background": (
            "I maintain financial records, examine expenses "
            "and prepare company accounting statements."
        ),
        "expected": [
            "Economics and Accounting",
            "Documenting/Recording Information"
        ]
    },

    {
        "domain": "Software Engineering",
        "case_type": "Conflicting Background",
        "activity": (
            "I debug computer programs and correct "
            "software defects."
        ),
        "background": (
            "My previous professional experience "
            "was in nursing and patient care."
        ),
        "expected": [
            "Programming",
            "Troubleshooting",
            "Computers and Electronics"
        ]
    },

    {
        "domain": "Accounting",
        "case_type": "Conflicting Background",
        "activity": (
            "I reconcile bank statements and prepare "
            "balance sheets."
        ),
        "background": (
            "My previous professional experience "
            "was in construction."
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources"
        ]
    },

    {
        "domain": "Electrical Trades",
        "case_type": "Exact Label",
        "activity": "Installation",
        "background": (
            "My current professional experience "
            "is in financial services."
        ),
        "expected": [
            "Installation"
        ]
    },

    {
        "domain": "General",
        "case_type": "Exact Label",
        "activity": "Critical Thinking",
        "background": (
            "I work in customer service and retail sales."
        ),
        "expected": [
            "Critical Thinking"
        ]
    }
]


def main():

    print("Loading competency catalog...")

    catalog = skill_normalizer.load_catalog(
        "competency"
    )

    available_labels = set(catalog["Label"])

    for case in HOLDOUT_CASES:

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

    activities = [
        case["activity"]
        for case in HOLDOUT_CASES
    ]

    contextual_queries = [
        profile_context.build_contextual_query(
            case["activity"],
            case["background"]
        )
        for case in HOLDOUT_CASES
    ]

    vectors, _ = semantic_matcher.embed_documents(
        model,
        activities + contextual_queries
    )

    count = len(HOLDOUT_CASES)

    activity_vectors = vectors[:count]
    contextual_vectors = vectors[count:]

    records = []

    for weight in CONTEXT_WEIGHTS:

        combined_vectors = (
            profile_context.blend_query_embeddings(
                activity_vectors,
                contextual_vectors,
                context_weight=weight
            )
        )

        for case, vector in zip(
            HOLDOUT_CASES,
            combined_vectors
        ):

            results = skill_normalizer.rank_concepts(
                case["activity"],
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
                "Case_Type": case["case_type"],
                "Activity": case["activity"],
                "Context_Weight": weight,

                "Expected_Concepts": "; ".join(
                    case["expected"]
                ),

                "Retrieved_Concepts": "; ".join(
                    results["Label"]
                ),

                **metrics
            })

    detailed = pd.DataFrame(records)

    metrics = [
        "Hit@5",
        "Anchor_Recall@5",
        "MRR@5"
    ]

    summary = (
        detailed.groupby("Context_Weight")[metrics]
        .mean()
        .reset_index()
    )

    by_case_type = (
        detailed.groupby([
            "Case_Type",
            "Context_Weight"
        ])[metrics]
        .mean()
        .reset_index()
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    detailed.to_csv(
        OUTPUT / "profile_context_holdout_detailed.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "profile_context_holdout_summary.csv",
        index=False
    )

    by_case_type.to_csv(
        OUTPUT / "profile_context_holdout_by_type.csv",
        index=False
    )

    print("\n--- HOLDOUT PERFORMANCE ---")
    print(summary.round(4).to_string(index=False))

    print("\n--- HOLDOUT PERFORMANCE BY CASE TYPE ---")
    print(by_case_type.round(4).to_string(index=False))

    print("\n--- DETAILED HOLDOUT RESULTS ---")

    print(
        detailed[
            [
                "Domain",
                "Activity",
                "Context_Weight",
                "Retrieved_Concepts"
            ]
        ].to_string(index=False)
    )

    print(f"\nHoldout profiles: {len(HOLDOUT_CASES)}")
    print(f"Total evaluations: {len(detailed)}")


if __name__ == "__main__":
    main()