"""Evaluate candidate profile-aware competency normalization."""

import pandas as pd

from sentence_transformers import SentenceTransformer

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.skills import (
    skill_normalizer,
    profile_context
)

from career_intelligence.retrieval import semantic_matcher


OUTPUT = PROJECT_ROOT / "models" / "evaluation"


# --------------------------------------------------
# 1. DEVELOPMENT BENCHMARK
# --------------------------------------------------

CASES = [

    {
        "domain": "Data Engineering",
        "case_type": "Ambiguous",
        "activity": "develop pipelines",
        "background": (
            "I work with Python, SQL, cloud databases, "
            "ETL processes and enterprise data integration."
        ),
        "expected": [
            "Programming",
            "Working with Computers",
            "Systems Analysis"
        ]
    },

    {
        "domain": "Sales",
        "case_type": "Ambiguous",
        "activity": "develop pipelines",
        "background": (
            "I work in business development, prospecting, "
            "lead generation and customer acquisition."
        ),
        "expected": [
            "Sales and Marketing",
            "Selling or Influencing Others",
            "Persuasion"
        ]
    },

    {
        "domain": "Construction",
        "case_type": "Ambiguous",
        "activity": "develop pipelines",
        "background": (
            "I work on water infrastructure, construction "
            "projects, pipe installation and engineering."
        ),
        "expected": [
            "Building and Construction",
            "Engineering and Technology",
            "Installation"
        ]
    },

    {
        "domain": "Accounting",
        "case_type": "Ambiguous",
        "activity": "manage accounts",
        "background": (
            "I reconcile financial statements, prepare "
            "budgets and maintain accounting records."
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources"
        ]
    },

    {
        "domain": "Sales",
        "case_type": "Ambiguous",
        "activity": "manage accounts",
        "background": (
            "I support business customers, maintain client "
            "relationships and identify sales opportunities."
        ),
        "expected": [
            "Customer and Personal Service",
            "Sales and Marketing"
        ]
    },

    {
        "domain": "Healthcare",
        "case_type": "Ambiguous",
        "activity": "monitor conditions",
        "background": (
            "I provide patient care, observe symptoms "
            "and monitor changes in patient health."
        ),
        "expected": [
            "Monitoring",
            "Medicine and Dentistry",
            "Assisting and Caring for Others"
        ]
    },

    {
        "domain": "Software Engineering",
        "case_type": "Ambiguous",
        "activity": "monitor conditions",
        "background": (
            "I monitor production applications, server "
            "health and infrastructure availability."
        ),
        "expected": [
            "Working with Computers",
            "Operations Monitoring",
            "Computers and Electronics"
        ]
    },

    {
        "domain": "Education",
        "case_type": "Explicit",
        "activity": (
            "I develop lessons and teach students "
            "new concepts."
        ),
        "background": (
            "I work in a school and support student learning."
        ),
        "expected": [
            "Instructing",
            "Education and Training",
            "Training and Teaching Others"
        ]
    },

    {
        "domain": "Technology",
        "case_type": "Exact Label",
        "activity": "Programming",
        "background": (
            "I currently work in customer account management."
        ),
        "expected": [
            "Programming"
        ]
    },

    {
        "domain": "Sales",
        "case_type": "Exact Label",
        "activity": "Negotiation",
        "background": (
            "I currently work in software engineering."
        ),
        "expected": [
            "Negotiation"
        ]
    }
]


CONTEXT_WEIGHTS = [
    0.0,
    0.20,
    0.35,
    0.50,
    0.65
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

    missing = expected_set - found

    return {
        "Hit@5": int(bool(found)),

        "Anchor_Recall@5": (
            len(found) / len(expected_set)
        ),

        "MRR@5": (
            1 / min(matching_ranks)
            if matching_ranks else 0
        ),

        "Expected_Found": "; ".join(sorted(found)),

        "Expected_Not_Found": "; ".join(sorted(missing))
    }


# --------------------------------------------------
# 3. RUN EVALUATION
# --------------------------------------------------

def main():

    print("Loading competency catalog...")

    catalog = skill_normalizer.load_catalog(
        "competency"
    )

    available_labels = set(catalog["Label"])

    # Verify benchmark labels exist in our catalog.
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

    # Original activity descriptions.
    activities = [
        case["activity"]
        for case in CASES
    ]

    # Activities enriched with professional background.
    contextual_queries = [
        profile_context.build_contextual_query(
            case["activity"],
            case["background"]
        )
        for case in CASES
    ]

    print("\nGenerating query embeddings...")

    # Encode each representation only once.
    vectors, _ = semantic_matcher.embed_documents(
        model,
        activities + contextual_queries
    )

    case_count = len(CASES)

    activity_vectors = vectors[:case_count]

    contextual_vectors = vectors[case_count:]

    records = []

    # Evaluate different contextual weights.
    for weight in CONTEXT_WEIGHTS:

        print(f"\nEvaluating context weight: {weight}")

        combined_vectors = (
            profile_context.blend_query_embeddings(
                activity_vectors,
                contextual_vectors,
                context_weight=weight
            )
        )

        for case, vector in zip(
            CASES,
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

                "Professional_Background": case["background"],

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

    ambiguous_summary = (
        detailed[
            detailed["Case_Type"].eq("Ambiguous")
        ]
        .groupby("Context_Weight")[metrics]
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

    # Save reproducible evaluation outputs.
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    detailed.to_csv(
        OUTPUT / "profile_context_detailed.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "profile_context_comparison.csv",
        index=False
    )

    ambiguous_summary.to_csv(
        OUTPUT / "profile_context_ambiguous.csv",
        index=False
    )

    by_case_type.to_csv(
        OUTPUT / "profile_context_by_case_type.csv",
        index=False
    )

    print("\n--- OVERALL MODEL PERFORMANCE ---")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n--- AMBIGUOUS ACTIVITY PERFORMANCE ---")

    print(
        ambiguous_summary.round(4).to_string(
            index=False
        )
    )

    print("\n--- PERFORMANCE BY CASE TYPE ---")

    print(
        by_case_type.round(4).to_string(index=False)
    )

    print("\n--- PIPELINE DISAMBIGUATION EXAMPLE ---")

    pipeline_results = detailed[
        detailed["Activity"].eq("develop pipelines")
    ]

    print(
        pipeline_results[
            [
                "Domain",
                "Context_Weight",
                "Retrieved_Concepts"
            ]
        ].to_string(index=False)
    )

    print(f"\nProfiles evaluated: {len(CASES)}")

    print(f"Total evaluations: {len(detailed)}")

    print(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()