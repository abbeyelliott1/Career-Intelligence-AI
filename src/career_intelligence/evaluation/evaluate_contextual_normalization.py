import pandas as pd

from sentence_transformers import SentenceTransformer

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.skills import (
    skill_normalizer,
    contextual_skill_normalizer
)

from career_intelligence.retrieval import semantic_matcher

from career_intelligence.evaluation.evaluate_skill_normalization import (
    CASES,
    evaluate_results
)


OUTPUT = PROJECT_ROOT / "models" / "evaluation"

CONTEXT_WEIGHT = 0.25
POOL_SIZE = 30


# --------------------------------------------------
# 1. KNOWN OCCUPATIONAL CONTEXT
# --------------------------------------------------

CONTEXT_BY_DOMAIN = {
    "Accounting": "13-2011.00",
    "Technology": "15-1252.00",
    "Education": "25-2021.00",
    "Healthcare": "29-1141.00",
    "Sales": "41-3091.00",
    "Electrical Trades": "47-2111.00"
}


# --------------------------------------------------
# 2. RUN COMPARATIVE EVALUATION
# --------------------------------------------------

def main(
    cases=None,
    context_by_domain=None,
    output_prefix="contextual_normalization"
):

    cases = CASES if cases is None else cases

    context_by_domain = (
        CONTEXT_BY_DOMAIN
        if context_by_domain is None
        else context_by_domain
    )


    print("Loading competency catalog...")

    catalog = skill_normalizer.load_catalog(
        "competency"
    )

    print("Building occupational context index...")

    context_index = (
        contextual_skill_normalizer.load_context_index()
    )

    print(
        f"Context records: {len(context_index):,}"
    )

    print(
        "Occupations with context:",
        context_index["ONET_SOC_Code"].nunique()
    )

    print(
        "Competency concepts:",
        context_index["Concept_ID"].nunique()
    )

    # Ensure occupational context is available for
    # every benchmark domain.
    available_concepts = set(catalog["Concept_ID"])
    available_labels = set(catalog["Label"])

    for domain, occupation_code in context_by_domain.items():

        matching = context_index[
            (
                context_index["ONET_SOC_Code"]
                == occupation_code
            )
            & context_index["Concept_ID"].isin(
                available_concepts
            )
            & context_index["Reference_Importance"].notna()
        ]

        print(
            f"{domain}: "
            f"{len(matching)} contextual competencies"
        )

        if matching.empty:
            raise ValueError(
                f"No matching context for {domain}"
            )

    for case in cases:

        missing = (
            set(case["expected"]) - available_labels
        )

        if missing:
            raise ValueError(
                f"Unknown benchmark labels: {missing}"
            )

    print("\nLoading Sentence Transformer...")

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
        case["query"] for case in cases
    ]

    query_vectors, _ = semantic_matcher.embed_documents(
        model,
        queries
    )

    records = []

    # --------------------------------------------------
    # 3. COMPARE BASELINE AND CONTEXTUAL MODEL
    # --------------------------------------------------

    for case, vector in zip(cases, query_vectors):

        domain = case["domain"]
        query = case["query"]
        expected = case["expected"]

        occupation_code = context_by_domain[domain]

        baseline_results = (
            skill_normalizer.rank_concepts(
                query,
                vector,
                catalog,
                embeddings,
                top_k=5
            )
        )

        contextual_results = (
            contextual_skill_normalizer.rank_contextual_concepts(
                query,
                vector,
                catalog,
                embeddings,
                context_index,
                occupation_code=occupation_code,
                top_k=5,
                pool_size=POOL_SIZE,
                context_weight=CONTEXT_WEIGHT
            )
        )

        comparisons = [
            ("Semantic Baseline", baseline_results),
            ("Contextual", contextual_results)
        ]

        for model_name, results in comparisons:

            metrics = evaluate_results(
                results,
                expected
            )

            records.append({
                "Domain": domain,
                "Query": query,
                "Model": model_name,
                "Occupation_Context": (
                    occupation_code
                    if model_name == "Contextual"
                    else None
                ),
                "Expected_Concepts": "; ".join(expected),
                "Retrieved_Concepts": "; ".join(
                    results["Label"]
                ),
                "Context_Weight": (
                    CONTEXT_WEIGHT
                    if model_name == "Contextual"
                    else 0.0
                ),
                **metrics
            })

    detailed = pd.DataFrame(records)

    metrics = [
        "Hit@5",
        "Anchor_Recall@5",
        "MRR@5"
    ]

    # --------------------------------------------------
    # 4. SUMMARIZE PERFORMANCE
    # --------------------------------------------------

    domain_summary = (
        detailed.groupby(
            ["Domain", "Model"]
        )[metrics]
        .mean()
        .reset_index()
    )

    overall = (
        detailed.groupby("Model")[metrics]
        .mean()
        .reset_index()
    )

    indexed = overall.set_index("Model")

    improvement = (
        indexed.loc["Contextual", metrics]
        - indexed.loc["Semantic Baseline", metrics]
    )

    print("\n--- PERFORMANCE BY DOMAIN ---")

    print(
        domain_summary.round(4).to_string(index=False)
    )

    print("\n--- OVERALL MODEL COMPARISON ---")

    print(
        overall.round(4).to_string(index=False)
    )

    print("\n--- ABSOLUTE METRIC IMPROVEMENTS ---")

    print(improvement.round(4).to_string())

    print(f"\nProfiles evaluated: {len(cases)}")
    print(f"Total evaluations: {len(detailed)}")

    # --------------------------------------------------
    # 5. SAVE RESULTS WITHOUT OVERWRITING BASELINE
    # --------------------------------------------------

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    detailed.to_csv(
        OUTPUT / f"{output_prefix}_detailed.csv",
        index=False
    )

    domain_summary.to_csv(
        OUTPUT / f"{output_prefix}_by_domain.csv",
        index=False
    )

    overall.to_csv(
        OUTPUT / f"{output_prefix}_comparison.csv",
        index=False
    )

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()