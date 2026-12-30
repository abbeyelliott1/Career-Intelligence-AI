import argparse
import joblib
import pandas as pd
from career_intelligence.recommendations import career_readiness
from career_intelligence.retrieval import tfidf_matcher
from career_intelligence.retrieval import semantic_matcher
from career_intelligence.retrieval import hybrid_matcher
from sentence_transformers import SentenceTransformer
from career_intelligence.retrieval import retrieval_evidence

INTEREST_WEIGHT = 0.25
CANDIDATE_POOL = 50
RANK_CONSTANT = 20


# --------------------------------------------------
# 1. HYBRID RETRIEVAL
# --------------------------------------------------

def retrieve_occupations(
    text,
    tfidf_artifact,
    transformer,
    profiles,
    top_k=CANDIDATE_POOL
):

    lexical = tfidf_matcher.recommend_careers(
        text,
        tfidf_artifact,
        top_k=top_k
    )

    semantic = semantic_matcher.recommend_careers(
        transformer,
        profiles,
        text,
        top_k=top_k
    )

    combined = hybrid_matcher.fuse_rankings(
        lexical,
        semantic,
        top_k=top_k
    )

    return retrieval_evidence.attach_retrieval_evidence(
        hybrid=combined,
        lexical=lexical,
        semantic=semantic
    )

# --------------------------------------------------
# 2. PERSONALIZED RERANKING
# --------------------------------------------------

def personalize(
    background_results,
    interest_results,
    profiles,
    interest_weight=INTEREST_WEIGHT,
    top_k=10
):

    if not 0 <= interest_weight <= 1:
        raise ValueError(
            "Interest weight must be between 0 and 1."
        )

    background = background_results[
        ["ONET_SOC_Code"]
    ].copy().reset_index(drop=True)

    background["Background_Rank"] = (
        background.index + 1
    )

    interests = interest_results[
        ["ONET_SOC_Code"]
    ].copy().reset_index(drop=True)

    interests["Interest_Rank"] = (
        interests.index + 1
    )

    combined = background.merge(
        interests,
        on="ONET_SOC_Code",
        how="outer",
        validate="one_to_one"
    )

    # Normalize rank-based contributions.
    # Rank 1 receives a contribution of 1.
    combined["Background_Score"] = (
        (RANK_CONSTANT + 1)
        / (RANK_CONSTANT + combined["Background_Rank"])
    ).fillna(0)

    combined["Interest_Score"] = (
        (RANK_CONSTANT + 1)
        / (RANK_CONSTANT + combined["Interest_Rank"])
    ).fillna(0)

    combined["Personalized_Score"] = (
        (1 - interest_weight)
        * combined["Background_Score"]
        + interest_weight
        * combined["Interest_Score"]
    )

    # Add occupation information for interpretability
    metadata_columns = [
        "ONET_SOC_Code",
        "Title",
        "Typical_Education",
        "Job Zone",
        "Key_Competencies",
        "Key_Tasks",
        "Key_Technologies"
    ]

    combined = combined.merge(
        profiles[metadata_columns],
        on="ONET_SOC_Code",
        how="left",
        validate="one_to_one"
    )

    evidence_fields = [
        "Key_Competencies",
        "Key_Tasks",
        "Key_Technologies"
    ]

    combined["Evidence_Coverage"] = (
        combined[evidence_fields]
        .fillna("")
        .apply(lambda column: column.str.strip().ne(""))
        .mean(axis=1)
    )

    combined = combined.sort_values(
        [
            "Personalized_Score",
            "Background_Score",
            "ONET_SOC_Code"
        ],
        ascending=[False, False, True]
    )

    return combined.head(top_k).reset_index(drop=True)


# --------------------------------------------------
# 3. MAIN EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--background",
        required=True,
        help="Professional experience and existing skills."
    )

    parser.add_argument(
        "--interests",
        required=True,
        help="Career interests and desired responsibilities."
    )

    parser.add_argument(
        "--interest-weight",
        type=float,
        default=INTEREST_WEIGHT
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--education",
        choices=list(
            career_readiness.CANDIDATE_EDUCATION.keys()
        ),
        default=None
    )

    args = parser.parse_args()

    if not 0 <= args.interest_weight <= 1:
        parser.error("Interest weight must be between 0 and 1.")

    if not args.background.strip() or not args.interests.strip():
        parser.error("Background and interests cannot be empty.")

    if not 1 <= args.top_k <= CANDIDATE_POOL:
        parser.error("Top-k must be between 1 and 50.")

    profiles = pd.read_csv(
        semantic_matcher.DATA_PATH,
        dtype={"ONET_SOC_Code": str}
    )

    print("Loading TF-IDF artifact...")

    tfidf_artifact = joblib.load(
        tfidf_matcher.MODEL_PATH
    )

    # Verify that the TF-IDF artifact uses the current corpus.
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

    print("\nAnalyzing professional background...")

    background_results = retrieve_occupations(
        args.background,
        tfidf_artifact,
        transformer,
        profiles
    )

    print("\nAnalyzing career interests...")

    interest_results = retrieve_occupations(
        args.interests,
        tfidf_artifact,
        transformer,
        profiles
    )

    results = personalize(
        background_results,
        interest_results,
        profiles,
        interest_weight=args.interest_weight,
        top_k=args.top_k
    )

    results = career_readiness.enrich_recommendations(
        recommendations=results,
        profiles=profiles,
        candidate_education=args.education
    )

    display_columns = [
        "Title",
        "Background_Rank",
        "Interest_Rank",
        "Personalized_Score",
        "Typical_Education",
        "BLS_Entry_Education",
        "Education_Alignment",
        "Projected_Growth",
        "Median_Annual_Wage",
        "Job Zone"
    ]

    display_columns = [
        column for column in display_columns
        if column in results.columns
    ]

    print("\n--- PERSONALIZED CAREER RECOMMENDATIONS ---")

    print(
        results[display_columns]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()