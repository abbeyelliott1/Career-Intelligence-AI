import pandas as pd


def prepare_ranking(results, model_name):

    if results.empty:
        return pd.DataFrame(columns=[
            "ONET_SOC_Code",
            f"{model_name}_Title",
            f"{model_name}_Rank"
        ])

    ranking = results[
        ["ONET_SOC_Code", "Title"]
    ].copy()

    ranking = ranking.drop_duplicates(
        "ONET_SOC_Code"
    ).reset_index(drop=True)

    ranking[f"{model_name}_Rank"] = (
        ranking.index + 1
    )

    return ranking.rename(columns={
        "Title": f"{model_name}_Title"
    })


def fuse_rankings(
    tfidf_results,
    semantic_results,
    top_k=10,
    rrf_k=60
):

    tfidf = prepare_ranking(
        tfidf_results,
        "TFIDF"
    )

    semantic = prepare_ranking(
        semantic_results,
        "Semantic"
    )

    combined = tfidf.merge(
        semantic,
        on="ONET_SOC_Code",
        how="outer",
        validate="one_to_one"
    )

    combined["Title"] = (
        combined["TFIDF_Title"]
        .combine_first(combined["Semantic_Title"])
    )

    # Calculate reciprocal rank contributions
    combined["TFIDF_Contribution"] = (
        1 / (rrf_k + combined["TFIDF_Rank"])
    ).fillna(0)

    combined["Semantic_Contribution"] = (
        1 / (rrf_k + combined["Semantic_Rank"])
    ).fillna(0)

    combined["Hybrid_Score"] = (
        combined["TFIDF_Contribution"]
        + combined["Semantic_Contribution"]
    )

    combined["Best_Rank"] = combined[
        ["TFIDF_Rank", "Semantic_Rank"]
    ].min(axis=1)

    # Rank by combined score, using individual rank
    # and occupation code as deterministic tie breakers
    combined = combined.sort_values(
        [
            "Hybrid_Score",
            "Best_Rank",
            "ONET_SOC_Code"
        ],
        ascending=[False, True, True]
    )

    return combined[
        [
            "ONET_SOC_Code",
            "Title",
            "Hybrid_Score",
            "TFIDF_Rank",
            "Semantic_Rank"
        ]
    ].head(top_k).reset_index(drop=True)