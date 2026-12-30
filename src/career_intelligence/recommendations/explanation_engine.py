"""Evidence-based explanations for personalized career recommendations."""

import math


def build_ranking_signal(
    rank: int | None,
    score: float,
    weight: float
) -> dict:
    """Describe an individual recommendation signal."""

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Ranking score must be between 0 and 1.")

    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Weight must be between 0 and 1.")

    if rank is not None and rank < 1:
        raise ValueError("Ranking position must be positive.")

    if rank is None and score != 0:
        raise ValueError("An unretrieved occupation must have zero score.")

    return {
        "rank": rank,
        "retrieved": rank is not None,
        "normalized_score": score,
        "weight": weight,
        "weighted_contribution": score * weight
    }


def explain_recommendation(
    background_rank: int | None,
    interest_rank: int | None,
    background_score: float,
    interest_score: float,
    interest_weight: float,
    personalized_score: float,
    evidence_coverage: float | None = None
) -> dict:
    """Explain a recommendation using actual model scores."""

    background = build_ranking_signal(
        rank=background_rank,
        score=background_score,
        weight=1 - interest_weight
    )

    interests = build_ranking_signal(
        rank=interest_rank,
        score=interest_score,
        weight=interest_weight
    )

    reconstructed_score = (
        background["weighted_contribution"]
        + interests["weighted_contribution"]
    )

    if not math.isclose(
        reconstructed_score,
        personalized_score,
        rel_tol=1e-8,
        abs_tol=1e-8
    ):
        raise ValueError(
            "Explanation contributions do not match "
            "the personalized recommendation score."
        )

    background_contribution = background[
        "weighted_contribution"
    ]

    interest_contribution = interests[
        "weighted_contribution"
    ]

    if math.isclose(
        background_contribution,
        interest_contribution,
        abs_tol=1e-8
    ):
        primary_signal = "balanced"

    elif background_contribution > interest_contribution:
        primary_signal = "background"

    else:
        primary_signal = "interests"

    return {
        "ranking_method": "Weighted rank-based fusion",
        "personalized_score": personalized_score,
        "background": background,
        "interests": interests,
        "primary_signal": primary_signal,
        "evidence_coverage": evidence_coverage,
        "score_is_probability": False
    }