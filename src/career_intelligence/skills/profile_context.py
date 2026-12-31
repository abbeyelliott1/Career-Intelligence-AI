"""Candidate profile-aware semantic interpretation."""

import numpy as np


DEFAULT_CONTEXT_WEIGHT = 0.65


def build_contextual_query(
    activity: str,
    professional_background: str
) -> str:
    """Associate an activity with professional context."""

    activity = activity.strip()
    professional_background = professional_background.strip()

    if not activity:
        raise ValueError("Activity cannot be empty.")

    if not professional_background:
        return activity

    return (
        f"Activity: {activity}. "
        f"Professional background: {professional_background}"
    )


def blend_query_embeddings(
    activity_embeddings,
    contextual_embeddings,
    context_weight=DEFAULT_CONTEXT_WEIGHT
):
    """Combine activity-only and context-aware embeddings."""

    if not 0 <= context_weight <= 1:
        raise ValueError(
            "Context weight must be between 0 and 1."
        )

    activity_embeddings = np.asarray(
        activity_embeddings,
        dtype=np.float32
    )

    contextual_embeddings = np.asarray(
        contextual_embeddings,
        dtype=np.float32
    )

    if activity_embeddings.shape != contextual_embeddings.shape:
        raise ValueError(
            "Embedding dimensions must match."
        )

    combined = (
        (1 - context_weight) * activity_embeddings
        + context_weight * contextual_embeddings
    )

    norms = np.linalg.norm(
        combined,
        axis=-1,
        keepdims=True
    )

    combined = combined / np.maximum(
        norms,
        1e-12
    )

    return combined