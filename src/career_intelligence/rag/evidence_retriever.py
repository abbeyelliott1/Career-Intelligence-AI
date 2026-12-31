from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from career_intelligence.rag.evidence import (
    EvidenceChunk
)


# --------------------------------------------------
# 1. RETRIEVAL RESULT
# --------------------------------------------------

@dataclass(frozen=True)
class RetrievedEvidence:

    evidence: EvidenceChunk
    similarity: float
    rank: int

    def to_dict(self):

        return {
            **self.evidence.to_dict(),
            "similarity": self.similarity,
            "rank": self.rank
        }


# --------------------------------------------------
# 2. VECTOR NORMALIZATION
# --------------------------------------------------

def normalize_embeddings(embeddings):

    vectors = np.asarray(
        embeddings,
        dtype=np.float64
    )

    if vectors.ndim != 2:

        raise ValueError(
            "Embeddings must be a two-dimensional array."
        )

    if not np.isfinite(vectors).all():

        raise ValueError(
            "Embeddings contain invalid values."
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):

        raise ValueError(
            "Zero-length embeddings cannot be normalized."
        )

    return vectors / norms


# --------------------------------------------------
# 3. SEMANTIC EVIDENCE RETRIEVAL
# --------------------------------------------------

def retrieve_evidence(
    question: str,
    evidence: Sequence[EvidenceChunk],
    encode: Callable[[list[str]], np.ndarray],
    top_k: int = 6
) -> list[RetrievedEvidence]:

    question = question.strip()

    if not question:

        raise ValueError(
            "A question is required."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 50
    ):

        raise ValueError(
            "top_k must be between 1 and 50."
        )

    if not evidence:

        return []

    # Embed the question and evidence together.

    documents = [
        question,
        *[
            chunk.search_text
            for chunk in evidence
        ]
    ]

    embeddings = normalize_embeddings(
        encode(documents)
    )

    if len(embeddings) != len(documents):

        raise ValueError(
            "Unexpected number of generated embeddings."
        )

    query_vector = embeddings[0]

    evidence_vectors = embeddings[1:]

    # Cosine similarity between the question
    # and each occupational evidence chunk.

    similarities = np.clip(
        evidence_vectors @ query_vector,
        -1.0,
        1.0
    )

    # Stable sorting ensures deterministic ordering
    # when evidence chunks receive identical scores.

    ranked_indices = sorted(
        range(len(evidence)),
        key=lambda index: (
            -similarities[index],
            evidence[index].evidence_id
        )
    )

    results = []

    for rank, index in enumerate(
        ranked_indices[:top_k],
        start=1
    ):

        results.append(
            RetrievedEvidence(
                evidence=evidence[index],
                similarity=float(
                    similarities[index]
                ),
                rank=rank
            )
        )

    return results