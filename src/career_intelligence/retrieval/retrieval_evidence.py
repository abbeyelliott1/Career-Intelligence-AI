"""Preserve evidence from lexical and semantic retrieval."""

import math

import pandas as pd


SEMANTIC_FIELDS = {
    "Role": "role",
    "Tasks": "tasks",
    "Competencies": "competencies",
    "Technology": "technology",
}


def optional_float(value):
    """Convert missing or non-finite values to None."""

    if value is None or pd.isna(value):
        return None

    number = float(value)

    return number if math.isfinite(number) else None


def optional_rank(value):
    """Convert ranking positions into nullable integers."""

    if value is None or pd.isna(value):
        return None

    return int(value)


def attach_retrieval_evidence(
    hybrid,
    lexical,
    semantic
):
    """Attach model evidence without modifying hybrid rankings."""

    lexical_by_code = {
        row["ONET_SOC_Code"]: row
        for row in lexical.to_dict("records")
    }

    semantic_by_code = {
        row["ONET_SOC_Code"]: row
        for row in semantic.to_dict("records")
    }

    evidence = []

    for row in hybrid.to_dict("records"):

        code = row["ONET_SOC_Code"]

        lex = lexical_by_code.get(code, {})
        sem = semantic_by_code.get(code, {})

        raw_terms = lex.get("Matching_Terms")

        terms = (
            list(dict.fromkeys(
                term.strip()
                for term in raw_terms.split(",")
                if term.strip()
            ))
            if isinstance(raw_terms, str)
            else []
        )

        evidence.append({
            "lexical_rank": optional_rank(
                row.get("TFIDF_Rank")
            ),

            "semantic_rank": optional_rank(
                row.get("Semantic_Rank")
            ),

            "lexical_similarity": optional_float(
                lex.get("Similarity")
            ),

            "matching_terms": terms,

            "semantic_similarity": optional_float(
                sem.get("Semantic_Score")
            ),

            "semantic_components": {
                label: optional_float(sem.get(field))
                for field, label in SEMANTIC_FIELDS.items()
            }
        })

    result = hybrid.copy()

    result["Retrieval_Evidence"] = evidence

    return result


def evidence_by_occupation(results):
    """Create an occupation-indexed evidence lookup."""

    if "Retrieval_Evidence" not in results.columns:
        return {}

    return dict(zip(
        results["ONET_SOC_Code"],
        results["Retrieval_Evidence"]
    ))