import argparse
import hashlib
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from career_intelligence.retrieval.semantic_matcher import embed_documents

ROOT = PROJECT_ROOT

CATALOG_PATH = (
    ROOT / "data" / "processed"
    / "skill_concept_catalog.csv"
)

MODEL_DIR = ROOT / "models" / "artifacts"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 1. LOAD CONCEPT CATALOG
# --------------------------------------------------

def load_catalog(concept_type):

    catalog = pd.read_csv(
        CATALOG_PATH,
        dtype={"Concept_ID": str}
    )

    catalog = catalog[
        catalog["Concept_Type"].eq(concept_type)
    ].copy()

    catalog = catalog.sort_values(
        "Concept_ID"
    ).reset_index(drop=True)

    if catalog.empty:
        raise ValueError(
            f"No concepts found for {concept_type}."
        )

    if not catalog["Concept_ID"].is_unique:
        raise ValueError(
            "Duplicate concept identifiers found."
        )

    return catalog


def catalog_fingerprint(catalog):

    content = catalog[
        ["Concept_ID", "Search_Text"]
    ].to_csv(index=False)

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 2. BUILD CONCEPT EMBEDDINGS
# --------------------------------------------------

def build_concept_embeddings(
    model,
    catalog,
    artifact_path
):

    documents = (
        catalog["Search_Text"]
        .fillna("")
        .tolist()
    )

    print(
        f"Generating embeddings for "
        f"{len(documents):,} concepts..."
    )

    embeddings, present = embed_documents(
        model,
        documents
    )

    if not present.all():
        raise ValueError(
            "Some concepts have no searchable text."
        )

    artifact_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        artifact_path,
        embeddings=embeddings,
        concept_ids=catalog[
            "Concept_ID"
        ].to_numpy(dtype=str),
        catalog_hash=np.array(
            catalog_fingerprint(catalog)
        ),
        model_name=np.array(MODEL_NAME)
    )

    print(f"Saved concept embeddings: {artifact_path}")
    print(f"Embedding shape: {embeddings.shape}")

    return embeddings


# --------------------------------------------------
# 3. LOAD EXISTING EMBEDDINGS
# --------------------------------------------------

def load_embeddings(
    model,
    catalog,
    concept_type,
    rebuild=False
):

    artifact_path = (
        MODEL_DIR
        / f"skill_concepts_{concept_type}.npz"
    )

    if rebuild or not artifact_path.exists():

        return build_concept_embeddings(
            model,
            catalog,
            artifact_path
        )

    with np.load(
        artifact_path,
        allow_pickle=False
    ) as artifact:

        if (
            artifact["catalog_hash"].item()
            != catalog_fingerprint(catalog)
        ):
            raise ValueError(
                "Concept catalog changed. "
                "Run again with --rebuild."
            )

        if artifact["model_name"].item() != MODEL_NAME:
            raise ValueError(
                "Embedding model changed. "
                "Run again with --rebuild."
            )

        if not np.array_equal(
            artifact["concept_ids"],
            catalog["Concept_ID"].to_numpy(dtype=str)
        ):
            raise ValueError(
                "Concept identifiers do not match."
            )

        return artifact["embeddings"]


# --------------------------------------------------
# 4. SEMANTIC CONCEPT NORMALIZATION
# --------------------------------------------------

def normalize_text(value):

    return " ".join(
        str(value).casefold().split()
    )


def rank_concepts(
    query,
    query_vector,
    catalog,
    embeddings,
    top_k=5
):

    # Already normalized embeddings allow cosine
    # similarity to be calculated as a dot product.
    scores = embeddings @ query_vector

    results = catalog[
        [
            "Concept_ID",
            "Label",
            "Concept_Type",
            "Feature_Type"
        ]
    ].copy()

    results["Semantic_Similarity"] = scores

    # Prefer direct standardized label matches
    normalized_query = normalize_text(query)

    results["Exact_Match"] = (
        results["Label"]
        .apply(normalize_text)
        .eq(normalized_query)
    )

    results = results.sort_values(
        [
            "Exact_Match",
            "Semantic_Similarity",
            "Concept_ID"
        ],
        ascending=[False, False, True]
    )

    results["Match_Type"] = np.where(
        results["Exact_Match"],
        "Exact label",
        "Semantic suggestion"
    )

    return results.head(top_k).reset_index(drop=True)


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        action="append",
        required=True
    )

    parser.add_argument(
        "--kind",
        choices=[
            "competency",
            "technology",
            "task"
        ],
        default="competency"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--rebuild",
        action="store_true"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("Top-k must be positive.")

    if any(not query.strip() for query in args.query):
        parser.error("Queries must not be empty.")

    catalog = load_catalog(args.kind)

    print(
        f"\nConcept type: {args.kind}"
    )

    print(
        f"Unique concepts: {len(catalog):,}"
    )

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        model_kwargs={"use_safetensors": True}
    )

    embeddings = load_embeddings(
        model,
        catalog,
        args.kind,
        rebuild=args.rebuild
    )

    # Generate all query embeddings in one batch
    query_vectors, _ = embed_documents(
        model,
        args.query
    )

    for query, query_vector in zip(
        args.query,
        query_vectors
    ):

        results = rank_concepts(
            query,
            query_vector,
            catalog,
            embeddings,
            args.top_k
        )

        print(f"\n--- INPUT: {query} ---")

        print(
            results[
                [
                    "Label",
                    "Feature_Type",
                    "Semantic_Similarity",
                    "Match_Type"
                ]
            ]
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()