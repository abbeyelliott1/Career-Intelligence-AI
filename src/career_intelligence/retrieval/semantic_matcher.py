
import argparse
import hashlib
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


ROOT = PROJECT_ROOT

DATA_PATH = ROOT / "data" / "processed" / "occupation_profiles.csv"

ARTIFACT_PATH = (
    ROOT / "models" / "artifacts" / "occupation_embeddings.npz"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

FIELDS = {
    "Role": ["Title", "Description", "Alternative_Titles"],
    "Tasks": ["Key_Tasks", "Key_Work_Activities"],
    "Competencies": ["Key_Competencies"],
    "Technology": ["Key_Technologies"]
}

WEIGHTS = {
    "Role": 0.40,
    "Tasks": 0.25,
    "Competencies": 0.20,
    "Technology": 0.15
}


# --------------------------------------------------
# 1. DATASET VERSION CONTROL
# --------------------------------------------------

def dataset_fingerprint():
    """
    Generate a unique hash of the occupation dataset.
    Used to detect changes requiring new embeddings.
    """

    return hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()


# --------------------------------------------------
# 2. TEXT CHUNKING
# --------------------------------------------------

def split_text(model, text):
    """
    Split long occupational descriptions into smaller
    chunks to avoid exceeding the model's token limit.
    """

    tokens = model.tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunk_size = model.max_seq_length - 8

    if len(tokens) <= chunk_size:
        return [text]

    return [
        model.tokenizer.decode(
            tokens[i:i + chunk_size],
            skip_special_tokens=True
        )
        for i in range(0, len(tokens), chunk_size)
    ]


# --------------------------------------------------
# 3. GENERATE DOCUMENT EMBEDDINGS
# --------------------------------------------------

def embed_documents(model, documents):
    """
    Generate numerical embeddings for documents.
    Combine chunk embeddings into one normalized
    vector per document.
    """

    chunks = []
    owners = []

    for index, document in enumerate(documents):

        if not document.strip():
            continue

        for chunk in split_text(model, document):
            chunks.append(chunk)
            owners.append(index)

    dimension = model.get_sentence_embedding_dimension()

    vectors = np.zeros(
        (len(documents), dimension),
        dtype=np.float32
    )

    present = np.zeros(len(documents), dtype=bool)

    if not chunks:
        return vectors, present

    chunk_vectors = model.encode(
        chunks,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    for owner, vector in zip(owners, chunk_vectors):
        vectors[owner] += vector
        present[owner] = True

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    vectors /= np.maximum(norms, 1e-12)

    return vectors, present


# --------------------------------------------------
# 4. BUILD OCCUPATIONAL EMBEDDINGS
# --------------------------------------------------

def build_embeddings(model, profiles):

    embeddings = []
    availability = []

    for field, columns in FIELDS.items():

        print(f"\nGenerating {field} embeddings...")

        documents = (
            profiles[columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .tolist()
        )

        vectors, present = embed_documents(
            model,
            documents
        )

        embeddings.append(vectors)
        availability.append(present)

    ARTIFACT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        ARTIFACT_PATH,
        embeddings=np.stack(embeddings),
        availability=np.stack(availability),
        occupation_codes=profiles[
            "ONET_SOC_Code"
        ].to_numpy(dtype=str),
        fields=np.array(list(FIELDS)),
        model_name=np.array(MODEL_NAME),
        dataset_hash=np.array(dataset_fingerprint())
    )

    print("\n--- EMBEDDING GENERATION COMPLETE ---")
    print(f"Occupations: {len(profiles):,}")
    print(f"Saved embeddings: {ARTIFACT_PATH}")
    print(f"Embedding shape: {np.stack(embeddings).shape}")


# --------------------------------------------------
# 5. GENERATE CAREER RECOMMENDATIONS
# --------------------------------------------------

def recommend_careers(
    model,
    profiles,
    candidate,
    top_k=10
):

    with np.load(
        ARTIFACT_PATH,
        allow_pickle=False
    ) as artifact:

        if (
            artifact["dataset_hash"].item()
            != dataset_fingerprint()
        ):
            raise ValueError(
                "Dataset changed. Run again with --rebuild."
            )

        if artifact["model_name"].item() != MODEL_NAME:
            raise ValueError(
                "Model changed. Run again with --rebuild."
            )

        embeddings = artifact["embeddings"]
        availability = artifact["availability"]
        fields = artifact["fields"]

    # Generate candidate embedding
    candidate_vector, _ = embed_documents(
        model,
        [candidate]
    )

    scores = np.zeros(len(profiles))
    total_weights = np.zeros(len(profiles))

    component_scores = {}

    # Calculate similarity for each occupational component
    for index, field in enumerate(fields):

        field_scores = (
            embeddings[index] @ candidate_vector[0]
        )

        present = availability[index]

        weight = WEIGHTS[field]

        scores += field_scores * weight * present
        total_weights += weight * present

        component_scores[field] = np.where(
            present,
            field_scores,
            np.nan
        )

    # Normalize over available occupational information
    scores = scores / np.maximum(
        total_weights,
        1e-12
    )

    # Rank occupations by semantic similarity
    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in ranked_indices:

        occupation = profiles.iloc[idx]

        result = {
            "ONET_SOC_Code": occupation["ONET_SOC_Code"],
            "Title": occupation["Title"],
            "Semantic_Score": round(float(scores[idx]), 4)
        }

        for field in fields:

            result[field] = round(
                float(component_scores[field][idx]),
                4
            )

        results.append(result)

    return pd.DataFrame(results)


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        required=True,
        help="Natural language candidate profile."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate occupational embeddings."
    )

    args = parser.parse_args()

    if not args.profile.strip() or args.top_k < 1:
        parser.error(
            "Provide a nonempty profile and positive top-k."
        )

    profiles = pd.read_csv(
        DATA_PATH,
        dtype={"ONET_SOC_Code": str}
    )

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        model_kwargs={"use_safetensors": True}
    )

    if args.rebuild or not ARTIFACT_PATH.exists():
        build_embeddings(
            model,
            profiles
        )

    results = recommend_careers(
        model,
        profiles,
        args.profile,
        args.top_k
    )

    print("\n--- SEMANTIC CAREER RECOMMENDATIONS ---")

    print(
        results.to_string(index=False)
    )


if __name__ == "__main__":
    main()
