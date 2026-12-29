import argparse
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = PROJECT_ROOT

DATA_PATH = ROOT / "data" / "processed" / "occupation_profiles.csv"

MODEL_DIR = ROOT / "models" / "artifacts"
MODEL_PATH = MODEL_DIR / "tfidf_matcher.joblib"


def train_model():
    """
    Fit the TF-IDF vectorizer on the occupational corpus
    and save the reusable retrieval model.
    """

    profiles = pd.read_csv(
        DATA_PATH,
        dtype={
            "ONET_SOC_Code": str,
            "SOC_Code": str
        }
    )

    documents = profiles["Occupation_Text"].fillna("")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_df=0.95,
        norm="l2",
        dtype=np.float32
    )

    occupation_vectors = vectorizer.fit_transform(documents)

    artifact = {
        "vectorizer": vectorizer,
        "occupation_vectors": occupation_vectors,
        "profiles": profiles
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print("\n--- TF-IDF MODEL TRAINED ---")
    print(f"Occupations: {occupation_vectors.shape[0]:,}")
    print(f"Vocabulary size: {occupation_vectors.shape[1]:,}")
    print(f"Saved model: {MODEL_PATH}")

    return artifact


def get_matching_terms(vectorizer, query_vector, occupation_vector):
    """
    Identify shared terms contributing most to
    cosine similarity.
    """

    contributions = (
        occupation_vector.multiply(query_vector).tocoo()
    )

    feature_names = vectorizer.get_feature_names_out()

    ranked = sorted(
        zip(contributions.col, contributions.data),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        feature_names[index]
        for index, weight in ranked[:5]
        if weight > 0
    ]


def recommend_careers(candidate_profile, artifact, top_k=10):

    vectorizer = artifact["vectorizer"]
    occupation_vectors = artifact["occupation_vectors"]
    profiles = artifact["profiles"]

    candidate_vector = vectorizer.transform(
        [candidate_profile]
    )

    if candidate_vector.nnz == 0:
        return pd.DataFrame()

    similarities = cosine_similarity(
        candidate_vector,
        occupation_vectors
    ).flatten()

    top_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for idx in top_indices:

        if similarities[idx] <= 0:
            continue

        occupation = profiles.iloc[idx]

        matched_terms = get_matching_terms(
            vectorizer,
            candidate_vector,
            occupation_vectors[idx]
        )

        results.append({
            "ONET_SOC_Code": occupation["ONET_SOC_Code"],
            "Title": occupation["Title"],
            "Similarity": round(float(similarities[idx]), 4),
            "Matching_Terms": ", ".join(matched_terms),
            "Typical_Education": occupation["Typical_Education"],
            "Job_Zone": occupation["Job Zone"]
        })

    return pd.DataFrame(results)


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
        help="Rebuild the TF-IDF model."
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if args.rebuild or not MODEL_PATH.exists():
        artifact = train_model()
    else:
        artifact = joblib.load(MODEL_PATH)

    results = recommend_careers(
        args.profile,
        artifact,
        top_k=args.top_k
    )

    if results.empty:
        print("No matching occupations found.")
    else:
        print("\n--- CAREER RECOMMENDATIONS ---")
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()