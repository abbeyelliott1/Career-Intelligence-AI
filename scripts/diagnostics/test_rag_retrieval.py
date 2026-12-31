from career_intelligence.services.career_service import (
    CareerService
)

from career_intelligence.services.rag_service import (
    RAGService
)


def main():

    career_service = CareerService()

    rag_service = RAGService(
        career_service
    )

    print("\nGenerating professional recommendations...")

    recommendations = career_service.recommend(
        background=(
            "I have early-career experience in Python, "
            "SQL, Google Cloud Platform, data engineering, "
            "analytics and business stakeholders."
        ),
        interests=(
            "I want customer-facing technical work, "
            "AI consulting and solution design."
        ),
        education="bachelors",
        top_k=5
    )

    questions = [
        "What technologies should I learn to become a data scientist?",

        "What is the salary and employment outlook for software developers?",

        "What education is required to become a registered nurse?"
    ]

    for question in questions:

        print("\n" + "=" * 70)

        print(f"\nQUESTION: {question}")

        result = rag_service.retrieve(
            question=question,
            profile_recommendations=recommendations,
            question_top_k=5,
            evidence_top_k=6
        )

        print("\n--- CANDIDATE OCCUPATIONS ---")

        for candidate in result["candidate_occupations"]:

            print(
                candidate["title"],
                "| Question:",
                candidate["from_question"],
                "| Profile:",
                candidate["from_profile"]
            )

        print("\n--- RETRIEVED EVIDENCE ---")

        for evidence in result["evidence"]:

            print(
                f"\nRank: {evidence['rank']}"
                f" | Similarity: "
                f"{evidence['similarity']:.4f}"
            )

            print(
                f"Source: {evidence['source']}"
                f" | Topic: {evidence['topic']}"
            )

            print(
                f"Occupation: "
                f"{evidence['occupation_title']}"
            )

            print(evidence["text"])

        print("\n--- RETRIEVAL METADATA ---")

        print(result["metadata"])

        assert result["evidence"], (
            "No evidence retrieved."
        )

    print("\nRAG RETRIEVAL SMOKE TEST PASSED")


if __name__ == "__main__":

    main()