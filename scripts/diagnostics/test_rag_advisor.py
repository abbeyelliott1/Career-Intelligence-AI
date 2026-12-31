from career_intelligence.services.career_service import (
    CareerService
)

from career_intelligence.services.rag_service import (
    RAGService
)

from career_intelligence.rag.context_builder import (
    build_advisor_context
)

from career_intelligence.rag.gemini_advisor import (
    GeminiAdvisor
)


def main():

    career_service = CareerService()

    rag_service = RAGService(
        career_service
    )

    advisor = GeminiAdvisor.from_environment()

    # Synthetic professional profile for testing.

    profile = {
        "background": (
            "An early-career data engineer with experience "
            "in Python, SQL, cloud computing and analytics."
        ),
        "interests": (
            "Machine learning, AI consulting "
            "and technical solution design."
        ),
        "education": "bachelors",
        "reported_skills": [
            "Python",
            "SQL",
            "Data Engineering"
        ],
        "learning_goals": [
            "Machine Learning",
            "Statistical Analysis"
        ]
    }

    print("\nGenerating career recommendations...")

    recommendations = career_service.recommend(
        background=profile["background"],
        interests=profile["interests"],
        education=profile["education"],
        top_k=5
    )

    question = (
        "Based on my background, what technologies "
        "and competencies should I develop to "
        "transition into data science?"
    )

    print("\nRetrieving occupational evidence...")

    retrieval = rag_service.retrieve(
        question=question,
        profile_recommendations=recommendations,
        question_top_k=5,
        evidence_top_k=6
    )

    print("\nBuilding grounded context...")

    context = build_advisor_context(
        retrieval_result=retrieval,
        profile=profile
    )

    print("\nGenerating Gemini response...")

    result = advisor.answer(context)

    print("\n--- QUESTION ---")

    print(question)

    print("\n--- ADVISOR RESPONSE ---")

    print(result["answer"])

    print("\n--- SOURCE REFERENCES ---")

    for source in result["sources"]:

        print(
            f"[{source['reference']}] "
            f"{source['source']} | "
            f"{source['occupation_title']} | "
            f"{source['topic']}"
        )

        print(source["text"])
        print()

    print("\n--- VALIDATION ---")

    print("Model:", result["model"])

    print("Status:", result["status"])

    print(
        "Citations:",
        result["citation_validation"]
    )

    assert result["status"] == "generated", (
        "Advisor response was not successfully generated."
    )

    print("\nEND-TO-END RAG SMOKE TEST PASSED")


if __name__ == "__main__":

    main()