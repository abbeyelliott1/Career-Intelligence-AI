"""Question-aware evidence retrieval for career guidance."""

from career_intelligence.rag.evidence import (
    build_evidence_collection
)

from career_intelligence.rag.evidence_retriever import (
    retrieve_evidence
)


class RAGService:

    def __init__(self, career_service):

        self.career_service = career_service

    # ----------------------------------------------
    # 1. SELECT CANDIDATE OCCUPATIONS
    # ----------------------------------------------

    def collect_candidates(
        self,
        question,
        profile_recommendations=None,
        question_top_k=5
    ):

        question_candidates = (
            self.career_service.search_occupations(
                question=question,
                top_k=question_top_k
            )
        )

        candidates = {}

        # Occupations relevant to the current question.

        for occupation in question_candidates:

            code = occupation["occupation_code"]

            candidates[code] = {
                "occupation": occupation,
                "from_question": True,
                "from_profile": False
            }

        # Occupations from existing personalized
        # recommendations.

        for occupation in profile_recommendations or []:

            code = occupation["occupation_code"]

            if code in candidates:

                candidates[code]["from_profile"] = True

            else:

                candidates[code] = {
                    "occupation": occupation,
                    "from_question": False,
                    "from_profile": True
                }

        return list(candidates.values())

    # ----------------------------------------------
    # 2. RETRIEVE QUESTION-RELEVANT EVIDENCE
    # ----------------------------------------------

    def retrieve(
        self,
        question,
        profile_recommendations=None,
        question_top_k=5,
        evidence_top_k=6
    ):

        if not question.strip():

            raise ValueError(
                "A question is required."
            )

        candidates = self.collect_candidates(
            question=question,
            profile_recommendations=profile_recommendations,
            question_top_k=question_top_k
        )

        occupations = [
            candidate["occupation"]
            for candidate in candidates
        ]

        evidence = build_evidence_collection(
            occupations
        )

        retrieved = retrieve_evidence(
            question=question,
            evidence=evidence,
            encode=self.career_service.encode_evidence,
            top_k=evidence_top_k
        )

        return {
            "question": question,
            "candidate_occupations": [
                {
                    "occupation_code": (
                        candidate["occupation"][
                            "occupation_code"
                        ]
                    ),
                    "title": (
                        candidate["occupation"]["title"]
                    ),
                    "from_question": (
                        candidate["from_question"]
                    ),
                    "from_profile": (
                        candidate["from_profile"]
                    )
                }
                for candidate in candidates
            ],
            "evidence": [
                result.to_dict()
                for result in retrieved
            ],
            "metadata": {
                "candidate_count": len(candidates),
                "evidence_available": len(evidence),
                "evidence_retrieved": len(retrieved),
                "retrieval_method": (
                    "Hybrid occupation retrieval "
                    "and semantic evidence ranking"
                )
            }
        }