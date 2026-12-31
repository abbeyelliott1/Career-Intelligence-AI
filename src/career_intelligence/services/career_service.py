"""Unified service layer for Career Intelligence AI."""

"""Unified service layer for Career Intelligence AI."""

import json
from threading import RLock

import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer
from career_intelligence.skills import profile_context

from career_intelligence.retrieval import (
    tfidf_matcher,
    semantic_matcher,
    retrieval_evidence,
)

from career_intelligence.recommendations import (
    personalized_matcher,
    career_readiness,
    explanation_engine,
)

from career_intelligence.skills import (
    skill_normalizer,
    contextual_skill_normalizer,
    skill_gap_analyzer,
)


def to_records(frame):
    """Convert a DataFrame into JSON-compatible records."""

    return json.loads(
        frame.to_json(orient="records")
    )


def clean_terms(terms):
    """Validate and deduplicate user-provided skill terms."""

    if isinstance(terms, str):
        raise ValueError("Provide skills as a list of strings.")

    cleaned = []

    for term in terms:

        if not isinstance(term, str):
            raise ValueError("Skill terms must be strings.")

        term = term.strip()

        if term and term not in cleaned:
            cleaned.append(term)

    return cleaned


class CareerService:

    """Coordinate career recommendation and skill analysis."""

    def __init__(self):

        print("Initializing Career Intelligence Service...")

        self._lock = RLock()

        # Load occupation profiles.
        self.profiles = pd.read_csv(
            semantic_matcher.DATA_PATH,
            dtype={"ONET_SOC_Code": str}
        )

        if not self.profiles["ONET_SOC_Code"].is_unique:
            raise ValueError(
                "Occupation identifiers must be unique."
            )

        self.occupation_codes = set(
            self.profiles["ONET_SOC_Code"]
        )

        # Load the existing TF-IDF model.
        print("Loading TF-IDF artifact...")

        self.tfidf_artifact = joblib.load(
            tfidf_matcher.MODEL_PATH
        )

        # Ensure lexical and semantic models use
        # the same occupation corpus.
        comparison_columns = [
            "ONET_SOC_Code",
            "Occupation_Text"
        ]

        pd.testing.assert_frame_equal(
            self.tfidf_artifact["profiles"][
                comparison_columns
            ].reset_index(drop=True),
            self.profiles[
                comparison_columns
            ].reset_index(drop=True),
            check_dtype=False
        )

        # Load a shared transformer.
        print("Loading semantic model...")

        self.transformer = SentenceTransformer(
            semantic_matcher.MODEL_NAME,
            device="cpu",
            model_kwargs={"use_safetensors": True}
        )

        # Load competency normalization resources.
        print("Loading competency catalog...")

        self.competency_catalog = (
            skill_normalizer.load_catalog(
                "competency"
            )
        )

        self.competency_embeddings = (
            skill_normalizer.load_embeddings(
                self.transformer,
                self.competency_catalog,
                "competency"
            )
        )

        # Load contextual occupation relevance.
        print("Loading occupational context...")

        self.context_index = (
            contextual_skill_normalizer.load_context_index()
        )

        print("Career Intelligence Service ready.")

    # --------------------------------------------------
    # 1. PERSONALIZED CAREER RECOMMENDATIONS
    # --------------------------------------------------

    def recommend(
        self,
        background,
        interests,
        education=None,
        interest_weight=0.25,
        top_k=10
    ):

        if not background.strip():
            raise ValueError("Background cannot be empty.")

        if not interests.strip():
            raise ValueError("Interests cannot be empty.")

        if not 0 <= interest_weight <= 1:
            raise ValueError(
                "Interest weight must be between 0 and 1."
            )

        if not 1 <= top_k <= personalized_matcher.CANDIDATE_POOL:
            raise ValueError("Invalid top_k value.")

        if (
            education is not None
            and education not in career_readiness.CANDIDATE_EDUCATION
        ):
            raise ValueError("Unknown education level.")

        # Serialize access to the shared transformer.
        with self._lock:

            background_results = (
                personalized_matcher.retrieve_occupations(
                    background,
                    self.tfidf_artifact,
                    self.transformer,
                    self.profiles
                )
            )

            interest_results = (
                personalized_matcher.retrieve_occupations(
                    interests,
                    self.tfidf_artifact,
                    self.transformer,
                    self.profiles
                )
            )

        recommendations = personalized_matcher.personalize(
            background_results,
            interest_results,
            self.profiles,
            interest_weight=interest_weight,
            top_k=top_k
        )

        recommendations = (
            career_readiness.enrich_recommendations(
                recommendations=recommendations,
                profiles=self.profiles,
                candidate_education=education
            )
        )

        # Establish a consistent interface for the API.
                # Establish a consistent interface for the API.
        output_columns = {
            "ONET_SOC_Code": "occupation_code",
            "Title": "title",
            "Background_Rank": "background_rank",
            "Interest_Rank": "interest_rank",
            "Background_Score": "_background_score",
            "Interest_Score": "_interest_score",
            "Personalized_Score": "personalized_score",
            "Evidence_Coverage": "evidence_coverage",
            "Typical_Education": "typical_education",
            "BLS_Entry_Education": "bls_entry_education",
            "Education_Alignment": "education_alignment",
            "Projected_Growth": "projected_growth",
            "Median_Annual_Wage": "median_annual_wage",
            "Job Zone": "job_zone",
            "Key_Competencies": "key_competencies",
            "Key_Tasks": "key_tasks",
            "Key_Technologies": "key_technologies"
        }

        recommendations = recommendations.reindex(
            columns=list(output_columns)
        ).rename(columns=output_columns)

        records = to_records(recommendations)

        background_evidence = (
            retrieval_evidence.evidence_by_occupation(
                background_results
            )
        )

        interest_evidence = (
            retrieval_evidence.evidence_by_occupation(
                interest_results
            )
        )

        # Generate explanations using actual model signals.
        for record in records:

            record["explanation"] = (
                explanation_engine.explain_recommendation(
                    background_rank=record["background_rank"],
                    interest_rank=record["interest_rank"],
                    background_score=record.pop("_background_score"),
                    interest_score=record.pop("_interest_score"),
                    interest_weight=interest_weight,
                    personalized_score=record[
                        "personalized_score"
                    ],
                    evidence_coverage=record[
                        "evidence_coverage"
                    ]
                )
            )
            
            # Attach the underlying retrieval evidence.
            code = record["occupation_code"]

            record["explanation"]["background"][
                "retrieval_evidence"
            ] = background_evidence.get(code)

            record["explanation"]["interests"][
                "retrieval_evidence"
            ] = interest_evidence.get(code)

        return records

    # --------------------------------------------------
    # 2. CONTEXTUAL COMPETENCY NORMALIZATION
    # --------------------------------------------------

    def search_occupations(
        self,
        question,
        top_k=5
    ):
        """Retrieve occupations relevant to a question."""

        question = question.strip()

        if not question:

            raise ValueError(
                "A question is required."
            )

        if not 1 <= top_k <= personalized_matcher.CANDIDATE_POOL:

            raise ValueError(
                "Invalid top_k value."
            )

        with self._lock:

            question_results = (
                personalized_matcher.retrieve_occupations(
                    question,
                    self.tfidf_artifact,
                    self.transformer,
                    self.profiles
                )
            )

        # Reuse the existing occupation metadata assembly.
        # Both inputs contain the same question results,
        # so no separate personalization signal is added.

        candidates = personalized_matcher.personalize(
            question_results,
            question_results,
            self.profiles,
            interest_weight=0.5,
            top_k=top_k
        )

        candidates = (
            career_readiness.enrich_recommendations(
                recommendations=candidates,
                profiles=self.profiles,
                candidate_education=None
            )
        )

        # Return occupational facts only.
        # These are not personalized career match scores.

        output_columns = {
            "ONET_SOC_Code": "occupation_code",
            "Title": "title",
            "Typical_Education": "typical_education",
            "BLS_Entry_Education": "bls_entry_education",
            "Projected_Growth": "projected_growth",
            "Median_Annual_Wage": "median_annual_wage",
            "Key_Competencies": "key_competencies",
            "Key_Tasks": "key_tasks",
            "Key_Technologies": "key_technologies"
        }

        candidates = candidates.reindex(
            columns=list(output_columns)
        ).rename(columns=output_columns)

        return to_records(candidates)


    def encode_evidence(self, documents):
        """Encode evidence using the shared transformer."""

        with self._lock:

            vectors, _ = (
                semantic_matcher.embed_documents(
                    self.transformer,
                    documents
                )
            )

        return vectors
    
    def suggest_competencies(
        self,
        queries,
        occupation_code=None,
        top_k=5,
        professional_background=None
    ):

        queries = clean_terms(queries)

        professional_background = (
            professional_background or ""
        ).strip()

        if not 1 <= top_k <= 30:
            raise ValueError("Invalid top_k value.")

        if (
            occupation_code is not None
            and occupation_code not in self.occupation_codes
        ):
            raise ValueError("Unknown occupation code.")

        # Prevent combining two context strategies
        # until their combined performance is evaluated.
        if occupation_code and professional_background:
            raise ValueError(
                "Choose either occupational context "
                "or professional background."
            )

        if not queries:
            return []

        # Identify the normalization strategy.
        if professional_background:
            context_mode = "professional_background"

        elif occupation_code:
            context_mode = "occupation"

        else:
            context_mode = "activity_only"

        # Generate query embeddings.
        with self._lock:

            if professional_background:

                contextual_queries = [
                    profile_context.build_contextual_query(
                        query,
                        professional_background
                    )
                    for query in queries
                ]

                # Embed original and contextualized
                # queries in a single batch.
                all_vectors, _ = (
                    semantic_matcher.embed_documents(
                        self.transformer,
                        queries + contextual_queries
                    )
                )

                count = len(queries)

                activity_vectors = all_vectors[:count]
                contextual_vectors = all_vectors[count:]

                vectors = (
                    profile_context.blend_query_embeddings(
                        activity_vectors,
                        contextual_vectors,
                        context_weight=(
                            profile_context.DEFAULT_CONTEXT_WEIGHT
                        )
                    )
                )

            else:

                vectors, _ = (
                    semantic_matcher.embed_documents(
                        self.transformer,
                        queries
                    )
                )

        suggestions = []

        for query, vector in zip(queries, vectors):

            ranked = (
                contextual_skill_normalizer
                .rank_contextual_concepts(
                    query=query,
                    query_vector=vector,
                    catalog=self.competency_catalog,
                    embeddings=self.competency_embeddings,
                    context_index=self.context_index,
                    occupation_code=occupation_code,
                    top_k=top_k
                )
            )

            suggestions.append({
                "query": query,
                "occupation_context": occupation_code,
                "context_mode": context_mode,
                "requires_confirmation": True,
                "suggestions": to_records(ranked)
            })

        return suggestions

    # --------------------------------------------------
    # 3. OCCUPATIONAL SKILL ASSESSMENT
    # --------------------------------------------------

    @staticmethod
    def summarize_assessment(frame, top_n):

        if frame.empty:
            return {
                "data_available": False,
                "reported_or_learning": [],
                "priority_to_assess": []
            }

        identified = frame[
            frame["Status"].ne("Not assessed")
        ]

        unassessed = frame[
            frame["Status"].eq("Not assessed")
        ].head(top_n)

        return {
            "data_available": True,
            "reported_or_learning": to_records(
                identified
            ),
            "priority_to_assess": to_records(
                unassessed
            )
        }

    def assess_skills(
        self,
        occupation_code,
        reported_skills,
        learning_goals=None,
        top_n=10
    ):

        if not 1 <= top_n <= 50:
            raise ValueError("Invalid top_n value.")

        reported_skills = clean_terms(reported_skills)

        learning_goals = clean_terms(
            learning_goals
            if learning_goals is not None else []
        )

        occupation = skill_gap_analyzer.find_occupation(
            occupation_code
        )

        code = occupation["ONET_SOC_Code"]

        competencies = (
            skill_gap_analyzer.analyze_competencies(
                code,
                reported_skills,
                learning_goals
            )
        )

        technologies = (
            skill_gap_analyzer.analyze_technologies(
                code,
                reported_skills,
                learning_goals
            )
        )

        return {
            "occupation_code": code,
            "title": occupation["Title"],
            "competencies": self.summarize_assessment(
                competencies,
                top_n
            ),
            "technologies": self.summarize_assessment(
                technologies,
                top_n
            )
        }

    # --------------------------------------------------
    # 4. END-TO-END PROFILE ANALYSIS
    # --------------------------------------------------

    def analyze_profile(
        self,
        background,
        interests,
        education=None,
        skill_queries=None,
        reported_skills=None,
        learning_goals=None,
        target_occupation=None,
        context_occupation=None,
        interest_weight=0.25,
        top_k=10
    ):

        recommendations = self.recommend(
            background=background,
            interests=interests,
            education=education,
            interest_weight=interest_weight,
            top_k=top_k
        )
        

        suggestions = self.suggest_competencies(
            queries=(
                skill_queries
                if skill_queries is not None else []
            ),
            occupation_code=context_occupation
        )

        assessment = None

        if target_occupation is not None:

            assessment = self.assess_skills(
                occupation_code=target_occupation,
                reported_skills=(
                    reported_skills
                    if reported_skills is not None else []
                ),
                learning_goals=learning_goals
            )

        return {
            "recommendations": recommendations,
            "competency_suggestions": suggestions,
            "skill_assessment": assessment,
            "metadata": {
                "ranking_method": (
                    "Hybrid retrieval and personalized reranking"
                ),
                "interest_weight": interest_weight,
                "occupations_available": len(self.profiles),
                "competency_concepts_available": len(
                    self.competency_catalog
                ),
                "score_is_probability": False
            }
        }