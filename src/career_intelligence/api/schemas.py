"""Request and response schemas for Career Intelligence AI."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator
)

from career_intelligence.recommendations import career_readiness


# --------------------------------------------------
# 1. REUSABLE INPUT TYPES
# --------------------------------------------------

ProfileText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=4000
    )
]

SkillTerm = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=300
    )
]

OccupationCode = Annotated[
    str,
    StringConstraints(
        pattern=r"^\d{2}-\d{4}\.\d{2}$"
    )
]


class APIRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------
# 2. REQUEST SCHEMAS
# --------------------------------------------------

class RecommendationRequest(APIRequest):

    background: ProfileText
    interests: ProfileText

    education: str | None = None

    interest_weight: float = Field(
        default=0.25,
        ge=0,
        le=1
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=50
    )

    @field_validator("education")
    @classmethod
    def validate_education(cls, value):

        if (
            value is not None
            and value not in career_readiness.CANDIDATE_EDUCATION
        ):
            raise ValueError(
                "Unsupported education level."
            )

        return value

class SkillNormalizationRequest(APIRequest):

    queries: list[SkillTerm] = Field(
        min_length=1,
        max_length=30
    )

    occupation_code: OccupationCode | None = None

    professional_background: ProfileText | None = None

    top_k: int = Field(
        default=5,
        ge=1,
        le=30
    )

    @model_validator(mode="after")
    def validate_context(self):

        if (
            self.occupation_code
            and self.professional_background
        ):
            raise ValueError(
                "Choose either occupational context "
                "or professional background."
            )

        return self

class SkillAssessmentRequest(APIRequest):

    occupation_code: OccupationCode

    reported_skills: list[SkillTerm] = Field(
        default_factory=list,
        max_length=100
    )

    learning_goals: list[SkillTerm] = Field(
        default_factory=list,
        max_length=100
    )

    top_n: int = Field(
        default=10,
        ge=1,
        le=50
    )


class ProfileAnalysisRequest(RecommendationRequest):

    skill_queries: list[SkillTerm] = Field(
        default_factory=list,
        max_length=30
    )

    reported_skills: list[SkillTerm] = Field(
        default_factory=list,
        max_length=100
    )

    learning_goals: list[SkillTerm] = Field(
        default_factory=list,
        max_length=100
    )

    target_occupation: OccupationCode | None = None

    context_occupation: OccupationCode | None = None

class SemanticComponents(BaseModel):

    role: float | None = None
    tasks: float | None = None
    competencies: float | None = None
    technology: float | None = None


class RetrievalEvidence(BaseModel):

    lexical_rank: int | None = None
    semantic_rank: int | None = None

    lexical_similarity: float | None = None

    matching_terms: list[str] = Field(
        default_factory=list
    )

    semantic_similarity: float | None = None

    semantic_components: SemanticComponents

class RankingSignal(BaseModel):

    rank: int | None = None
    retrieved: bool

    normalized_score: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)

    weighted_contribution: float = Field(
        ge=0,
        le=1
    )

    retrieval_evidence: RetrievalEvidence | None = None


class RecommendationExplanation(BaseModel):

    ranking_method: str

    personalized_score: float = Field(
        ge=0,
        le=1
    )

    background: RankingSignal
    interests: RankingSignal

    primary_signal: Literal[
        "background",
        "interests",
        "balanced"
    ]

    evidence_coverage: float | None = None

    score_is_probability: Literal[False] = False
# --------------------------------------------------
# 3. RECOMMENDATION RESPONSE
# --------------------------------------------------

class CareerRecommendation(BaseModel):

    occupation_code: str
    title: str

    background_rank: int | None = None
    interest_rank: int | None = None

    personalized_score: float
    evidence_coverage: float | None = None

    typical_education: str | None = None
    bls_entry_education: str | None = None
    education_alignment: str | None = None

    projected_growth: float | None = None
    median_annual_wage: float | None = None
    job_zone: float | None = None

    key_competencies: str | None = None
    key_tasks: str | None = None
    key_technologies: str | None = None

    explanation: RecommendationExplanation | None = None

class RecommendationResponse(BaseModel):

    recommendations: list[CareerRecommendation]


# --------------------------------------------------
# 4. SKILL ANALYSIS RESPONSES
# --------------------------------------------------

class CompetencySuggestion(BaseModel):

    query: str

    occupation_context: str | None = None

    context_mode: Literal[
        "activity_only",
        "occupation",
        "professional_background"
    ] = "activity_only"

    requires_confirmation: bool

    suggestions: list[dict[str, Any]]

class SkillNormalizationResponse(BaseModel):

    competency_suggestions: list[CompetencySuggestion]


class AssessmentSection(BaseModel):

    data_available: bool

    reported_or_learning: list[dict[str, Any]]

    priority_to_assess: list[dict[str, Any]]


class SkillAssessmentResponse(BaseModel):

    occupation_code: str
    title: str

    competencies: AssessmentSection
    technologies: AssessmentSection


# --------------------------------------------------
# 5. COMPLETE PROFILE RESPONSE
# --------------------------------------------------

class AnalysisMetadata(BaseModel):

    ranking_method: str
    interest_weight: float

    occupations_available: int
    competency_concepts_available: int

    score_is_probability: bool


class ProfileAnalysisResponse(BaseModel):

    recommendations: list[CareerRecommendation]

    competency_suggestions: list[CompetencySuggestion]

    skill_assessment: SkillAssessmentResponse | None

    metadata: AnalysisMetadata


# --------------------------------------------------
# 6. SERVICE HEALTH RESPONSE
# --------------------------------------------------

class HealthResponse(BaseModel):

    status: str
    occupations_available: int
    competency_concepts_available: int