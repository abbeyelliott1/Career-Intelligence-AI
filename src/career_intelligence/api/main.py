"""FastAPI backend for Career Intelligence AI."""

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    HTTPException,
    Request
)

from fastapi.middleware.cors import CORSMiddleware

from career_intelligence.services.career_service import (
    CareerService
)

from career_intelligence.api.schemas import (
    RecommendationRequest,
    RecommendationResponse,
    SkillNormalizationRequest,
    SkillNormalizationResponse,
    SkillAssessmentRequest,
    SkillAssessmentResponse,
    ProfileAnalysisRequest,
    ProfileAnalysisResponse,
    HealthResponse
)


# --------------------------------------------------
# 1. SERVICE ACCESS
# --------------------------------------------------

def get_service(request: Request):

    service = getattr(
        request.app.state,
        "career_service",
        None
    )

    if service is None:

        raise HTTPException(
            status_code=503,
            detail="Career Intelligence Service is unavailable."
        )

    return service


def validate_occupation(service, occupation_code):

    if (
        occupation_code is not None
        and occupation_code not in service.occupation_codes
    ):

        raise HTTPException(
            status_code=404,
            detail="Occupation code not found."
        )


# --------------------------------------------------
# 2. APPLICATION FACTORY
# --------------------------------------------------

def create_app(service_factory=CareerService):

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        # Initialize models and shared resources once.
        app.state.career_service = service_factory()

        try:
            yield

        finally:
            app.state.career_service = None

    app = FastAPI(
        title="Career Intelligence AI",
        description=(
            "An applied AI platform for personalized career "
            "recommendations, contextual competency "
            "normalization, occupational skill assessment, "
            "and labor market intelligence."
        ),
        version="0.1.0",
        lifespan=lifespan
    )

    # Permit requests from the future local frontend.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173"
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"]
    )

    # --------------------------------------------------
    # 3. HEALTH ENDPOINT
    # --------------------------------------------------

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"]
    )
    def health(request: Request):

        """Check service readiness."""

        service = get_service(request)

        return {
            "status": "ok",
            "occupations_available": len(
                service.profiles
            ),
            "competency_concepts_available": len(
                service.competency_catalog
            )
        }

    # --------------------------------------------------
    # 4. CAREER RECOMMENDATIONS
    # --------------------------------------------------

    @app.post(
        "/recommendations",
        response_model=RecommendationResponse,
        tags=["Recommendations"]
    )
    def recommend(
        payload: RecommendationRequest,
        request: Request
    ):

        """Generate personalized career recommendations."""

        service = get_service(request)

        results = service.recommend(
            **payload.model_dump()
        )

        return {
            "recommendations": results
        }

    # --------------------------------------------------
    # 5. COMPETENCY NORMALIZATION
    # --------------------------------------------------

    @app.post(
        "/skills/normalize",
        response_model=SkillNormalizationResponse,
        tags=["Skills"]
    )
    def normalize_skills(
        payload: SkillNormalizationRequest,
        request: Request
    ):

        """Suggest standardized competencies."""

        service = get_service(request)

        validate_occupation(
            service,
            payload.occupation_code
        )

        results = service.suggest_competencies(
            **payload.model_dump()
        )

        return {
            "competency_suggestions": results
        }

    # --------------------------------------------------
    # 6. SKILL ASSESSMENT
    # --------------------------------------------------

    @app.post(
        "/skills/assess",
        response_model=SkillAssessmentResponse,
        tags=["Skills"]
    )
    def assess_skills(
        payload: SkillAssessmentRequest,
        request: Request
    ):

        """Assess reported skills and development goals."""

        service = get_service(request)

        validate_occupation(
            service,
            payload.occupation_code
        )

        return service.assess_skills(
            **payload.model_dump()
        )

    # --------------------------------------------------
    # 7. COMPLETE PROFILE ANALYSIS
    # --------------------------------------------------

    @app.post(
        "/analyze",
        response_model=ProfileAnalysisResponse,
        tags=["Career Intelligence"]
    )
    def analyze(
        payload: ProfileAnalysisRequest,
        request: Request
    ):

        """Run an end-to-end career profile analysis."""

        service = get_service(request)

        validate_occupation(
            service,
            payload.target_occupation
        )

        validate_occupation(
            service,
            payload.context_occupation
        )

        return service.analyze_profile(
            **payload.model_dump()
        )

    return app


app = create_app()