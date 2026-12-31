export interface HealthResponse {
    status: string;
    occupations_available: number;
    competency_concepts_available: number;
  }
  
  export interface CareerProfile {
    background: string;
    interests: string;
    education: string | null;
    interest_weight: number;
    top_k: number;
  }
  
  export interface RankingSignal {
    rank: number | null;
    retrieved: boolean;
    normalized_score: number;
    weight: number;
    weighted_contribution: number;
    retrieval_evidence?: RetrievalEvidence | null;
  }

  export interface RetrievalEvidence {
    lexical_rank: number | null;
    semantic_rank: number | null;
    lexical_similarity: number | null;
    matching_terms: string[];
    semantic_similarity: number | null;
  
    semantic_components: {
      role: number | null;
      tasks: number | null;
      competencies: number | null;
      technology: number | null;
    };
  }
  
  export interface RecommendationExplanation {
    ranking_method: string;
    personalized_score: number;
    background: RankingSignal;
    interests: RankingSignal;
    primary_signal: "background" | "interests" | "balanced";
    evidence_coverage: number | null;
    score_is_probability: false;
  }

  export interface CareerRecommendation {
    explanation?: RecommendationExplanation | null;
    occupation_code: string;
    title: string;
    background_rank: number | null;
    interest_rank: number | null;
    personalized_score: number;
    evidence_coverage: number | null;
    typical_education: string | null;
    bls_entry_education: string | null;
    education_alignment: string | null;
    projected_growth: number | null;
    median_annual_wage: number | null;
    job_zone: number | null;
    key_competencies: string | null;
    key_tasks: string | null;
    key_technologies: string | null;
  }
  
  const API_BASE = (
    import.meta.env.VITE_API_BASE_URL ??
    (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")
  ).replace(/\/$/, "");
  
  async function request<T>(
    path: string,
    options?: RequestInit
  ): Promise<T> {
  
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: options?.signal ?? AbortSignal.timeout(120000),
    });
  
    if (!response.ok) {
      throw new Error(`API request failed: ${response.status}`);
    }
  
    return response.json() as Promise<T>;
  }
  
  export function getHealth(signal?: AbortSignal) {
    return request<HealthResponse>("/health", { signal });
  }
  
  export function getRecommendations(profile: CareerProfile) {
    return request<{ recommendations: CareerRecommendation[] }>(
      "/recommendations",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(profile),
      }
    );
  }
  export interface CompetencySuggestion {
    Concept_ID: string;
    Label: string;
    Feature_Type: string;
    Semantic_Similarity: number;
    Contextual_Score: number;
    Match_Type: string;
  }

  export type ContextMode =
  | "activity_only"
  | "occupation"
  | "professional_background";
  
  export interface SuggestionGroup {
    query: string;
    occupation_context: string | null;
    context_mode: ContextMode;
    requires_confirmation: boolean;
    suggestions: CompetencySuggestion[];
  }
  
  export interface SkillEvidence {
    "Element Name"?: string;
    "Feature Type"?: string;
    "Workplace Example"?: string;
    Importance?: number | null;
    Status: string;
    Candidate_Evidence?: string;
    Learning_Interest?: string;
    "In Demand"?: string;
    "Hot Technology"?: string;
  }
  
  export interface AssessmentSection {
    data_available: boolean;
    reported_or_learning: SkillEvidence[];
    priority_to_assess: SkillEvidence[];
  }
  
  export interface SkillAssessment {
    occupation_code: string;
    title: string;
    competencies: AssessmentSection;
    technologies: AssessmentSection;
  }
  
  export function normalizeSkills(
    queries: string[],
    occupationCode: string | null = null,
    professionalBackground: string | null = null
  ) {
    return request<{
      competency_suggestions: SuggestionGroup[];
    }>("/skills/normalize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        queries,
        occupation_code: occupationCode,
        professional_background: professionalBackground,
        top_k: 5,
      }),
    });
  }
  
  export function assessSkills(
    occupationCode: string,
    reportedSkills: string[],
    learningGoals: string[]
  ) {
    return request<SkillAssessment>("/skills/assess", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        occupation_code: occupationCode,
        reported_skills: reportedSkills,
        learning_goals: learningGoals,
        top_n: 8,
      }),
    });
  }