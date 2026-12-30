import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import SkillReview from "./SkillReview";
import type { SkillReviewProps } from "./SkillReview";

import { getHealth, getRecommendations } from "./api";

import type {
  CareerProfile,
  CareerRecommendation,
  HealthResponse,
} from "./api";

type Page = "assessment" | "matches" | "about";

const initialProfile: CareerProfile = {
  background: "",
  interests: "",
  education: null,
  interest_weight: 0.25,
  top_k: 5,
};

const educationOptions = [
  ["no_formal", "No formal credential"],
  ["high_school", "High school diploma"],
  ["some_college", "Some college"],
  ["associate", "Associate degree"],
  ["bachelors", "Bachelor's degree"],
  ["masters", "Master's degree"],
  ["doctorate_or_professional", "Doctoral or professional degree"],
];

function formatWage(value: number | null) {
  if (value === null) return "Not available";

  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

function formatGrowth(value: number | null) {
  if (value === null) return "Not available";

  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

function splitTerms(value: string | null) {
  return Array.from(
    new Set(
    (value ?? "")
      .split(";")
      .map((term) => term.trim())
      .filter(Boolean)
    )
  );
}

function formatRank(value: number | null) {
  return value === null ? "Outside candidate pool" : `#${value}`;
}

function Metric({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function CareerDetails({
  career,
  ...skillReviewProps
}: {
  career: CareerRecommendation;
} & Omit<SkillReviewProps, "occupationCode">) {
  return (
    <article className="career-details">
      <span className="overline">
        O*NET · {career.occupation_code}
      </span>

      <h2>{career.title}</h2>

      <div className="metrics-grid">
        <Metric
          label="National median wage · 2025"
          value={formatWage(career.median_annual_wage)}
        />

        <Metric
          label="Projected growth · 2025–2035"
          value={formatGrowth(career.projected_growth)}
        />

        <Metric
          label="Background rank"
          value={formatRank(career.background_rank)}
        />

        <Metric
          label="Interest rank"
          value={formatRank(career.interest_rank)}
        />
      </div>

      <section className="detail-section">
        <h3>Education and preparation</h3>

        <p>
          Typical entry-level education:{" "}
          <strong>
            {career.bls_entry_education ?? "Not available"}
          </strong>
        </p>

        <p>{career.education_alignment}</p>
      </section>

      <SkillReview
        occupationCode={career.occupation_code}
        {...skillReviewProps}
      />
      <section className="detail-section">
        <h3>What you would do</h3>

        {splitTerms(career.key_tasks).length > 0 ? (
          <ul className="task-list">
            {splitTerms(career.key_tasks).map((task) => (
              <li key={task}>{task}</li>
            ))}
          </ul>
        ) : (
          <p>Occupational task data is unavailable.</p>
        )}
      </section>

      <section className="detail-section">
        <h3>Key competencies</h3>

            <div className="tags">
              {splitTerms(career.key_competencies).length > 0
                ? splitTerms(career.key_competencies).map((item) => (
                    <span className="tag" key={item}>
                      {item}
                    </span>
                  ))
                : <p>Competency data is unavailable.</p>}
            </div>
      </section>

      <section className="detail-section">
        <h3>Relevant technologies</h3>

        <div className="tags">
          {splitTerms(career.key_technologies).length > 0
            ? splitTerms(career.key_technologies).map((item) => (
                <span className="tag" key={item}>
                  {item}
                </span>
              ))
            : <p>Technology data is unavailable.</p>}
        </div>
      </section>

      <p className="data-note">
        Labor market figures describe broader occupational groups
        where applicable. They are not individual salary estimates
        or guarantees of employment.
      </p>
    </article>
  );
}

function App() {
  const [page, setPage] = useState<Page>("assessment");

  const [profile, setProfile] = useState<CareerProfile>(
    initialProfile
  );

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);
  const [connectionAttempt, setConnectionAttempt] = useState(0);

  const [matches, setMatches] = useState<CareerRecommendation[]>([]);
  const [selectedCode, setSelectedCode] = useState<string | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [reportedSkills, setReportedSkills] = useState("");
  const [learningGoals, setLearningGoals] = useState("");

  useEffect(() => {
    const controller = new AbortController();

    getHealth(controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setHealth(result);
          setOffline(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setOffline(true);
        }
      });

    return () => controller.abort();

  }, [connectionAttempt]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page]);

  function updateProfile<K extends keyof CareerProfile>(
    key: K,
    value: CareerProfile[K]
  ) {
    setProfile((previous) => ({
      ...previous,
      [key]: value,
    }));
  }

  function loadExample() {
    setProfile({
      background:
        "I have experience in Python, SQL, cloud computing, " +
        "data engineering, analytics, and business collaboration.",
      interests:
        "I want customer-facing technical work, AI consulting, " +
        "solution architecture, and business problem solving.",
      education: "bachelors",
      interest_weight: 0.25,
      top_k: 5,
    });
  }

  async function analyzeProfile(event: FormEvent<HTMLFormElement>) {

    event.preventDefault();

    if (!profile.background.trim() || !profile.interests.trim()) {
      setError("Please complete both background and interests.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const result = await getRecommendations({
        ...profile,
        background: profile.background.trim(),
        interests: profile.interests.trim(),
      });

      setMatches(result.recommendations);

      setSelectedCode(
        result.recommendations[0]?.occupation_code ?? null
      );

      setPage("matches");

    } catch {
      setError(
        "Unable to generate recommendations. " +
        "Please check that the AI backend is running and try again."
      );

    } finally {
      setLoading(false);
    }
  }

  const selectedCareer =
    matches.find((item) => item.occupation_code === selectedCode)
    ?? matches[0];

  return (
    <>
      <header className="site-header">
        <div className="header-inner">

          <button
            className="brand"
            onClick={() => setPage("assessment")}
          >
            career intelligence<span>.</span>
          </button>

          <nav aria-label="Main navigation">
            <button
              className={page === "assessment" ? "active" : ""}
              onClick={() => setPage("assessment")}
            >
              Assessment
            </button>

            <button
              className={page === "matches" ? "active" : ""}
              disabled={matches.length === 0}
              onClick={() => setPage("matches")}
            >
              Career matches
            </button>

            <button
              className={page === "about" ? "active" : ""}
              onClick={() => setPage("about")}
            >
              Our technology
            </button>
          </nav>

          <button
            className="connection"
            onClick={() => {
              setHealth(null);
              setOffline(false);
              setConnectionAttempt((value) => value + 1);
            }}
            title="Refresh service connection"
            aria-live="polite"
          >
            <span
              className={`status-dot ${
                health ? "online" : offline ? "offline" : ""
              }`}
            />

            {health
              ? "AI service ready"
              : offline
                ? "Offline · Retry"
                : "Connecting"}
          </button>
        </div>
      </header>

      <main className="page-container">

        {page === "assessment" && (
          <div className="assessment-layout">

            <section className="hero">
              <span className="overline">
                Personalized career intelligence
              </span>

              <h1>
                Discover<br/>
                <em>what's next.</em>
              </h1>

              <p className="hero-description">
                Find career paths aligned with your experience,
                ambitions, and the evolving labor market.
              </p>

              <div className="hero-stats">
                <Metric
                  label="O*NET occupations"
                  value={health
                    ? health.occupations_available.toLocaleString()
                    : "—"}
                />

                <Metric
                  label="Competency concepts"
                  value={health
                    ? health.competency_concepts_available.toLocaleString()
                    : "—"}
                />
              </div>

              <p className="source-note">
                Powered by hybrid natural language processing,
                O*NET occupational data, and BLS employment projections.
              </p>
            </section>

            <section className="assessment-card">

              <div className="card-heading">
                <h2>Your career profile</h2>

                <button
                  type="button"
                  className="text-button"
                  onClick={loadExample}
                  disabled={loading}
                >
                  Try an example
                </button>
              </div>

              <form onSubmit={analyzeProfile}>

                <fieldset disabled={loading}>

                  <label>
                    Professional background
                    <textarea
                      required
                      maxLength={4000}
                      rows={5}
                      placeholder="Describe your experience, skills, and responsibilities."
                      value={profile.background}
                      onChange={(event) => updateProfile(
                        "background", event.target.value
                      )}
                    />
                  </label>

                  <label>
                    Career interests
                    <textarea
                      required
                      maxLength={4000}
                      rows={4}
                      placeholder="What kinds of responsibilities and opportunities interest you?"
                      value={profile.interests}
                      onChange={(event) => updateProfile(
                        "interests", event.target.value
                      )}
                    />
                  </label>

                  <label>
                    Highest education level
                    <select
                      value={profile.education ?? ""}
                      onChange={(event) => updateProfile(
                        "education", event.target.value || null
                      )}
                    >
                      <option value="">Prefer not to specify</option>

                      {educationOptions.map(([value, label]) => (
                        <option key={value} value={value}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label>
                    Recommendation emphasis

                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={profile.interest_weight}
                      onChange={(event) => updateProfile(
                        "interest_weight", Number(event.target.value)
                      )}
                    />

                    <span className="weight-labels">
                      <span>
                        Experience{" "}
                        {Math.round((1 - profile.interest_weight) * 100)}%
                      </span>
                      <span>
                        Interests {Math.round(profile.interest_weight * 100)}%
                      </span>
                    </span>
                  </label>

                  <button className="primary-button" type="submit">
                    {loading
                      ? "Analyzing your career profile..."
                      : "Discover my career matches →"}
                  </button>

                </fieldset>

                {loading && (
                  <p role="status" className="form-message">
                    Comparing your profile with occupational data.
                  </p>
                )}

                {error && (
                  <p role="alert" className="error-message">
                    {error}
                  </p>
                )}

              </form>
            </section>
          </div>
        )}

        {page === "matches" && (
          <section className="results-page">

            <div className="results-heading">
              <div>
                <span className="overline">
                  Your career intelligence
                </span>
                <h1>Explore your possibilities.</h1>
                <p>
                  {matches.length} recommendations based on
                  your background and career interests.
                </p>
              </div>

              <button
                className="secondary-button"
                onClick={() => setPage("assessment")}
              >
                Edit your profile
              </button>
            </div>

            <div className="dashboard-layout">

              <aside className="match-list">
                <h3>Career matches</h3>

                <p className="ranking-note">
                  Ranked by relative compatibility score.
                  Scores are not probabilities.
                </p>

                {matches.map((career, index) => (
                  <button
                    key={career.occupation_code}
                    className={`match-card ${
                      selectedCareer?.occupation_code === career.occupation_code
                        ? "selected" : ""
                    }`}
                    aria-pressed={
                      selectedCareer?.occupation_code === career.occupation_code
                    }
                    onClick={() => setSelectedCode(career.occupation_code)}
                  >
                    <div className="match-title">
                      <span className="rank">{index + 1}</span>
                      <strong>{career.title}</strong>
                    </div>

                    <div className="score-track">
                      <div
                        className="score-fill"
                        style={{
                          width: `${Math.max(
                            0, Math.min(1, career.personalized_score)
                          ) * 100}%`,
                        }}
                      />
                    </div>

                    <div className="match-summary">
                      <span>Score</span>
                      <strong>{career.personalized_score.toFixed(3)}</strong>
                    </div>

                    <div className="match-summary">
                      <span>{formatWage(career.median_annual_wage)}</span>
                      <span>{formatGrowth(career.projected_growth)}</span>
                    </div>
                  </button>
                ))}
              </aside>

              {selectedCareer ? (
                <CareerDetails
                  key={selectedCareer.occupation_code}
                  career={selectedCareer}
                  reportedSkills={reportedSkills}
                  learningGoals={learningGoals}
                  onReportedSkillsChange={setReportedSkills}
                  onLearningGoalsChange={setLearningGoals}
                />
              ) : (
                <p>No recommendations found. Try revising your profile.</p>
              )}

            </div>
          </section>
        )}

        {page === "about" && (
          <section className="about-page">

            <span className="overline">Behind the intelligence</span>

            <h1>Built on data.<br/>Designed for people.</h1>

            <p className="hero-description">
              Career Intelligence AI combines occupational research,
              machine learning, and personalized ranking to support
              informed career exploration.
            </p>

            <div className="method-grid">
              <article>
                <h3>Hybrid retrieval</h3>
                <p>
                  Combines TF-IDF lexical matching and
                  transformer-based semantic retrieval
                  through reciprocal rank fusion.
                </p>
              </article>

              <article>
                <h3>Personalized ranking</h3>
                <p>
                  Evaluates professional experience and future
                  interests separately, then combines their
                  rank-based contributions.
                </p>
              </article>

              <article>
                <h3>Occupational intelligence</h3>
                <p>
                  Integrates occupational tasks, competencies,
                  technology requirements, education, wages,
                  and projected employment growth.
                </p>
              </article>
            </div>

            <section className="career-details">
              <h2>Model evaluation</h2>

              <div className="metrics-grid">
                <Metric label="Hybrid Hit@5" value="100%" />
                <Metric label="Hybrid MRR@10" value="0.700" />
              </div>

              <p>
                Results from a 10-profile development benchmark.
                These preliminary findings are not a guarantee
                of performance on unseen users.
              </p>

              <h3>Responsible interpretation</h3>

              <p>
                Recommendations support career exploration, not hiring
                decisions or individual predictions of career success.
              </p>

              <a
                className="source-link"
                href="https://github.com/abbeyelliott1/Career-Intelligence-AI"
                target="_blank"
                rel="noreferrer"
              >
                Explore the source code on GitHub →
              </a>
            </section>
          </section>
        )}

      </main>

      <footer className="site-footer">
        <span>Career Intelligence AI</span>
        <span>Designed and developed by Abbey Elliott</span>
      </footer>
    </>
  );
}

export default App;
