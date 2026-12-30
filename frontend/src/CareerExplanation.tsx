import RetrievalEvidencePanel from "./RetrievalEvidencePanel";
import type {
    RankingSignal,
    RecommendationExplanation,
  } from "./api";
  
  import "./CareerExplanation.css";
  
  interface CareerExplanationProps {
    explanation: RecommendationExplanation | null | undefined;
  }
  
  function formatPercent(value: number) {
    return new Intl.NumberFormat("en-US", {
      style: "percent",
      maximumFractionDigits: 1,
    }).format(value);
  }
  
  function formatScore(value: number) {
    return (value * 100).toFixed(1);
  }

  function SignalCard({
    title,
    signal,
    variant,
  }: {
    title: string;
    signal: RankingSignal;
    variant: "background" | "interests";
  }) {
    return (
      <div className="explanation-signal-card">
        <div className="explanation-signal-title">
          <span
            className={`explanation-dot ${variant}`}
          />
          <h4>{title}</h4>
        </div>
  
        <div className="explanation-rank">
          {signal.rank !== null
            ? `#${signal.rank}`
            : "Not retrieved"}
        </div>
  
        <p className="explanation-caption">
          {signal.retrieved
            ? "Hybrid retrieval rank (top 50)"
            : "Outside the retrieved candidate pool"}
        </p>
  
        <div className="explanation-signal-metrics">
          <div>
            <span>Rank-based score</span>
            <strong>
              {formatScore(signal.normalized_score)}
            </strong>
          </div>
  
          <div>
            <span>Ranking weight</span>
            <strong>
              {formatPercent(signal.weight)}
            </strong>
          </div>
  
          <div>
            <span>Score contribution</span>
            <strong>
              {formatScore(signal.weighted_contribution)} pts
            </strong>
          </div>
        </div>
      </div>
    );
  }
  
  export default function CareerExplanation({
    explanation,
  }: CareerExplanationProps) {
    if (!explanation) {
      return null;
    }
  
    const {
      background,
      interests,
      personalized_score,
      primary_signal,
      evidence_coverage,
    } = explanation;
  
    const signalLabels = {
      background: "Background-driven",
      interests: "Interest-driven",
      balanced: "Balanced contribution",
    };
  
    const descriptions = {
      background:
        "Your professional background contributes more to this recommendation score, given your selected ranking weights.",
  
      interests:
        "Your career interests contribute more to this recommendation score, given your selected ranking weights.",
  
      balanced:
        "Your professional background and career interests contribute equally to this recommendation score.",
    };
  
    const backgroundWidth = Math.max(
      0,
      Math.min(100, background.weighted_contribution * 100)
    );
  
    const interestWidth = Math.max(
      0,
      Math.min(100, interests.weighted_contribution * 100)
    );
  
    return (
      <section className="detail-section career-explanation">
        <h3>Why this career matches you</h3>
  
        <p className="explanation-intro">
          Understand how your professional background
          and career interests influence this recommendation.
        </p>
  
        <div className="explanation-score-header">
          <div>
            <span className="explanation-caption">
              Personalized score
            </span>
  
            <div className="explanation-total-score">
              {formatScore(personalized_score)} / 100
            </div>
          </div>
  
          <span className="explanation-badge">
            {signalLabels[primary_signal]}
          </span>
        </div>
  
        <div
          className="explanation-score-bar"
          role="img"
          aria-label={
            `Background contribution ${formatScore(background.weighted_contribution)} points, ` +
            `interest contribution ${formatScore(interests.weighted_contribution)} points`
          }
        >
          <div
            className="explanation-bar-background"
            style={{ width: `${backgroundWidth}%` }}
          />
  
          <div
            className="explanation-bar-interests"
            style={{ width: `${interestWidth}%` }}
          />
        </div>
  
        <p className="explanation-caption">
          Ranking contributions on a 100-point scale
        </p>
  
        <div className="explanation-signal-grid">
          <SignalCard
            title="Professional background"
            signal={background}
            variant="background"
          />
  
          <SignalCard
            title="Career interests"
            signal={interests}
            variant="interests"
          />
        </div>
  
        <div className="explanation-insight">
          {descriptions[primary_signal]}
        </div>

        <RetrievalEvidencePanel
            background={background.retrieval_evidence}
            interests={interests.retrieval_evidence}
        />
  
        {evidence_coverage !== null && (
          <div className="explanation-coverage">
            <span>Occupational data coverage</span>
  
            <strong>
              {formatPercent(evidence_coverage)}
            </strong>
          </div>
        )}
  
        <p className="explanation-disclaimer">
          Coverage reflects the availability of occupational
          competency, task, and technology data. It does not
          measure your proficiency. Recommendation scores
          are not probabilities of employment.
        </p>
      </section>
    );
  }