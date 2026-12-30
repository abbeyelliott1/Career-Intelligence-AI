import type { RetrievalEvidence } from "./api";

import "./RetrievalEvidencePanel.css";

interface RetrievalEvidencePanelProps {
  background?: RetrievalEvidence | null;
  interests?: RetrievalEvidence | null;
}

const componentLabels = [
  ["role", "Occupational role"],
  ["tasks", "Tasks and activities"],
  ["competencies", "Competencies"],
  ["technology", "Technology"],
] as const;

function formatSimilarity(value: number | null) {
  return value === null
    ? "Not available"
    : value.toFixed(3);
}

function formatRank(value: number | null) {
  return value === null
    ? "Not retrieved"
    : `#${value}`;
}

function EvidenceCard({
  title,
  evidence,
}: {
  title: string;
  evidence?: RetrievalEvidence | null;
}) {
  return (
    <div className="retrieval-evidence-card">
      <h4>{title}</h4>

      {!evidence ? (
        <p className="retrieval-evidence-note">
          This occupation was not present in the
          retrieved candidate pool for this input.
        </p>
      ) : (
        <>
          <div className="retrieval-evidence-terms">
            {evidence.matching_terms.length > 0 ? (
              evidence.matching_terms.map((term) => (
                <span
                  className="retrieval-evidence-tag"
                  key={term}
                >
                  {term}
                </span>
              ))
            ) : (
              <p className="retrieval-evidence-note">
                No lexical matching terms were returned.
                Semantic evidence may still be available.
              </p>
            )}
          </div>

          <details className="retrieval-evidence-details">
            <summary>View model evidence</summary>

            <div className="retrieval-evidence-metrics">
              <div>
                <span>Lexical rank</span>
                <strong>
                  {formatRank(evidence.lexical_rank)}
                </strong>
              </div>

              <div>
                <span>Semantic rank</span>
                <strong>
                  {formatRank(evidence.semantic_rank)}
                </strong>
              </div>

              <div>
                <span>Lexical similarity</span>
                <strong>
                  {formatSimilarity(
                    evidence.lexical_similarity
                  )}
                </strong>
              </div>

              <div>
                <span>Overall semantic similarity</span>
                <strong>
                  {formatSimilarity(
                    evidence.semantic_similarity
                  )}
                </strong>
              </div>
            </div>

            <h5>Semantic similarity by dimension</h5>

            <div className="retrieval-evidence-metrics">
              {componentLabels.map(([key, label]) => (
                <div key={key}>
                  <span>{label}</span>
                  <strong>
                    {formatSimilarity(
                      evidence.semantic_components[key]
                    )}
                  </strong>
                </div>
              ))}
            </div>

            <p className="retrieval-evidence-note">
              Similarity scores compare text representations.
              They are not measures of proficiency or
              employment probability.
            </p>
          </details>
        </>
      )}
    </div>
  );
}

export default function RetrievalEvidencePanel({
  background,
  interests,
}: RetrievalEvidencePanelProps) {
  if (!background && !interests) {
    return null;
  }

  return (
    <div className="retrieval-evidence-panel">
      <h3>Evidence behind your recommendation</h3>

      <p className="retrieval-evidence-note">
        Explore terms shared between your profile
        and the occupational data.
      </p>

      <div className="retrieval-evidence-grid">
        <EvidenceCard
          title="Professional background"
          evidence={background}
        />

        <EvidenceCard
          title="Career interests"
          evidence={interests}
        />
      </div>

      <p className="retrieval-evidence-note">
        Matching terms represent textual evidence,
        not verified individual competencies.
      </p>
    </div>
  );
}