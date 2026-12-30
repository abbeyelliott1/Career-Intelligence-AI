import { useState } from "react";

import {
  normalizeSkills,
  assessSkills,
} from "./api";

import type {
  SuggestionGroup,
  SkillAssessment,
  AssessmentSection,
  SkillEvidence,
} from "./api";

export interface SkillReviewProps {
  occupationCode: string;
  reportedSkills: string;
  learningGoals: string;
  onReportedSkillsChange: (value: string) => void;
  onLearningGoalsChange: (value: string) => void;
}

function parseTerms(value: string): string[] {
  return Array.from (
    new Set(
    value
      .split(/[,;\n]+/)
      .map((term) => term.trim())
      .filter(Boolean)
  )
  );
}

function EvidenceList({
  items,
  emptyMessage,
}: {
  items: SkillEvidence[];
  emptyMessage: string;
}) {
  if (items.length === 0) {
    return <p className="data-note">{emptyMessage}</p>;
  }

  return (
    <div className="evidence-list">
      {items.map((item, index) => (
        <div className="evidence-row" key={index}>

          <div>
            <strong>
              {item["Element Name"] ??
                item["Workplace Example"] ??
                "Occupational requirement"}
            </strong>

            {item.Candidate_Evidence && (
              <small>
                Reported evidence: {item.Candidate_Evidence}
              </small>
            )}

            {item.Learning_Interest && (
              <small>
                Learning goal: {item.Learning_Interest}
              </small>
            )}
          </div>

          <span className={`skill-status ${
            item.Status.includes("Reported")
              ? "reported"
              : item.Status === "Development goal"
                ? "development"
                : "unassessed"
          }`}>
            {item.Status}
          </span>

        </div>
      ))}
    </div>
  );
}

function AssessmentGroup({
  title,
  section,
}: {
  title: string;
  section: AssessmentSection;
}) {
  return (
    <section className="assessment-group">

      <h4>{title}</h4>

      {!section.data_available ? (
        <p className="data-note">
          Occupational data is unavailable.
        </p>
      ) : (
        <>
          <h5>Reported skills and learning goals</h5>

          <EvidenceList
            items={section.reported_or_learning}
            emptyMessage="No explicit matches were identified."
          />

          <h5>Priority areas to assess</h5>

          <EvidenceList
            items={section.priority_to_assess}
            emptyMessage="No additional assessment priorities."
          />
        </>
      )}

    </section>
  );
}

export default function SkillReview({
  occupationCode,
  reportedSkills,
  learningGoals,
  onReportedSkillsChange,
  onLearningGoalsChange,
}: SkillReviewProps) {

  const [descriptions, setDescriptions] = useState("");
  const [contextual, setContextual] = useState(false);

  const [suggestions, setSuggestions] = useState<
    SuggestionGroup[]
  >([]);

  const [assessment, setAssessment] = useState<
    SkillAssessment | null
  >(null);

  const [assessmentSignature, setAssessmentSignature] =
    useState("");

  const [busy, setBusy] = useState<
    "normalize" | "assess" | null
  >(null);

  const [error, setError] = useState<string | null>(null);

  const reported = parseTerms(reportedSkills);
  const learning = parseTerms(learningGoals);

  const currentSignature = JSON.stringify([
    occupationCode,
    reported,
    learning,
  ]);

  const assessmentIsCurrent =
    assessmentSignature === currentSignature;

  async function suggestCompetencies() {

    const queries = descriptions
      .split("\n")
      .map((value) => value.trim())
      .filter(Boolean);

    if (
      queries.length === 0 ||
      queries.length > 30 ||
      queries.some((query) => query.length > 300)
    ) {
      setError(
        "Enter between 1 and 30 descriptions, " +
        "with no more than 300 characters per line."
      );
      return;
    }

    setBusy("normalize");
    setError(null);
    setSuggestions([]);

    try {
      const result = await normalizeSkills(
        queries,
        contextual ? occupationCode : null
      );

      setSuggestions(result.competency_suggestions);

    } catch {
      setError("Unable to generate competency suggestions.");

    } finally {
      setBusy(null);
    }
  }

  function reportSkill(label: string) {

    const exists = reported.some(
      (skill) => skill.toLowerCase() === label.toLowerCase()
    );

    if (!exists) {
      onReportedSkillsChange(
        [...reported, label].join(", ")
      );
    }
  }

  async function generateAssessment() {

    if (
      reported.length > 100 ||
      learning.length > 100 ||
      [...reported, ...learning].some(
        (term) => term.length > 300
      )
    ) {
      setError("Please shorten your skill or learning goal list.");
      return;
    }

    setBusy("assess");
    setError(null);
    setAssessment(null);

    try {
      const result = await assessSkills(
        occupationCode,
        reported,
        learning
      );

      setAssessment(result);
      setAssessmentSignature(currentSignature);

    } catch {
      setError("Unable to generate the skill assessment.");

    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="skill-panel">

      <h3>Your skill development plan</h3>

      <p className="data-note">
        Identify relevant competencies and compare the skills
        you report with the requirements of this occupation.
      </p>

      <label>
        Describe activities you have performed

        <textarea
          rows={3}
          maxLength={9000}
          disabled={busy !== null}
          placeholder={
            "I develop data pipelines and analyze information.\n" +
            "I explain technical concepts to business stakeholders."
          }
          value={descriptions}
          onChange={(event) => {
            setDescriptions(event.target.value);
            setSuggestions([]);
          }}
        />
      </label>

      <label className="context-choice">
        <input
          type="checkbox"
          checked={contextual}
          disabled={busy !== null}
          onChange={(event) => {
            setContextual(event.target.checked);
            setSuggestions([]);
          }}
        />

        Prioritize suggestions relevant to this career
      </label>

      <p className="data-note">
        Occupational context helps rank suggestions.
        It does not establish that you have experience in this field.
      </p>

      <button
        className="secondary-button"
        disabled={busy !== null || !descriptions.trim()}
        onClick={suggestCompetencies}
      >
        {busy === "normalize"
          ? "Finding competencies..."
          : "Suggest competencies"}
      </button>

      {suggestions.map((group, index) => (
        <div className="suggestion-group" key={index}>

          <p>{group.query}</p>

          {group.suggestions.map((suggestion) => {

            const alreadyReported = reported.some(
              (skill) =>
                skill.toLowerCase() === suggestion.Label.toLowerCase()
            );

            return (
              <div
                className="suggestion-row"
                key={suggestion.Concept_ID}
              >
                <div>
                  <strong>{suggestion.Label}</strong>

                  <small>
                    {suggestion.Feature_Type.replace(/_/g, " ")}
                  </small>
                </div>

                <button
                  className="confirm-button"
                  disabled={alreadyReported || busy !== null}
                  onClick={() => reportSkill(suggestion.Label)}
                >
                  {alreadyReported ? "Reported" : "+ Report skill"}
                </button>
              </div>
            );
          })}

        </div>
      ))}

      <div className="skills-input-grid">

        <label>
          Skills you can demonstrate

          <textarea
            rows={4}
            maxLength={5000}
            disabled={busy !== null}
            placeholder="Python, SQL, Programming"
            value={reportedSkills}
            onChange={(event) =>
              onReportedSkillsChange(event.target.value)
            }
          />
        </label>

        <label>
          Skills you want to develop

          <textarea
            rows={4}
            maxLength={5000}
            disabled={busy !== null}
            placeholder="AWS, Systems Analysis"
            value={learningGoals}
            onChange={(event) =>
              onLearningGoalsChange(event.target.value)
            }
          />
        </label>

      </div>

      <button
        className="primary-button"
        disabled={busy !== null}
        onClick={generateAssessment}
      >
        {busy === "assess"
          ? "Assessing occupational requirements..."
          : "Generate my skill assessment"}
      </button>

      {error && (
        <p className="error-message" role="alert">
          {error}
        </p>
      )}

      {assessment && !assessmentIsCurrent && (
        <p className="form-message" role="status">
          Your skill profile has changed. Generate a new assessment.
        </p>
      )}

      {assessment && assessmentIsCurrent && (
        <>
          <AssessmentGroup
            title="Occupational competencies"
            section={assessment.competencies}
          />

          <AssessmentGroup
            title="Technology requirements"
            section={assessment.technologies}
          />

          <p className="data-note">
            Skills marked not assessed are not necessarily missing.
            This analysis is based on self-reported evidence.
          </p>
        </>
      )}

    </section>
  );
}