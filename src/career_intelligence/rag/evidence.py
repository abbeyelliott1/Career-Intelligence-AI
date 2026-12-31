from dataclasses import dataclass, asdict
from typing import Any, Mapping, Iterable
import math


# --------------------------------------------------
# 1. STRUCTURED EVIDENCE
# --------------------------------------------------

@dataclass(frozen=True)
class EvidenceChunk:

    evidence_id: str
    source: str
    source_code: str
    occupation_code: str
    occupation_title: str
    topic: str
    text: str

    def to_dict(self):

        return asdict(self)

    @property
    def search_text(self):

        return (
            f"Occupation: {self.occupation_title}\n"
            f"Topic: {self.topic}\n"
            f"{self.text}"
        )


# --------------------------------------------------
# 2. VALUE VALIDATION
# --------------------------------------------------

def clean_text(value: Any) -> str | None:

    if value is None:
        return None

    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    if value.lower() in {"nan", "none", "null"}:
        return None

    return value


def clean_number(value: Any) -> float | None:

    if value is None or isinstance(value, bool):
        return None

    try:

        number = float(value)

    except (TypeError, ValueError):

        return None

    return number if math.isfinite(number) else None


# --------------------------------------------------
# 3. OCCUPATIONAL EVIDENCE CONSTRUCTION
# --------------------------------------------------

def build_occupation_evidence(
    occupation: Mapping[str, Any]
) -> list[EvidenceChunk]:

    code = clean_text(
        occupation.get("occupation_code")
    )

    title = clean_text(
        occupation.get("title")
    )

    if not code or not title:

        raise ValueError(
            "Occupation code and title are required."
        )

    # BLS data is generally associated with the
    # broader SOC occupational classification.

    soc_code = code.split(".")[0]

    chunks = []

    def add_evidence(
        source,
        source_code,
        topic,
        text
    ):

        chunks.append(
            EvidenceChunk(
                evidence_id=(
                    f"{code}:{source.lower()}:{topic}"
                ),
                source=source,
                source_code=source_code,
                occupation_code=code,
                occupation_title=title,
                topic=topic,
                text=text
            )
        )

    # ----------------------------------------------
    # O*NET OCCUPATIONAL TASKS
    # ----------------------------------------------

    tasks = clean_text(
        occupation.get("key_tasks")
    )

    if tasks:

        add_evidence(
            source="ONET",
            source_code=code,
            topic="tasks",
            text=(
                f"Occupational tasks for {title}: "
                f"{tasks}"
            )
        )

    # ----------------------------------------------
    # O*NET COMPETENCIES
    # ----------------------------------------------

    competencies = clean_text(
        occupation.get("key_competencies")
    )

    if competencies:

        add_evidence(
            source="ONET",
            source_code=code,
            topic="competencies",
            text=(
                f"Important competencies for {title}: "
                f"{competencies}"
            )
        )

    # ----------------------------------------------
    # O*NET TECHNOLOGY
    # ----------------------------------------------

    technologies = clean_text(
        occupation.get("key_technologies")
    )

    if technologies:

        add_evidence(
            source="ONET",
            source_code=code,
            topic="technology",
            text=(
                f"Relevant occupational technologies "
                f"for {title}: {technologies}"
            )
        )

    # ----------------------------------------------
    # O*NET EDUCATION
    # ----------------------------------------------

    education = clean_text(
        occupation.get("typical_education")
    )

    if education:

        add_evidence(
            source="ONET",
            source_code=code,
            topic="education",
            text=(
                f"O*NET typical education for "
                f"{title}: {education}."
            )
        )

    # ----------------------------------------------
    # BLS LABOR MARKET
    # ----------------------------------------------

    wage = clean_number(
        occupation.get("median_annual_wage")
    )

    growth = clean_number(
        occupation.get("projected_growth")
    )

    entry_education = clean_text(
        occupation.get("bls_entry_education")
    )

    market_facts = []

    if wage is not None and wage >= 0:

        market_facts.append(
            f"National median annual wage: "
            f"${wage:,.0f}."
        )

    if growth is not None:

        market_facts.append(
            f"Projected employment growth: "
            f"{growth:+.1f}%."
        )

    if entry_education:

        market_facts.append(
            f"Typical entry-level education: "
            f"{entry_education}."
        )

    if market_facts:

        add_evidence(
            source="BLS",
            source_code=soc_code,
            topic="labor_market",
            text=(
                f"Labor market information for the "
                f"SOC occupational group {soc_code}, "
                f"associated with {title}. "
                + " ".join(market_facts)
            )
        )

    return chunks


# --------------------------------------------------
# 4. BUILD MULTI-OCCUPATION EVIDENCE COLLECTION
# --------------------------------------------------

def build_evidence_collection(
    occupations: Iterable[Mapping[str, Any]]
) -> list[EvidenceChunk]:

    collection = {}

    for occupation in occupations:

        chunks = build_occupation_evidence(
            occupation
        )

        for chunk in chunks:

            collection.setdefault(
                chunk.evidence_id,
                chunk
            )

    return list(collection.values())