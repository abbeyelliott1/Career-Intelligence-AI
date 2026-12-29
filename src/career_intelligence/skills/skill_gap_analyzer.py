import argparse
import re
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd


ROOT = PROJECT_ROOT

DATA = (
    ROOT / "data" / "processed"
    / "occupation_intelligence"
)

KEY = "ONET_SOC_Code"

TECH_ALIASES = [
    ["sql", "structured query language"],
    ["gcp", "google cloud", "google cloud platform"],
    ["aws", "amazon web services"],
    ["power bi", "microsoft power bi"]
]


# --------------------------------------------------
# 1. TEXT NORMALIZATION
# --------------------------------------------------

def normalize(text):

    text = str(text).casefold().strip()

    return re.sub(
        r"[^a-z0-9+#.]+",
        " ",
        text
    ).strip()


def parse_skills(text):

    return [
        skill.strip()
        for skill in text.split(",")
        if skill.strip()
    ]


# --------------------------------------------------
# 2. MATCH EXPLICIT SKILL EVIDENCE
# --------------------------------------------------

def match_skill(target, candidate_skills, technology=False):

    normalized_target = normalize(target)

    for skill in candidate_skills:

        normalized_skill = normalize(skill)

        if not normalized_skill:
            continue

        if normalized_target == normalized_skill:
            return skill

        if not technology:
            continue

        variants = [normalized_skill]

        for aliases in TECH_ALIASES:

            if normalized_skill in aliases:
                variants.extend(aliases)

        for variant in variants:

            # Avoid ambiguous partial matches for
            # very short technical terms.
            if len(variant) < 3:
                continue

            pattern = (
                r"(?<![a-z0-9+#.])"
                + re.escape(variant)
                + r"(?![a-z0-9+#.])"
            )

            if re.search(pattern, normalized_target):
                return skill

    return ""


def assess_skill(
    target,
    reported_skills,
    learning_goals,
    technology=False
):

    evidence = match_skill(
        target,
        reported_skills,
        technology
    )

    learning = match_skill(
        target,
        learning_goals,
        technology
    )

    if evidence and learning:
        status = "Reported; development goal"

    elif evidence:
        status = "Reported skill"

    elif learning:
        status = "Development goal"

    else:
        status = "Not assessed"

    return pd.Series({
        "Status": status,
        "Candidate_Evidence": evidence,
        "Learning_Interest": learning
    })


# --------------------------------------------------
# 3. ANALYZE OCCUPATIONAL COMPETENCIES
# --------------------------------------------------

def analyze_competencies(
    occupation_code,
    reported_skills,
    learning_goals
):

    skills = pd.read_csv(
        DATA / "occupation_skill_requirements.csv",
        dtype={KEY: str}
    )

    skills = skills[
        skills[KEY].eq(occupation_code)
    ].copy()

    if skills.empty:
        return skills

    skills["Importance"] = pd.to_numeric(
        skills["Importance"],
        errors="coerce"
    )

    skills = skills.sort_values(
        "Importance",
        ascending=False
    )

    skills = skills.drop_duplicates([
        "Feature Type",
        "Element Name"
    ])

    assessment = skills["Element Name"].apply(
        lambda name: assess_skill(
            name,
            reported_skills,
            learning_goals
        )
    )

    return pd.concat(
        [skills, assessment],
        axis=1
    )


# --------------------------------------------------
# 4. ANALYZE OCCUPATIONAL TECHNOLOGIES
# --------------------------------------------------

def analyze_technologies(
    occupation_code,
    reported_skills,
    learning_goals
):

    technologies = pd.read_csv(
        DATA / "occupation_technology.csv",
        dtype={KEY: str}
    )

    technologies = technologies[
        technologies[KEY].eq(occupation_code)
    ].copy()

    if technologies.empty:
        return technologies

    technologies = technologies.dropna(
        subset=["Workplace Example"]
    )

    technologies["Priority"] = (
        technologies["In Demand"].eq("Y").astype(int) * 2
        + technologies["Hot Technology"].eq("Y").astype(int)
    )

    technologies = technologies.sort_values(
        ["Priority", "Workplace Example"],
        ascending=[False, True]
    )

    technologies = technologies.drop_duplicates(
        "Workplace Example"
    )

    assessment = technologies["Workplace Example"].apply(
        lambda name: assess_skill(
            name,
            reported_skills,
            learning_goals,
            technology=True
        )
    )

    return pd.concat(
        [technologies, assessment],
        axis=1
    )


# --------------------------------------------------
# 5. FIND OCCUPATION
# --------------------------------------------------

def find_occupation(query):

    catalog = pd.read_csv(
        DATA / "occupation_catalog.csv",
        dtype={KEY: str}
    )

    matches = catalog[
        catalog[KEY].eq(query)
        |
        catalog["Title"].str.casefold().eq(
            query.casefold()
        )
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one occupation for '{query}'. "
            f"Found {len(matches)}."
        )

    return matches.iloc[0]


# --------------------------------------------------
# 6. DISPLAY ANALYSIS
# --------------------------------------------------

def display_analysis(
    frame,
    columns,
    heading,
    top_n
):

    print(f"\n--- {heading} ---")

    if frame.empty:
        print("No occupational data available.")
        return

    reported_or_learning = frame[
        frame["Status"].ne("Not assessed")
    ]

    unassessed = frame[
        frame["Status"].eq("Not assessed")
    ].head(top_n)

    print("\nCandidate skill evidence:")

    if reported_or_learning.empty:
        print("No explicit skill matches identified.")
    else:
        print(
            reported_or_learning[columns]
            .to_string(index=False)
        )

    print("\nPriority areas to assess:")

    if unassessed.empty:
        print("No additional entries.")
    else:
        print(
            unassessed[columns]
            .to_string(index=False)
        )


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--occupation",
        required=True
    )

    parser.add_argument(
        "--skills",
        required=True
    )

    parser.add_argument(
        "--learning",
        default=""
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.top_n < 1:
        parser.error("--top-n must be positive.")

    occupation = find_occupation(
        args.occupation
    )

    reported_skills = parse_skills(args.skills)
    learning_goals = parse_skills(args.learning)

    code = occupation[KEY]

    print(f"\nOccupation: {occupation['Title']}")
    print(f"O*NET-SOC Code: {code}")

    competencies = analyze_competencies(
        code,
        reported_skills,
        learning_goals
    )

    technologies = analyze_technologies(
        code,
        reported_skills,
        learning_goals
    )

    display_analysis(
        competencies,
        [
            "Element Name",
            "Feature Type",
            "Importance",
            "Status",
            "Candidate_Evidence",
            "Learning_Interest"
        ],
        "COMPETENCY ANALYSIS",
        args.top_n
    )

    display_analysis(
        technologies,
        [
            "Workplace Example",
            "In Demand",
            "Hot Technology",
            "Status",
            "Candidate_Evidence",
            "Learning_Interest"
        ],
        "TECHNOLOGY ANALYSIS",
        args.top_n
    )


if __name__ == "__main__":
    main()