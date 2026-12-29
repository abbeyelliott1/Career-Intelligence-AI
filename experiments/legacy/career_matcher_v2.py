
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd


ROOT = PROJECT_ROOT
DATA = ROOT / "data" / "processed"
OUTPUT = DATA / "matching_results"
OUTPUT.mkdir(parents=True, exist_ok=True)


# Example profile only. These are test ratings, not verified abilities.
PROFILE = {
    "experience_level": "early_career",
    "education": "bachelors",
    "goal": "discover",
    "skills": {
        "Python": 2,
        "SQL and data modeling": 3,
        "Analytics and business metrics": 3,
        "Machine learning": 2,
        "Communication": 4,
    },
}


def load_inputs():
    occupations = pd.read_csv(
        DATA / "occupations.csv",
        dtype={"SOC Code": str},
    )
    skills = pd.read_csv(
        DATA / "skills.csv",
        dtype={"SOC Code": str},
    )
    careers = pd.read_csv(
        DATA / "career_dataset.csv",
        dtype={"SOC Code": str},
    )
    mapping = pd.read_csv(DATA / "skill_mapping.csv")

    skills["Data_Value"] = pd.to_numeric(
        skills["Data_Value"], errors="coerce"
    )

    importance = skills[skills["Scale ID"] == "IM"].pivot_table(
        index="SOC Code",
        columns="Element Name",
        values="Data_Value",
        aggfunc="mean",
    )

    levels = skills[skills["Scale ID"] == "LV"].pivot_table(
        index="SOC Code",
        columns="Element Name",
        values="Data_Value",
        aggfunc="mean",
    )

    return occupations, careers, mapping, importance, levels


def map_candidate_skills(profile, mapping, available_skills):
    ratings = profile["skills"]
    mapped = {}
    unmapped = []

    for candidate_skill, rating in ratings.items():
        if not 1 <= rating <= 5:
            raise ValueError(
                f"{candidate_skill} must have a rating from 1 to 5."
            )

        matches = mapping.loc[
            mapping["candidate_skill"] == candidate_skill,
            "onet_skill",
        ].tolist()

        valid_matches = [
            skill for skill in matches if skill in available_skills
        ]

        if not valid_matches:
            unmapped.append(candidate_skill)
            continue

        for skill in valid_matches:
            # Explicit proxy: a candidate rating is provisionally
            # assigned to each mapped O*NET skill.
            mapped[skill] = float(rating)

    print("\nCandidate competencies without an O*NET skill mapping:")
    print(unmapped if unmapped else "None")

    return mapped, unmapped


def minmax_by_skill(frame):
    minimum = frame.min(axis=0)
    maximum = frame.max(axis=0)
    span = (maximum - minimum).replace(0, 1)

    return (frame - minimum) / span


def rank_careers(
    occupations,
    careers,
    importance,
    levels,
    candidate_ratings,
    unmapped,
    top_n=15,
):
    assessed = [
        skill for skill in candidate_ratings
        if skill in importance.columns and skill in levels.columns
    ]

    if not assessed:
        raise ValueError(
            "No candidate skills matched the O*NET catalog."
        )

    # Normalize occupational skill levels across occupations.
    normalized_levels = minmax_by_skill(levels[assessed])

    candidate = pd.Series({
        skill: (rating - 1) / 4
        for skill, rating in candidate_ratings.items()
        if skill in assessed
    })

    # O*NET importance determines how much each assessed skill counts.
    weights = importance[assessed].reindex(
        normalized_levels.index
    )

    # A score of 100 means the normalized profiles align perfectly.
    # It is not a probability of being hired.
    differences = normalized_levels.sub(candidate, axis="columns").abs()
    valid = differences.notna() & weights.notna()

    weighted_difference = differences.where(valid, 0).mul(
        weights.where(valid, 0)
    )
    weighted_total = weights.where(valid, 0).sum(axis=1)

    fit = (
        100 * (
            1 - weighted_difference.sum(axis=1)
            / weighted_total.replace(0, float("nan"))
        )
    )

    # How much of the occupation's total O*NET importance is covered
    # by the skills we can currently assess?
    all_weights = importance.reindex(normalized_levels.index)
    total_importance = all_weights.sum(axis=1)
    assessed_importance = all_weights[assessed].sum(axis=1)

    coverage = (
        100 * assessed_importance
        / total_importance.replace(0, float("nan"))
    )

    results = occupations.copy()
    results["Skill Alignment"] = results["SOC Code"].map(fit)
    results["Assessment Coverage"] = results["SOC Code"].map(coverage)

    market_columns = [
        "SOC Code",
        "Employment Percent Change, 2025-2035",
        "Median Annual Wage 2025",
        "Occupational Openings, 2025-2035 Annual Average",
        "Typical Entry-Level Education",
    ]

    market = careers[
        [column for column in market_columns if column in careers.columns]
    ].drop_duplicates("SOC Code")

    results = results.merge(market, on="SOC Code", how="left")
    results = results.dropna(subset=["Skill Alignment"])

    results = results.sort_values(
        ["Skill Alignment", "Assessment Coverage"],
        ascending=False,
    ).head(top_n).reset_index(drop=True)

    # Produce gaps for each recommended occupation.
    gap_rows = []

    for _, occupation in results.iterrows():
        soc = occupation["SOC Code"]

        if soc not in normalized_levels.index:
            continue

        for skill in assessed:
            required = normalized_levels.at[soc, skill]
            rating = candidate[skill]

            if pd.isna(required):
                continue

            gap = max(0.0, required - rating)
            importance_value = importance.at[soc, skill]

            gap_rows.append({
                "SOC Code": soc,
                "Occupation": occupation["Title"],
                "Skill": skill,
                "Candidate Rating": candidate_ratings[skill],
                "Normalized Candidate Rating": rating,
                "Normalized Occupational Level": required,
                "Gap": gap,
                "Gap Priority": gap * importance_value,
            })

    gaps = pd.DataFrame(gap_rows)

    if not gaps.empty:
        gaps = gaps.sort_values(
            ["SOC Code", "Gap Priority"],
            ascending=[True, False],
        )
        gaps["Gap Rank"] = gaps.groupby("SOC Code")[
            "Gap Priority"
        ].rank(method="first", ascending=False)

    return results, gaps, unmapped


def main():
    occupations, careers, mapping, importance, levels = load_inputs()

    candidate_ratings, unmapped = map_candidate_skills(
        PROFILE,
        mapping,
        set(importance.columns),
    )

    matches, gaps, unmapped = rank_careers(
        occupations,
        careers,
        importance,
        levels,
        candidate_ratings,
        unmapped,
    )

    matches.to_csv(OUTPUT / "career_matches_v2.csv", index=False)
    gaps.to_csv(OUTPUT / "skill_gaps_v2.csv", index=False)

    print("\nTop career matches:")
    print(matches[[
        "Title",
        "Skill Alignment",
        "Assessment Coverage",
        "Employment Percent Change, 2025-2035",
        "Median Annual Wage 2025",
    ]].to_string(index=False))

    print("\nHighest-priority gaps for recommended careers:")
    print(gaps[gaps["Gap Rank"] <= 3].to_string(index=False))

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()
