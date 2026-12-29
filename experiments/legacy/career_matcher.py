
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd


# Project paths
ROOT = PROJECT_ROOT
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "processed" / "matching_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    occupations = pd.read_csv(
        DATA_DIR / "occupations.csv",
        dtype={"SOC Code": str},
    )

    skills = pd.read_csv(
        DATA_DIR / "skills.csv",
        dtype={"SOC Code": str},
    )

    careers = pd.read_csv(
        DATA_DIR / "career_dataset.csv",
        dtype={"SOC Code": str},
    )

    return occupations, skills, careers


def build_skill_matrix(skills):
    # Keep the importance and level measures separate.
    skills = skills.copy()
    skills["Data_Value"] = pd.to_numeric(
        skills["Data_Value"], errors="coerce"
    )

    importance = skills[
        skills["Scale ID"] == "IM"
    ].pivot_table(
        index="SOC Code",
        columns="Element Name",
        values="Data_Value",
        aggfunc="mean",
    )

    levels = skills[
        skills["Scale ID"] == "LV"
    ].pivot_table(
        index="SOC Code",
        columns="Element Name",
        values="Data_Value",
        aggfunc="mean",
    )

    return importance, levels


def rank_careers(
    occupations,
    careers,
    importance,
    levels,
    candidate_skills,
    top_n=10,
):
    """
    candidate_skills:
        Dictionary mapping skill names to self-ratings from 1 to 5.

    Example:
        {"Active Listening": 4, "Writing": 3}
    Unrated skills should be omitted rather than assigned zero.
    """

    ratings = {
        skill: float(rating)
        for skill, rating in candidate_skills.items()
        if rating is not None
    }

    if not ratings:
        raise ValueError("Provide at least one rated skill.")

    invalid = {
        skill: rating
        for skill, rating in ratings.items()
        if not 1 <= rating <= 5
    }
    if invalid:
        raise ValueError(
            f"Skill ratings must be between 1 and 5: {invalid}"
        )

    known_skills = set(importance.columns)
    unknown_skills = set(ratings) - known_skills

    if unknown_skills:
        raise ValueError(
            "These skills were not found in the O*NET skill data: "
            f"{sorted(unknown_skills)}"
        )

    # Only compare skills the candidate has actually rated.
    assessed_skills = list(ratings.keys())
    weights = importance[assessed_skills].copy()

    # O*NET importance ratings are weights, not candidate proficiency.
    rating_values = pd.Series(ratings)
    weighted_scores = weights.mul(rating_values, axis="columns")
    valid_weights = weights.notna()

    numerator = weighted_scores.sum(axis=1, min_count=1)
    denominator = weights.where(valid_weights).sum(axis=1)

    match_score = (
        numerator.div(denominator.replace(0, float("nan"))) / 5 * 100
    )

    results = occupations.copy()
    results["Match Score"] = results["SOC Code"].map(match_score)

    # Add market context. Missing data remains missing.
    market_columns = [
        "SOC Code",
        "Employment Percent Change, 2025-2035",
        "Median Annual Wage 2025",
        "Occupational Openings, 2025-2035 Annual Average",
        "Typical Entry-Level Education",
    ]

    market = careers[
        [c for c in market_columns if c in careers.columns]
    ].drop_duplicates("SOC Code")

    results = results.merge(
        market,
        on="SOC Code",
        how="left",
    )

    results = results.dropna(subset=["Match Score"])
    results = results.sort_values(
        "Match Score", ascending=False
    ).head(top_n).reset_index(drop=True)

    # Explain each match with its highest-priority skill gaps.
    gap_records = []

    for _, occupation in results.iterrows():
        soc = occupation["SOC Code"]
        occupation_importance = importance.loc[
            soc
        ] if soc in importance.index else pd.Series(dtype=float)

        occupation_levels = levels.loc[
            soc
        ] if soc in levels.index else pd.Series(dtype=float)

        for skill, candidate_rating in ratings.items():
            importance_value = occupation_importance.get(skill)

            if pd.isna(importance_value):
                continue

            # Higher importance + lower self-rating = higher priority.
            gap_priority = importance_value * (5 - candidate_rating)

            gap_records.append({
                "SOC Code": soc,
                "Occupation": occupation["Title"],
                "Skill": skill,
                "Candidate Rating": candidate_rating,
                "Occupation Skill Importance": importance_value,
                "Occupation Skill Level": occupation_levels.get(skill),
                "Gap Priority": gap_priority,
            })

    gaps = pd.DataFrame(gap_records)

    if not gaps.empty:
        gaps = gaps.sort_values(
            ["SOC Code", "Gap Priority"],
            ascending=[True, False],
        )

        gaps["Gap Rank"] = (
            gaps.groupby("SOC Code")["Gap Priority"]
            .rank(method="first", ascending=False)
        )

        gaps = gaps[gaps["Gap Rank"] <= 3]

    return results, gaps


def main():
    occupations, skills, careers = load_data()
    importance, levels = build_skill_matrix(skills)

    # DEMO PROFILE ONLY: replace these ratings with a real candidate's
    # self-assessment before interpreting the output.
    available_skills = sorted(importance.columns)
    candidate_skills = {
        skill: 3 for skill in available_skills
    }

    print("Skills available for self-assessment:")
    for skill in available_skills:
        print(f" - {skill}")

    matches, gaps = rank_careers(
        occupations=occupations,
        careers=careers,
        importance=importance,
        levels=levels,
        candidate_skills=candidate_skills,
        top_n=10,
    )

    matches_path = OUTPUT_DIR / "career_matches.csv"
    gaps_path = OUTPUT_DIR / "skill_gaps.csv"

    matches.to_csv(matches_path, index=False)
    gaps.to_csv(gaps_path, index=False)

    display_columns = [
        "Title",
        "Match Score",
        "Employment Percent Change, 2025-2035",
        "Median Annual Wage 2025",
    ]

    print("\nTop career matches:")
    print(matches[display_columns].to_string(index=False))

    print("\nPriority skill gaps:")
    print(gaps.to_string(index=False))

    print(f"\nSaved matches to: {matches_path}")
    print(f"Saved skill gaps to: {gaps_path}")


if __name__ == "__main__":
    main()
