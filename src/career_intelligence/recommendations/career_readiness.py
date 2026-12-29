from pathlib import Path
from career_intelligence.config import PROJECT_ROOT

import pandas as pd


ROOT = PROJECT_ROOT

BLS_PATH = (
    ROOT / "data" / "processed"
    / "employment_projections.csv"
)

BLS_COLUMNS = {
    "Typical Entry-Level Education": "BLS_Entry_Education",
    "Employment Percent Change, 2025-2035": "Projected_Growth",
    "Median Annual Wage 2025": "Median_Annual_Wage",
    "Occupational Openings, 2025-2035 Annual Average": "Annual_Openings",
    "Work Experience in a Related Occupation": "Related_Experience",
    "Typical On-the-Job Training": "Typical_Training"
}

EDUCATION_LEVELS = {
    "no formal educational credential": 0,
    "high school diploma or equivalent": 1,
    "some college, no degree": 2,
    "associate's degree": 3,
    "bachelor's degree": 4,
    "master's degree": 5,
    "doctoral or professional degree": 6
}

CANDIDATE_EDUCATION = {
    "no_formal": 0,
    "high_school": 1,
    "some_college": 2,
    "associate": 3,
    "bachelors": 4,
    "masters": 5,
    "doctorate_or_professional": 6
}


# --------------------------------------------------
# 1. LOAD LABOR MARKET DATA
# --------------------------------------------------

def load_market_data():

    market = pd.read_csv(
        BLS_PATH,
        dtype={"SOC Code": str}
    )

    available_columns = [
        column for column in BLS_COLUMNS
        if column in market.columns
    ]

    market = market[
        ["SOC Code"] + available_columns
    ].copy()

    market = market.dropna(subset=["SOC Code"])

    if market["SOC Code"].duplicated().any():
        raise ValueError(
            "Duplicate SOC codes found in BLS data."
        )

    market = market.rename(columns={
        "SOC Code": "SOC_Code",
        **BLS_COLUMNS
    })

    return market


# --------------------------------------------------
# 2. EDUCATION ALIGNMENT
# --------------------------------------------------

def assess_education(candidate_education, typical_education):

    if pd.isna(typical_education):
        return "Occupational education data unavailable"

    if candidate_education not in CANDIDATE_EDUCATION:
        return "Candidate education unknown"

    normalized = (
        str(typical_education)
        .strip()
        .lower()
        .replace("’", "'")
    )

    if normalized not in EDUCATION_LEVELS:
        return "Review credential-specific requirements"

    candidate_level = CANDIDATE_EDUCATION[
        candidate_education
    ]

    occupational_level = EDUCATION_LEVELS[
        normalized
    ]

    if candidate_level >= occupational_level:
        return "At or above typical education level"

    return "Below typical education level"


# --------------------------------------------------
# 3. ENRICH OCCUPATIONAL RECOMMENDATIONS
# --------------------------------------------------

def enrich_recommendations(
    recommendations,
    profiles,
    candidate_education=None
):

    occupation_codes = profiles[
        ["ONET_SOC_Code", "SOC_Code"]
    ].copy()

    enriched = recommendations.merge(
        occupation_codes,
        on="ONET_SOC_Code",
        how="left",
        validate="one_to_one"
    )

    market = load_market_data()

    enriched = enriched.merge(
        market,
        on="SOC_Code",
        how="left",
        validate="many_to_one",
        indicator="Market_Data_Status"
    )

    if "BLS_Entry_Education" not in enriched.columns:
        enriched["BLS_Entry_Education"] = pd.NA

    enriched["Education_Alignment"] = (
        enriched["BLS_Entry_Education"]
        .apply(
            lambda education: assess_education(
                candidate_education,
                education
            )
        )
    )

    return enriched