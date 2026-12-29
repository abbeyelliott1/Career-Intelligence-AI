from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import json
import pandas as pd
from rapidfuzz import process, fuzz

ROOT = PROJECT_ROOT
PROCESSED_DIR = ROOT / "data" / "processed"
OCCUPATION_DATA = PROCESSED_DIR / "occupation_intelligence"

EXTRACTION_RESULTS = PROCESSED_DIR / "extraction_pilot_50.csv"
OUTPUT_MAPPED = PROCESSED_DIR / "normalized_job_skills.csv"

def load_onet_baseline():
    """Load O*NET technologies and skill requirements as reference dictionaries."""
    tech_df = pd.read_csv(OCCUPATION_DATA / "occupation_technology.csv")
    valid_techs = tech_df["Element Name"].dropna().unique().tolist()
    
    req_df = pd.read_csv(OCCUPATION_DATA / "occupation_skill_requirements.csv")
    valid_skills = req_df["Element Name"].dropna().unique().tolist()
    
    return valid_techs, valid_skills

def match_term(term, choices, threshold=80):
    """Find the closest matching O*NET baseline term using fuzzy matching."""
    if not choices or not term:
        return None
    result = process.extractOne(term, choices, scorer=fuzz.WRatio)
    if result and result[1] >= threshold:
        return result[0]
    return None

def main():
    if not EXTRACTION_RESULTS.exists():
        raise FileNotFoundError(f"Extraction results not found at {EXTRACTION_RESULTS}. Run extract_job_requirements.py first.")

    df = pd.read_csv(EXTRACTION_RESULTS)
    valid_techs, valid_skills = load_onet_baseline()
    
    mapped_records = []

    print(f"Normalizing skills and technologies across {len(df)} job postings...")

    for _, row in df.iterrows():
        if row.get("extraction_status") != "success":
            continue
            
        job_id = row.get("source_job_id")
        company = row.get("company")
        title = row.get("title")
        role_family = row.get("role_family")

        # Parse JSON stored arrays safely
        try:
            tech_raw = row.get("technologies", "[]")
            technologies = json.loads(tech_raw) if pd.notna(tech_raw) and tech_raw != "" else []
        except (json.JSONDecodeError, TypeError):
            technologies = []

        try:
            skill_raw = row.get("required_skills", "[]")
            required_skills = json.loads(skill_raw) if pd.notna(skill_raw) and skill_raw != "" else []
        except (json.JSONDecodeError, TypeError):
            required_skills = []

        # Map technologies to O*NET
        for tech in technologies:
            matched = match_term(tech, valid_techs)
            mapped_records.append({
                "source_job_id": job_id,
                "company": company,
                "title": title,
                "role_family": role_family,
                "extracted_term": tech,
                "matched_onet_term": matched,
                "match_type": "technology",
                "is_mapped": matched is not None
            })

        # Map skills to O*NET
        for skill in required_skills:
            matched = match_term(skill, valid_skills)
            mapped_records.append({
                "source_job_id": job_id,
                "company": company,
                "title": title,
                "role_family": role_family,
                "extracted_term": skill,
                "matched_onet_term": matched,
                "match_type": "skill",
                "is_mapped": matched is not None
            })

    mapped_df = pd.DataFrame(mapped_records)

    if mapped_df.empty:
        print("\n--- Normalization Summary ---")
        print("Warning: No terms were extracted or evaluated from the postings. Check your extraction results file content.")
        return

    mapped_df.to_csv(OUTPUT_MAPPED, index=False)

    total_terms = len(mapped_df)
    mapped_count = mapped_df['is_mapped'].sum()
    pct = (mapped_count / total_terms * 100) if total_terms > 0 else 0

    print("\n--- Normalization Summary ---")
    print(f"Total extracted terms evaluated: {total_terms:,}")
    print(f"Successfully mapped to O*NET: {mapped_count:,} ({pct:.1f}%)")
    print(f"Saved normalized output to: {OUTPUT_MAPPED}")

if __name__ == "__main__":
    main()