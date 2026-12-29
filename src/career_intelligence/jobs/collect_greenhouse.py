
from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
from datetime import datetime, timezone
import csv
import html
import json
import re
import time

import pandas as pd
import requests


ROOT = PROJECT_ROOT
RAW_DIR = ROOT / "data" / "raw" / "job_postings"
BOARD_FILE = RAW_DIR / "employer_boards.csv"
RAW_FILE = RAW_DIR / "greenhouse_raw.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "job_postings.csv"

API_BASE = "https://boards-api.greenhouse.io/v1/boards"
HEADERS = {"User-Agent": "CareerIntelligenceAI/0.1 research project"}
REQUEST_TIMEOUT = 30


def html_to_text(value):
    """Convert HTML job descriptions into readable plain text."""
    if not value:
        return ""

    value = html.unescape(value)
    value = re.sub(r"(?i)<br\s*/?>", "\n", value)
    value = re.sub(r"(?i)</p\s*>", "\n", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n\s*\n+", "\n", value)

    return value.strip()


def fetch_board_jobs(board_token):
    """Fetch published jobs and their descriptions from one board."""
    url = f"{API_BASE}/{board_token}/jobs"

    response = requests.get(
        url,
        params={"content": "true"},
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    payload = response.json()
    return payload.get("jobs", [])


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not BOARD_FILE.exists():
        raise FileNotFoundError(
            f"Create the employer registry first: {BOARD_FILE}"
        )

    with open(BOARD_FILE, newline="", encoding="utf-8-sig") as file:
        boards = list(csv.DictReader(file))

    if not boards:
        raise ValueError("The employer registry has no employer rows.")

    collected = []
    errors = []

    with open(RAW_FILE, "a", encoding="utf-8") as raw_file:
        for board in boards:
            company = board["company"].strip()
            token = board["board_token"].strip()
            family = board.get("career_family", "").strip()

            if not company or not token:
                print("Skipping a row with a missing company or token.")
                continue

            if token == "replace_with_real_board_token":
                print(f"Skipping placeholder board token for {company}.")
                continue

            print(f"Fetching postings for {company}...")

            try:
                jobs = fetch_board_jobs(token)
                collected_at = datetime.now(timezone.utc).isoformat()

                for job in jobs:
                    # Preserve the API record for future reprocessing.
                    raw_record = {
                        "source": "greenhouse",
                        "company": company,
                        "board_token": token,
                        "collected_at": collected_at,
                        "job": job,
                    }
                    raw_file.write(json.dumps(raw_record) + "\n")

                    location = job.get("location") or {}
                    departments = job.get("departments") or []
                    offices = job.get("offices") or []

                    description_html = job.get("content") or ""

                    collected.append({
                        "source": "greenhouse",
                        "source_job_id": str(job.get("id", "")),
                        "company": company,
                        "board_token": token,
                        "career_family": family,
                        "title": job.get("title", ""),
                        "location": location.get("name", ""),
                        "department": "; ".join(
                            d.get("name", "") for d in departments
                            if d.get("name")
                        ),
                        "offices": "; ".join(
                            o.get("name", "") for o in offices
                            if o.get("name")
                        ),
                        "posting_url": job.get("absolute_url", ""),
                        "posting_updated_at": job.get("updated_at", ""),
                        "language": job.get("language", ""),
                        "description_html": description_html,
                        "description_text": html_to_text(description_html),
                        "collected_at": collected_at,
                    })

                print(f"  Retrieved {len(jobs)} postings.")

            except requests.RequestException as error:
                message = f"{company} ({token}): {error}"
                errors.append(message)
                print(f"  ERROR: {message}")

            except (ValueError, KeyError) as error:
                message = f"{company} ({token}): {error}"
                errors.append(message)
                print(f"  ERROR: {message}")

            # Be considerate of public endpoints.
            time.sleep(1)

    if not collected:
        print("\nNo postings were collected.")
        if errors:
            print("Check the board tokens and network access.")
        return

    new_data = pd.DataFrame(collected)

    # Preserve postings from previous runs, updating records when recollected.
    if OUTPUT_FILE.exists():
        old_data = pd.read_csv(OUTPUT_FILE, dtype=str).fillna("")
        combined = pd.concat([old_data, new_data], ignore_index=True)
    else:
        combined = new_data

    combined = combined.drop_duplicates(
        subset=["source", "board_token", "source_job_id"],
        keep="last",
    )

    combined.to_csv(OUTPUT_FILE, index=False)

    print("\n--- Collection summary ---")
    print(f"Retrieved this run: {len(new_data):,}")
    print(f"Unique postings in dataset: {len(combined):,}")
    print(f"Employers represented: {combined['company'].nunique():,}")
    print(f"Output CSV: {OUTPUT_FILE}")
    print(f"Raw JSONL: {RAW_FILE}")

    if errors:
        print("\n--- Boards that need attention ---")
        for error in errors:
            print(f"- {error}")


if __name__ == "__main__":
    main()
