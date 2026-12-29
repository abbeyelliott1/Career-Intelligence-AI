# Career Navigator AI — Data Integration Notes

## What this version integrates

- **O*NET occupation catalog**: occupational titles and descriptions.
- **O*NET skill requirements**: existing skills, importance and level values used for career-fit heuristics.
- **O*NET technology associations**: technologies associated with an occupation.
- **O*NET task statements**: examples of work performed in a role.
- **O*NET education distributions**: most common reported education level and percentage reporting job-related professional certification, where available.
- **BLS employment projections**: projected employment change, annual openings, wage and typical entry education fields already present in the processed career data.
- **Job postings**: the app now searches the collected `job_postings.csv` dataset (7,152 rows in the supplied snapshot), not only the one successfully Gemini-extracted posting. It labels unextracted descriptions separately from AI-extracted requirements.
- **Certification catalog**: a starter list of credentials across data/cloud, analytics, AI/ML, cybersecurity, project/product management, business analysis, marketing, finance and supply chain. Recommendations are keyword-based leads to official provider pages, not claims that a credential is required.

## Important data coverage caveats

The included job snapshot currently represents nine employers using Greenhouse public job boards. It is much larger than the extracted pilot, but it is not a representative sample of the whole labor market. A Greenhouse job is a current/opening snapshot and may disappear or change. Do not interpret the posting count as the number of jobs nationally.

The certification list is intentionally a curated starting catalog, not an exhaustive credential database. Provider names, exam names, fees, prerequisites and availability can change. The app links to provider pages so users can verify current details.

## Recommended next data steps

1. Expand `data/raw/job_postings/employer_boards.csv` with validated public job-board tokens from a broader set of employers and sectors (healthcare, manufacturing, finance, government/nonprofit, retail, energy and professional services), then run `python src/collect_greenhouse.py`.
2. Deduplicate and normalize postings across providers; keep the posting URL, employer, location, date collected and source on every record.
3. Run Gemini extraction on a manageable, diverse sample first (for example, 100–300 postings across role families), track failures and API usage, and retain the original description as provenance.
4. Build a skill/certification evidence table that links each suggestion to source fields or official credential pages. Avoid inventing certification requirements from job titles alone.
5. Save the trained employment-growth classifier and use its predicted category/probabilities alongside observed BLS projections, with a clear distinction between model prediction and published BLS data.
6. Only after the data sources and recommendation logic are reliable, redesign the interface and move the skill assessment out of the sidebar into a more user-friendly profile step.

## How the app matches postings

The app scores collected posting text against selected skill names, the current role and the top recommended occupation titles. This is a lightweight keyword-ranking baseline, not semantic retrieval and not a hiring-probability estimate. A next iteration could use TF-IDF or embeddings for retrieval, followed by reranking and evidence-grounded requirement extraction.
