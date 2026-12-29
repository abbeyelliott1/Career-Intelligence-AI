# Career Intelligence AI

**An intelligent career exploration and recommendation platform powered by natural language processing, occupational intelligence, and personalized ranking.**

Career Intelligence AI helps individuals identify career opportunities aligned with their professional experience, competencies, interests, and long-term career goals.

The platform combines structured occupational data, semantic retrieval, personalized recommendations, contextual skill normalization, and labor market intelligence to provide evidence-based career exploration and development guidance.

> **Project status:** Active development — core intelligence engine implemented and benchmarked. Unified application integration, API development, and standalone web deployment are in progress or planned.

---

## Project Overview

Traditional career exploration platforms frequently rely on job titles, keyword matching, or broad interest assessments. These approaches can overlook transferable competencies, professional context, and opportunities outside an individual's current occupation.

Career Intelligence AI investigates how machine learning and natural language processing can improve career discovery by incorporating:

- Professional experience and transferable competencies
- Technical and interpersonal skills
- Career interests and development goals
- Educational qualifications
- Occupational requirements
- Employment growth projections
- Labor market information

The objective is to develop an interpretable, data-driven career intelligence system capable of supporting informed career exploration and professional development.

---

## Key Results

| Metric | Result |
|---|---:|
| Structured occupational profiles | 1,016 |
| Alternative occupational titles | 54,269 |
| Standardized competency concepts | 161 |
| Occupations represented in contextual importance index | 911 |
| Competency-occupation importance records | 146,551 |
| Hybrid recommendation Hit@5 | 100% |
| Contextual normalization holdout Hit@5 | 100% |
| Relative improvement in holdout competency recall | 45% |
| Automated unit tests passing locally | 14 |

These results reflect preliminary development and holdout benchmarks. They should not be interpreted as validated performance across the general population.

---

## Core Capabilities

### Occupational Intelligence

Constructs structured occupational profiles using:

- Occupational descriptions
- Alternative job titles
- Knowledge requirements
- Technical and transferable skills
- Occupational abilities
- Work activities
- Occupational tasks
- Technology requirements
- Educational information

### Hybrid Semantic Career Matching

Combines lexical and semantic retrieval to identify occupations relevant to a candidate's professional background.

Implemented approaches include:

- TF-IDF lexical retrieval
- Transformer-based semantic embeddings
- Reciprocal rank fusion
- Hybrid occupational recommendation ranking

### Personalized Career Recommendations

Evaluates professional experience and career interests as separate recommendation signals.

Recommendation outputs can incorporate education alignment, employment projections, and occupational wage information.

### Context-Aware Skill Normalization

Maps natural language descriptions of professional experience to standardized occupational competency suggestions.

The contextual model combines semantic relevance with occupation-specific competency importance to improve interpretation across professional domains.

Suggested competencies require user confirmation and are not treated as verified proficiency.

### Skill Gap Analysis

Compares candidate-reported competencies and technologies against occupational requirements to identify development opportunities.

### Labor Market Intelligence

Enriches occupational recommendations with available information about:

- Median annual wages
- Projected employment growth
- Typical entry-level education
- Occupational preparation levels

Some detailed occupations share labor market statistics associated with broader SOC classifications.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy, SciPy |
| Machine learning | Scikit-learn, PyTorch |
| Natural language processing | Sentence Transformers, Hugging Face Transformers |
| Semantic embeddings | all-MiniLM-L6-v2 |
| Ranking | TF-IDF, cosine similarity, reciprocal rank fusion |
| Model evaluation | Hit@K, MRR, anchor recall |
| Current application prototype | Streamlit |
| Generative AI integration | Google Gemini SDK |
| Testing | Python unittest |
| Version control | Git, GitHub |
| Planned backend | FastAPI |
| Planned frontend | React or Next.js |

The project's core retrieval methods use pretrained language representations and custom ranking algorithms. The transformer model has not been trained from scratch or fine-tuned as part of the current implementation.

---

## Data Sources

### O*NET

[O*NET Resource Center](https://www.onetcenter.org/)

Provides occupational intelligence, including skills, abilities, knowledge, work activities, tasks, alternative job titles, education requirements, and technology information.

### Bureau of Labor Statistics

[BLS Employment Projections](https://www.bls.gov/emp/)

Provides employment projections, occupational growth information, and education-related labor market indicators.

BLS occupational statistics are integrated into the recommendation pipeline using SOC-based occupational alignment.

### Employer Job Postings

Employer job postings are included in experimental ingestion and extraction pipelines to support future job-market recommendation capabilities.

Live job matching is not yet a fully integrated capability of the current recommendation engine.

---

## System Architecture

The project uses a modular architecture that separates data engineering, model retrieval, recommendation logic, competency analysis, and evaluation.

```mermaid
flowchart TD
    A["O*NET Data"] --> C["Data Processing"]
    B["BLS Data"] --> C

    C --> D["Occupational Knowledge Base"]

    D --> E["Occupational Profiles"]
    D --> F["Competency Catalog"]
    D --> G["Occupational Importance Index"]

    E --> H["TF-IDF Retrieval"]
    E --> I["Semantic Retrieval"]

    H --> J["Hybrid Ranking"]
    I --> J

    J --> K["Personalized Recommendations"]

    F --> L["Semantic Skill Normalization"]
    L --> M["Contextual Reranking"]
    G --> M

    D --> N["Skill Gap Analysis"]
    D --> O["Labor Market Enrichment"]

    K --> P["Career Intelligence Service - Planned"]
    M --> P
    N --> P
    O --> P

    P --> Q["FastAPI Backend - Planned"]
    Q --> R["Standalone Web Application - Planned"]
```

The unified service, API, and standalone frontend represent planned integration layers. The underlying retrieval, normalization, and analysis modules have been developed separately.

---

## Model Methodology

### 1. TF-IDF Retrieval

Occupational profiles are converted into sparse numerical representations using term frequency-inverse document frequency.

Candidate experience descriptions are transformed using the same vectorizer, and occupations are ranked according to their lexical similarity.

This approach establishes an interpretable retrieval baseline.

### 2. Semantic Retrieval

Transformer-generated embeddings represent occupational descriptions and candidate experience in a shared semantic space.

The implementation uses the pretrained model:

`sentence-transformers/all-MiniLM-L6-v2`

Occupational representations incorporate separate dimensions of occupational information, including:

- Role information
- Occupational tasks
- Competencies
- Technology requirements

Similarity scores are combined to produce occupation rankings that extend beyond exact keyword overlap.

### 3. Hybrid Retrieval

Reciprocal rank fusion combines the rankings generated by lexical and semantic retrieval.

This approach leverages the complementary strengths of both methods without requiring their raw similarity scores to share an identical numerical scale.

### 4. Personalized Ranking

Professional experience and career interests are independently evaluated to distinguish existing candidate qualifications from desired professional direction.

Their recommendation rankings are combined using interpretable weighting.

Educational alignment and labor market intelligence provide supplementary decision-support information rather than hard eligibility decisions.

### 5. Contextual Competency Reranking

Semantic competency retrieval is enhanced using occupation-specific O*NET importance scores.

The initial contextual score is calculated as:

$$
C = S + \lambda \frac{I_o - \bar{I}}{4}
$$

Where:

- `C` is the contextual ranking score.
- `S` is the original semantic similarity.
- `I_o` is the competency importance for the supplied occupation.
- `I_bar` is the average competency importance across other occupations.
- `lambda` is the contextual weighting parameter.

The current experimental configuration uses:

- Contextual weight: 0.25
- Candidate retrieval pool: 30 concepts

Missing contextual information produces no contextual adjustment. Exact standardized label matches retain priority.

This model provides relative retrieval scores rather than calibrated probabilities of candidate proficiency.

---

## Model Evaluation

### Career Recommendation Benchmark

Three occupational retrieval approaches were evaluated using 10 manually constructed candidate profiles.

| Model | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.50 | 0.90 | 1.00 | 0.6275 |
| Semantic | 0.30 | 1.00 | 1.00 | 0.5583 |
| **Hybrid** | **0.50** | **1.00** | **1.00** | **0.7000** |

#### Key findings

- Hybrid retrieval achieved an 11.6% relative improvement in MRR@10 over the TF-IDF baseline.
- Hybrid retrieval returned an expected occupation within the top five results for every development benchmark profile.
- Lexical and semantic retrieval demonstrated complementary strengths.

[Recommendation benchmark results](models/evaluation/recommendation_model_comparison.csv)

### Contextual Skill Normalization

Contextual reranking was evaluated against the original semantic competency retrieval baseline.

The evaluation consists of:

- 12 development profiles across six professional domains.
- 16 previously unused holdout profiles across 10 professional domains.

Model parameters were preserved between development and holdout evaluation.

#### Development benchmark

| Model | Hit@5 | Anchor Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Semantic baseline | 0.9167 | 0.6667 | 0.7528 |
| **Contextual** | **1.0000** | **0.8194** | **0.8750** |

#### Holdout benchmark

| Model | Hit@5 | Anchor Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Semantic baseline | 0.8125 | 0.4167 | 0.6510 |
| **Contextual** | **1.0000** | **0.6042** | **0.7573** |

#### Key findings

- Holdout anchor recall improved by 18.75 percentage points, representing a 45% relative improvement.
- Holdout MRR@5 improved by approximately 16.3% relative to the semantic baseline.
- At least one expected competency was retrieved within the top five results for all 16 holdout profiles.
- Improvements were observed across multiple professional domains, including healthcare, education, graphic design, human resources, and mechanical engineering.

[Development benchmark results](models/evaluation/contextual_normalization_comparison.csv)

[Holdout benchmark results](models/evaluation/contextual_normalization_holdout_comparison.csv)

[Holdout performance by domain](models/evaluation/contextual_normalization_holdout_by_domain.csv)

### Evaluation Metrics

- **Hit@K:** Proportion of benchmark queries returning at least one expected result within the top K recommendations.
- **Anchor Recall@K:** Proportion of expected competency labels retrieved within the top K results, averaged across profiles.
- **Mean Reciprocal Rank (MRR):** Evaluates the ranking position of the first expected result.

### Evaluation Limitations

The current benchmarks are intentionally small and manually constructed. Expected competency labels are not exhaustive relevance judgments.

Occupational context is explicitly supplied during contextual normalization evaluation. Consequently, results measure the benefit of occupational context rather than the accuracy of automatically inferring that context.

Larger independently reviewed datasets are required to establish broader generalizability.

---

## Repository Structure

```text
Career-Intelligence-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── experiments/
│   ├── employment_growth/
│   └── legacy/
│
├── models/
│   ├── artifacts/
│   └── evaluation/
│
├── scripts/
│   └── diagnostics/
│
├── src/
│   └── career_intelligence/
│       ├── data_pipeline/
│       ├── evaluation/
│       ├── jobs/
│       ├── recommendations/
│       ├── retrieval/
│       ├── skills/
│       └── config.py
│
├── tests/
├── app.py
├── pyproject.toml
├── requirements-tested.txt
└── README.md
```

The source package separates reusable functionality from experimental implementations, diagnostic scripts, generated artifacts, and evaluation results.

---

## Getting Started

### Prerequisites

The development environment has been validated using Python 3.12.7 on macOS.

The recommendation and normalization pipelines require the relevant processed occupational datasets and generated model artifacts.

### Clone the repository

```bash
git clone https://github.com/abbeyelliott1/Career-Intelligence-AI.git
cd Career-Intelligence-AI
```

### Create an isolated Python environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements-tested.txt
python -m pip install -e . --no-deps
```

### Verify dependency compatibility

```bash
python -m pip check
```

### Runtime configuration

The following settings were used when validating transformer-based evaluations in the macOS development environment:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

The first transformer model download requires internet access.

Large source datasets and generated artifacts may require separate acquisition or regeneration. Full data acquisition and deployment automation remain areas of ongoing development.

---

## Example Usage

### Personalized Career Recommendations

```bash
python -m career_intelligence.recommendations.personalized_matcher \
  --background "Experience with Python, SQL, cloud computing, data engineering, analytics, and business stakeholders." \
  --interests "Customer-facing technical work, AI consulting, solution design, and technical demonstrations." \
  --education bachelors
```

The system returns ranked occupational recommendations based on professional background and career interests, supplemented by available educational and labor market information.

### Evaluate Career Recommendation Models

```bash
python -m career_intelligence.evaluation.evaluate_recommendations
```

### Evaluate Semantic Skill Normalization

```bash
python -m career_intelligence.evaluation.evaluate_skill_normalization
```

### Evaluate Contextual Skill Normalization

```bash
python -m career_intelligence.evaluation.evaluate_contextual_normalization
```

### Evaluate Contextual Model on Holdout Profiles

```bash
python -m career_intelligence.evaluation.evaluate_contextual_holdout
```

Evaluation CSV files are stored under `models/evaluation/`.

### Existing Application Prototype

```bash
python -m streamlit run app.py
```

The existing Streamlit interface is an earlier application prototype and does not yet expose all newly implemented recommendation and normalization capabilities.

The core model evaluation pipelines do not require a Gemini API key. Generative AI features, where used, require separate credential configuration.

---

## Testing and Quality Assurance

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Run architecture diagnostics:

```bash
python scripts/diagnostics/validate_architecture.py
```

The current development version has been validated locally with 14 passing unit tests.

Test coverage includes:

- Project configuration
- Educational alignment
- Hybrid ranking behavior
- Context-aware competency reranking
- Missing-context fallback
- Exact-match priority
- Occupational reference importance
- Ranking parameter validation

Automated GitHub Actions testing is tracked as an upcoming development task.

---

## Development Roadmap

### Phase 1 — Intelligence Engine Foundation

- [x] Occupational data integration
- [x] Structured occupational profiles
- [x] TF-IDF retrieval baseline
- [x] Semantic occupation retrieval
- [x] Hybrid recommendation ranking
- [x] Initial personalized recommendation model
- [x] Semantic competency normalization
- [x] Contextual competency reranking
- [x] Development and holdout benchmarking
- [x] Modular Python package architecture
- [x] Isolated development environment
- [x] Initial automated unit test suite

### Phase 2 — Integrated Recommendation Service

- [ ] Unified career intelligence service
- [ ] Contextual skill normalization integration
- [ ] Candidate competency confirmation workflow
- [ ] Integrated skill gap analysis
- [ ] Explainable recommendation outputs
- [ ] Automated GitHub Actions testing
- [ ] FastAPI backend

### Phase 3 — Public Application

- [ ] Standalone frontend
- [ ] Interactive career exploration workflow
- [ ] Career development recommendations
- [ ] Public API and application deployment
- [ ] User feedback collection

### Phase 4 — Advanced Career Intelligence

- [ ] Retrieval-augmented career advisor
- [ ] Learning-to-rank experimentation
- [ ] Expanded career preference modeling
- [ ] Improved live job posting integration
- [ ] Independently reviewed model evaluation datasets

Development progress is tracked through [GitHub Issues](https://github.com/abbeyelliott1/Career-Intelligence-AI/issues).

---

## Responsible AI and Known Limitations

Career Intelligence AI is intended as an exploratory decision-support tool rather than a system for determining employment eligibility or professional aptitude.

Important considerations include:

- Occupation recommendations are not guarantees of employment or individual career success.
- Semantic competency suggestions require confirmation by the individual.
- Occupational preparation and educational distributions do not establish individual eligibility.
- Salary and growth information may correspond to broader occupational classifications.
- Labor market data represents published estimates and projections.
- Model performance requires further validation across different professional backgrounds and sources of candidate information.
- The system should communicate uncertainty and distinguish unavailable evidence from confirmed skill gaps.

API credentials and environment secrets should never be included in version control.

---

## Author

**Abbey Elliott**

Independent applied AI and machine learning project exploring occupational intelligence, natural language processing, recommendation systems, data engineering, and AI application development.

[GitHub Profile](https://github.com/abbeyelliott1)

---

## Acknowledgments

This project builds upon occupational and labor market datasets provided by O*NET and the U.S. Bureau of Labor Statistics, as well as open-source machine learning and natural language processing libraries.

Source-specific attribution, licensing requirements, and published data documentation should be consulted when reusing or redistributing underlying datasets.