from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

OCCUPATION_INTELLIGENCE_DIR = (
    PROCESSED_DATA_DIR / "occupation_intelligence"
)

# Model directories
MODEL_DIR = PROJECT_ROOT / "models"

ARTIFACT_DIR = MODEL_DIR / "artifacts"

EVALUATION_DIR = MODEL_DIR / "evaluation"

# Shared datasets
OCCUPATION_PROFILES_PATH = (
    PROCESSED_DATA_DIR / "occupation_profiles.csv"
)

SKILL_CATALOG_PATH = (
    PROCESSED_DATA_DIR / "skill_concept_catalog.csv"
)

OCCUPATION_MAPPING_PATH = (
    PROCESSED_DATA_DIR / "occupation_concept_mapping.csv"
)

# Model configuration
EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)