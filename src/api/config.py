
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "recommendation_pipeline.joblib"

MODEL_PATH = Path(
    os.getenv(
        "RECOMMENDATION_MODEL_PATH",
        str(DEFAULT_MODEL_PATH),
    )
)
