"""Train and persist the project's production recommendation pipeline.

Expected MovieLens files:
    data/raw/movies.csv
    data/raw/ratings.csv
    data/raw/tags.csv   (optional)

Run from the project root:
    python train_recommendation_pipeline.py

Output:
    models/recommendation_pipeline.joblib
"""

from pathlib import Path
import sys

import pandas as pd

# Ensure imports work when this script is run from the project root or by path.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation.training_pipeline import RecommendationTrainingPipeline
from src.recommendation.model_persistence import ModelPersistence


DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_PATH = PROJECT_ROOT / "models" / "recommendation_pipeline.joblib"


def load_dataset(filename: str, required: bool = True):
    path = DATA_DIR / filename
    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"Required dataset not found: {path}\n"
                "Extract ml-latest-small.zip into data/raw/ so that "
                "movies.csv and ratings.csv are directly inside data/raw/."
            )
        return None

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Dataset is empty: {path}")
    print(f"Loaded {filename}: {frame.shape[0]:,} rows x {frame.shape[1]} columns")
    return frame


def main() -> None:
    print("========== LOADING MOVIELENS DATA ==========")
    movies = load_dataset("movies.csv")
    ratings = load_dataset("ratings.csv")
    tags = load_dataset("tags.csv", required=False)
    links = load_dataset('links.csv',required=False)

    datasets = {"movies": movies, "ratings": ratings}
    if tags is not None:
        datasets["tags"] = tags

    print("\n========== TRAINING RECOMMENDATION PIPELINE ==========")
    pipeline = RecommendationTrainingPipeline(
        k_neighbors=20,
        min_ratings=20,
        max_features=None,
    )
    pipeline.fit(datasets)

    print("\n========== SAVING MODEL ARTIFACT ==========")
    saved_path = ModelPersistence.save(pipeline, MODEL_PATH)
    print(f"Model saved successfully: {saved_path}")
    print(f"Artifact size: {saved_path.stat().st_size / (1024 * 1024):.2f} MB")

    # Verify that the saved artifact can be loaded by the API's loader.
    loaded_pipeline = ModelPersistence.load(MODEL_PATH)
    if not loaded_pipeline.is_fitted:
        raise RuntimeError("Saved pipeline verification failed: pipeline is not fitted.")

    print("Verification successful: fitted RecommendationTrainingPipeline loaded.")
    print("You can now start the API with:")
    print("uvicorn src.api.main:app --reload")


if __name__ == "__main__":
    main()
