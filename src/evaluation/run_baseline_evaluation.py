import json
from pathlib import Path

import pandas as pd

from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline
)
from src.evaluation.baseline_evaluator import BaselineEvaluator


# --------------------------------------------------
# 1. Load MovieLens datasets
# --------------------------------------------------

DATA_DIR = Path("data/raw")

datasets = {
    "movies": pd.read_csv(DATA_DIR / "movies.csv"),
    "ratings": pd.read_csv(DATA_DIR / "ratings.csv"),
    "tags": pd.read_csv(DATA_DIR / "tags.csv"),
    "links": pd.read_csv(DATA_DIR / "links.csv"),
}


# --------------------------------------------------
# 2. Train models using the training split
# --------------------------------------------------

pipeline = RecommendationTrainingPipeline(
    k_neighbors=20,
    min_ratings=20
)

pipeline.fit(datasets)


# --------------------------------------------------
# 3. Evaluate individual recommendation models
# --------------------------------------------------

evaluator = BaselineEvaluator(
    k=10,
    relevance_threshold=4.0
)

results = evaluator.evaluate(pipeline)


# --------------------------------------------------
# 4. Display evaluation results
# --------------------------------------------------

print("\n========== BASELINE EVALUATION ==========")
print("Evaluation split: Validation")
print("Top K: 10")
print("Relevance threshold: 4.0")
print("")

for model_name, metrics in results.items():
    print(f"\n----- {model_name.upper()} -----")

    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric_name}: {value:.4f}")
        else:
            print(f"{metric_name}: {value}")


# --------------------------------------------------
# 5. Save results as JSON
# --------------------------------------------------

report_dir = Path("reports")
report_dir.mkdir(parents=True, exist_ok=True)

report_path = report_dir / "baseline_evaluation.json"

report = {
    "evaluation_type": "baseline",
    "split": "validation",
    "k": evaluator.k,
    "relevance_threshold": evaluator.evaluator.relevance_threshold,
    "catalog_size": pipeline.interaction_matrix.shape[1],
    "metrics": results
}

with report_path.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, allow_nan=False)

print(f"\nEvaluation report saved to: {report_path}")