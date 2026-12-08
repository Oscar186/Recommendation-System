
import json
from pathlib import Path

import pandas as pd

from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline,
)
from src.evaluation.baseline_evaluator import BaselineEvaluator
from src.recommendation.hybrid_recommender import HybridRecommender

DATA_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

datasets = {
    "movies": pd.read_csv(DATA_DIR / "movies.csv"),
    "ratings": pd.read_csv(DATA_DIR / "ratings.csv"),
    "tags": pd.read_csv(DATA_DIR / "tags.csv"),
    "links": pd.read_csv(DATA_DIR / "links.csv"),
}

pipeline = RecommendationTrainingPipeline(
    k_neighbors=20,
    min_ratings=20,
)
pipeline.fit(datasets)

evaluator = BaselineEvaluator(
    k=10,
    relevance_threshold=4.0,
)


def save_json(filename, data):
    path = REPORT_DIR / filename
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)
    print(f"Saved: {path}")


# --------------------------------------------------
# 1. Baseline evaluation
# --------------------------------------------------

baseline_results = evaluator.evaluate(pipeline)

baseline_report = {
    "evaluation_type": "baseline",
    "split": "validation",
    "k": evaluator.k,
    "relevance_threshold": 4.0,
    "catalog_size": pipeline.interaction_matrix.shape[1],
    "metrics": baseline_results,
}

save_json("baseline_evaluation.json", baseline_report)


# --------------------------------------------------
# 2. Hybrid weight tuning on validation only
# --------------------------------------------------

weight_configs = {
    "current": {
        "limited": {
            "content": 0.35,
            "collaborative": 0.25,
            "popularity": 0.40,
        },
        "strong": {
            "content": 0.40,
            "collaborative": 0.45,
            "popularity": 0.15,
        },
    },
    "popularity_focused": {
        "limited": {
            "content": 0.30,
            "collaborative": 0.20,
            "popularity": 0.50,
        },
        "strong": {
            "content": 0.35,
            "collaborative": 0.40,
            "popularity": 0.25,
        },
    },
    "balanced": {
        "limited": {
            "content": 0.34,
            "collaborative": 0.33,
            "popularity": 0.33,
        },
        "strong": {
            "content": 0.34,
            "collaborative": 0.33,
            "popularity": 0.33,
        },
    },
    "content_focused": {
        "limited": {
            "content": 0.45,
            "collaborative": 0.20,
            "popularity": 0.35,
        },
        "strong": {
            "content": 0.50,
            "collaborative": 0.35,
            "popularity": 0.15,
        },
    },
}

tuning_results = {}

for config_name, config in weight_configs.items():
    print(f"\n========== TUNING: {config_name} ==========")

    # The evaluator accepts one weight dictionary for both history groups.
    # Evaluate each group-specific configuration separately below.
    # Combine the two results by evaluating users with the matching history
    # configuration through the hybrid model's normal history selection.

    from src.recommendation.hybrid_recommender import HybridRecommender

    # Use the configured history-specific weights directly.
    hybrid = HybridRecommender(
        training_pipeline=pipeline,
        limited_history_weights=config["limited"],
        strong_history_weights=config["strong"],
    )

    users = pipeline.validation_ratings["userId"].unique().tolist()
    recommendations = {}

    for index, user_id in enumerate(users, start=1):
        if index % 100 == 0 or index == 1:
            print(f"Users processed: {index}/{len(users)}", flush=True)

        result = hybrid.recommend_for_user(user_id, top_n=evaluator.k)
        recommendations[user_id] = (
            result["movieId"].tolist() if not result.empty else []
        )

    metrics = evaluator.evaluator.evaluate(
        recommendations=recommendations,
        test_interactions=pipeline.validation_ratings,
    )

    tuning_results[config_name] = {
        "limited_history_weights": config["limited"],
        "strong_history_weights": config["strong"],
        **metrics,
    }

    print(
        f"NDCG@{evaluator.k}: "
        f"{metrics.get(f'ndcg@{evaluator.k}', 0.0):.6f}"
    )


# Select the best configuration using validation NDCG@K.
ndcg_key = f"ndcg@{evaluator.k}"
precision_key = f"precision@{evaluator.k}"
recall_key = f"recall@{evaluator.k}"

best_config_name = max(
    tuning_results,
    key=lambda name: (
        tuning_results[name].get(ndcg_key, 0.0),
        tuning_results[name].get(precision_key, 0.0),
        tuning_results[name].get(recall_key, 0.0),
    ),
)

best_config = weight_configs[best_config_name]

tuning_report = {
    "evaluation_type": "hybrid_weight_tuning",
    "selection_split": "validation",
    "selection_metric": ndcg_key,
    "best_configuration": best_config_name,
    "best_weights": best_config,
    "results": tuning_results,
}

save_json("weight_tuning_results.json", tuning_report)

print(f"\nSelected configuration: {best_config_name}")
print(f"Selected weights: {best_config}")


# --------------------------------------------------
# 3. Final evaluation on untouched test split
# --------------------------------------------------

test_ratings = getattr(pipeline, "test_ratings", None)

if test_ratings is None or test_ratings.empty:
    raise AttributeError(
        "The training pipeline must expose non-empty test_ratings "
        "for final test evaluation."
    )

final_test_results = evaluator.evaluate_hybrid(
    pipeline=pipeline,
    interactions=test_ratings,
    weights=None,
)

# Rebuild the hybrid with the selected history-specific weights.


best_hybrid = HybridRecommender(
    training_pipeline=pipeline,
    limited_history_weights=best_config["limited"],
    strong_history_weights=best_config["strong"],
)

test_users = test_ratings["userId"].unique().tolist()
test_recommendations = {}

for index, user_id in enumerate(test_users, start=1):
    if index % 100 == 0 or index == 1:
        print(f"Test users: {index}/{len(test_users)}", flush=True)

    result = best_hybrid.recommend_for_user(user_id, top_n=evaluator.k)
    test_recommendations[user_id] = (
        result["movieId"].tolist() if not result.empty else []
    )

final_metrics = evaluator.evaluator.evaluate(
    recommendations=test_recommendations,
    test_interactions=test_ratings,
)

final_diagnostics = evaluator._recommendation_diagnostics(
    test_recommendations,
    test_ratings,
    pipeline,
)

final_report = {
    "evaluation_type": "final_hybrid_test",
    "split": "test",
    "selected_configuration": best_config_name,
    "weights": best_config,
    "k": evaluator.k,
    "relevance_threshold": 4.0,
    "metrics": {
        **final_metrics,
        **final_diagnostics,
    },
}

save_json("final_test_evaluation.json", final_report)

print("\n========== FINAL TEST RESULTS ==========")
for name, value in final_report["metrics"].items():
    if isinstance(value, float):
        print(f"{name}: {value:.6f}")
    else:
        print(f"{name}: {value}")

print("\nDEC 10 EVALUATION COMPLETED.")
