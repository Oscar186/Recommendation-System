import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error


from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline
)

from src.recommendation.recommendation_service import (
    RecommendationService
)

# Load your already-preprocessed datasets here.
# Use the same datasets dictionary as your existing training pipeline.

pipeline = RecommendationTrainingPipeline(
    k_neighbors=20,
    min_ratings=20
)

ratings = pd.read_csv("data/raw/ratings.csv")
movies = pd.read_csv("data/raw/movies.csv")
tags = pd.read_csv("data/raw/tags.csv")

datasets = {
    "ratings": ratings,
    "movies": movies,
    "tags": tags
}

pipeline.fit(datasets)

service = RecommendationService(pipeline)

print("\nUSER RECOMMENDATIONS")

print(
    service.recommend_for_user(
        user_id=1,
        top_n=10
    )
)

print("\nSIMILAR MOVIES")

print(
    service.recommend_similar_movies(
        movie_id=1,
        top_n=10
    )
)

print("\nPOPULAR MOVIES")

print(
    service.recommend_popular(
        top_n=10
    )
)

user_id = 1
user_idx = pipeline.user_to_index[user_id]

model = pipeline.collaborative_model

print("\n========== COLLABORATIVE FILTERING DIAGNOSTICS ==========")

print("User ID:", user_id)
print("User average rating:", model.user_means[user_idx])

neighbors = model.get_similar_users(user_idx)

print("\nTop similar users:")
for neighbor_idx, similarity in neighbors[:10]:
    original_user_id = pipeline.index_to_user[neighbor_idx]

    print(
        f"User: {original_user_id}, "
        f"Similarity: {similarity:.4f}, "
        f"Average rating: {model.user_means[neighbor_idx]:.3f}"
    )

recommendations = model.recommend(
    user_idx=user_idx,
    top_n=25
)

scores = np.array([
    score for _, score in recommendations
])

print("\nPrediction statistics:")

if len(scores):
    print("Count:", len(scores))
    print("Minimum:", scores.min())
    print("Maximum:", scores.max())
    print("Mean:", scores.mean())
    print("Median:", np.median(scores))
    print("Predictions at maximum rating:",
          np.sum(scores == model.max_rating))
else:
    print("No collaborative predictions available.")


user_id = 1
user_idx = pipeline.user_to_index[user_id]

model = pipeline.collaborative_model

recommendations = model.recommend(
    user_idx=user_idx,
    top_n=5
)

for movie_idx, predicted_rating in recommendations:

    movie_id = pipeline.index_to_movie[movie_idx]

    print("\nMovie ID:", movie_id)
    # print("Title:", pipeline.index_to_movie[movie_idx])
    movie_id = pipeline.index_to_movie[movie_idx]

    title = pipeline.content_model.recommender.movies.loc[
        pipeline.content_model.recommender.movies["movieId"] == movie_id,
        "title"
    ].iloc[0]

    print("Title:", title)
    print("Returned prediction:", predicted_rating)

    details = model.debug_prediction(
        user_idx,
        movie_idx
    )

    print("Raw prediction:", details["raw_prediction"])
    print("User mean:", details["user_mean"])
    print("Similarity sum:", details["similarity_sum"])

    print("\nNeighbor contributions:")

    for contributor in details["contributors"]:
        print(contributor)

artifacts = pipeline.get_artifacts()

print("\n========== AVAILABLE TRAINING ARTIFACTS ==========")
print(artifacts.keys())

print("\n========== TEST DATA ==========")
print(pipeline.test_ratings.head())

print("\n========== ID MAPPING ==========")
print(list(pipeline.user_to_index.items())[:5])
print(list(pipeline.movie_to_index.items())[:5])

artifacts = pipeline.get_artifacts()

test_ratings = artifacts["test_ratings"]
model = artifacts["collaborative_model"]
user_to_index = artifacts["user_to_index"]
movie_to_index = artifacts["movie_to_index"]
train_ratings = artifacts["train_ratings"]

actual_ratings = []
predicted_ratings = []

skipped = 0

for row in test_ratings.itertuples(index=False):

    user_idx = user_to_index.get(row.userId)
    movie_idx = movie_to_index.get(row.movieId)

    if user_idx is None or movie_idx is None:
        skipped += 1
        continue

    prediction = model.predict_rating(user_idx, movie_idx)

    if prediction is None:
        skipped += 1
        continue

    actual_ratings.append(float(row.rating))
    predicted_ratings.append(float(prediction))


# ==========================================================
# METRICS
# ==========================================================

total_test = len(test_ratings)
covered = len(actual_ratings)

print("\n========== COLLABORATIVE FILTERING EVALUATION ==========")

print(f"Total test interactions : {total_test}")
print(f"Successful predictions : {covered}")
print(f"Skipped interactions   : {skipped}")
print(f"Coverage               : {covered / total_test:.4f}")

if covered > 0:

    mae = mean_absolute_error(actual_ratings, predicted_ratings)
    rmse = np.sqrt(mean_squared_error(actual_ratings, predicted_ratings))

    print(f"\nMAE                    : {mae:.4f}")
    print(f"RMSE                   : {rmse:.4f}")

    print("\nPrediction distribution:")
    print(f"Minimum : {np.min(predicted_ratings):.4f}")
    print(f"Maximum : {np.max(predicted_ratings):.4f}")
    print(f"Mean    : {np.mean(predicted_ratings):.4f}")
    print(f"Median  : {np.median(predicted_ratings):.4f}")

    print(
        "Predictions at maximum rating:",
        sum(p >= model.max_rating for p in predicted_ratings)
    )

    # Compare against a simple global-mean baseline
    global_mean = float(train_ratings["rating"].mean())

    baseline_predictions = [global_mean] * covered

    baseline_mae = mean_absolute_error(
        actual_ratings, baseline_predictions
    )
    baseline_rmse = np.sqrt(
        mean_squared_error(actual_ratings, baseline_predictions)
    )

    print("\n========== GLOBAL MEAN BASELINE ==========")
    print(f"Global mean : {global_mean:.4f}")
    print(f"Baseline MAE: {baseline_mae:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")

    print("\n========== MODEL VS BASELINE ==========")
    print(f"Model MAE     : {mae:.4f}")
    print(f"Baseline MAE  : {baseline_mae:.4f}")
    print(f"Model RMSE    : {rmse:.4f}")
    print(f"Baseline RMSE : {baseline_rmse:.4f}")

else:
    print("No successful predictions. Check the ID mappings and model.")
