
from pathlib import Path

import os
import pandas as pd
import pytest

from src.recommendation.content_based.content_based_pipeline import (
    ContentBasedRecommenderPipeline
)


@pytest.fixture
def sample_datasets():
    movies = pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "title": [
            "Space Adventure",
            "Space Journey",
            "Romantic Comedy",
            "Science Fiction"
        ],
        "genres": [
            "Adventure|Sci-Fi",
            "Adventure|Sci-Fi",
            "Comedy|Romance",
            "Sci-Fi"
        ]
    })

    tags = pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "tag": [
            "space exploration",
            "space travel",
            "love humor",
            "space science"
        ]
    })

    return {
        "movies": movies,
        "tags": tags
    }


def test_end_to_end_content_recommendation(sample_datasets):
    pipeline = ContentBasedRecommenderPipeline()

    pipeline.fit(sample_datasets)

    results = pipeline.recommend(movie_id=1, top_n=2)

    assert len(results) == 2
    assert 1 not in results["movieId"].values
    assert "similarity" in results.columns


def test_pipeline_requires_fit(sample_datasets):
    pipeline = ContentBasedRecommenderPipeline()

    with pytest.raises(RuntimeError, match="not been fitted"):
        pipeline.recommend(movie_id=1)


def test_pipeline_returns_sorted_recommendations(sample_datasets):
    pipeline = ContentBasedRecommenderPipeline()
    pipeline.fit(sample_datasets)

    results = pipeline.recommend(movie_id=1, top_n=3)

    assert results["similarity"].is_monotonic_decreasing


# --------------------------------------------------
# FULL MOVIELENS DATASET INTEGRATION TEST
# --------------------------------------------------

def find_dataset_file(filename):
    possible_paths = [
        Path("data/raw")/filename,
        Path("data/processed") / filename,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return None


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_FULL_DATASET_TESTS") != "1",
    reason="Set RUN_FULL_DATASET_TESTS=1 to execute full dataset tests"
)
def test_full_dataset_content_recommendation():

    movies_path = find_dataset_file('movies.csv')
    tags_path = find_dataset_file('tags.csv')

    assert movies_path is not None, "movies.csv not found"
    assert tags_path is not None, "tags.csv not found"

    movies = pd.read_csv(movies_path)
    tags = pd.read_csv(tags_path)

    datasets = {
        "movies": movies,
        "tags": tags
    }

    print("\n========== DATASET INFORMATION ==========")
    print(f"Total movies: {len(movies)}")
    print(f"Total tags: {len(tags)}")

    pipeline = ContentBasedRecommenderPipeline()

    # Fit using the actual MovieLens dataset
    pipeline.fit(datasets)

    # Generate recommendations for a real movie
    results = pipeline.recommend(
        movie_id=1,
        top_n=10
    )

    # Validate recommendation output
    assert len(results) == 10
    assert 1 not in results["movieId"].values
    assert "similarity" in results.columns

    assert results["similarity"].is_monotonic_decreasing

    assert results["movieId"].isin(
        movies["movieId"]
    ).all()

     # Display actual recommendations
    print("\n========== CONTENT-BASED RECOMMENDATIONS ==========")

    source_movie = movies.loc[
        movies["movieId"] == 1, "title"
    ].iloc[0]

    print(f"\nInput movie: {source_movie}\n")

    # Check whether the pipeline already returns movie titles
    if "title" not in results.columns:
        results = results.merge(
            movies[["movieId", "title"]],
            on="movieId",
            how="left"
        )

    print(
        results[
            ["movieId", "title", "similarity"]
        ].to_string(index=False)
    )
    print("\nFull dataset content-based test completed.")
