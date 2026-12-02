
import pandas as pd
import pytest

from src.recommendation.content_based.tfidf_vectorizer import (
    MovieTfidfVectorizer
)
from src.recommendation.content_based.recommendation import (
    MovieRecommender
)


@pytest.fixture
def recommender():
    features_df = pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "title": [
            "Space Adventure",
            "Space Journey",
            "Romantic Comedy",
            "Science Fiction"
        ],
        "features": [
            "space adventure science fiction",
            "space journey science fiction",
            "romantic comedy love",
            "science fiction space"
        ]
    })

    vectorizer = MovieTfidfVectorizer()
    matrix = vectorizer.fit_transform(features_df)

    return MovieRecommender(features_df, matrix)


def test_recommendation_returns_top_n(recommender):
    results = recommender.recommend(movie_id=1, top_n=2)

    assert len(results) == 2
    assert list(results.columns) == [
        "movieId", "title", "similarity"
    ]


def test_recommendation_excludes_input_movie(recommender):
    results = recommender.recommend(movie_id=1)

    assert 1 not in results["movieId"].values


def test_recommendation_ranking(recommender):
    results = recommender.recommend(movie_id=1)

    assert results.iloc[0]["movieId"] == 4
    assert results["similarity"].is_monotonic_decreasing


def test_unknown_movie_id(recommender):
    with pytest.raises(ValueError, match="was not found"):
        recommender.recommend(movie_id=999)


def test_invalid_top_n(recommender):
    with pytest.raises(ValueError):
        recommender.recommend(movie_id=1, top_n=0)


def test_top_n_larger_than_catalogue(recommender):
    results = recommender.recommend(movie_id=1, top_n=100)

    assert len(results) == 3
