
import pandas as pd

from src.preprocessing.data_preprocessing import DataPreprocessor


def test_preprocess_movies():

    movies = pd.DataFrame({
        "movieId": [1, 2],
        "title": ["Toy Story (1995)", "Unknown Movie"],
        "genres": [
            "Adventure|Animation",
            "(no genres listed)"
        ]
    })

    original = movies.copy(deep=True)

    result = DataPreprocessor.preprocess_movies(movies)

    assert result.loc[0, "release_year"] == 1995
    assert pd.isna(result.loc[1, "release_year"])

    assert result.loc[0, "normalized_title"] == "toy story"

    assert result.loc[0, "genres_list"] == [
        "Adventure", "Animation"
    ]

    assert result.loc[1, "genres_list"] == []

    pd.testing.assert_frame_equal(movies, original)


def test_preprocess_ratings():

    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [1],
        "rating": [4.0],
        "timestamp": [964982703]
    })

    result = DataPreprocessor.preprocess_ratings(ratings)

    assert pd.api.types.is_datetime64_any_dtype(
        result["rating_datetime"]
    )

    assert str(result["rating_datetime"].dt.tz) == "UTC"


def test_preprocess_tags():

    tags = pd.DataFrame({
        "userId": [1],
        "movieId": [1],
        "tag": ["  Highly Quotable  "],
        "timestamp": [1445714994]
    })

    result = DataPreprocessor.preprocess_tags(tags)

    assert result.loc[0, "normalized_tag"] == "highly quotable"


def test_preprocess_links():

    links = pd.DataFrame({
        "movieId": [1],
        "imdbId": [114709],
        "tmdbId": [862.0]
    })

    result = DataPreprocessor.preprocess_links(links)

    pd.testing.assert_frame_equal(result, links)


def test_preprocess_all():

    datasets = {
        "movies": pd.DataFrame({
            "movieId": [1],
            "title": ["Toy Story (1995)"],
            "genres": ["Adventure|Animation"]
        }),
        "ratings": pd.DataFrame({
            "userId": [1],
            "movieId": [1],
            "rating": [4.0],
            "timestamp": [964982703]
        }),
        "tags": pd.DataFrame({
            "userId": [1],
            "movieId": [1],
            "tag": ["Funny"],
            "timestamp": [1445714994]
        }),
        "links": pd.DataFrame({
            "movieId": [1],
            "imdbId": [114709],
            "tmdbId": [862.0]
        })
    }

    result = DataPreprocessor().preprocess_all(datasets)

    assert set(result.keys()) == {
        "movies", "ratings", "tags", "links"
    }

    assert len(result["movies"]) == 1
    assert len(result["ratings"]) == 1
