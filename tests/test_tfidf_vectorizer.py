
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.recommendation.content_based.tfidf_vectorizer import (
    MovieTfidfVectorizer
)


@pytest.fixture
def sample_features():
    return pd.DataFrame({
        "movieId": [1, 2, 3],
        "title": [
            "Movie A",
            "Movie B",
            "Movie C"
        ],
        "features": [
            "space science adventure",
            "space science fiction",
            "romantic comedy love"
        ]
    })


def test_tfidf_matrix_shape(sample_features):
    vectorizer = MovieTfidfVectorizer()

    matrix = vectorizer.fit_transform(sample_features)

    assert matrix.shape[0] == 3
    assert matrix.shape[1] > 0


def test_tfidf_returns_sparse_matrix(sample_features):
    vectorizer = MovieTfidfVectorizer()

    matrix = vectorizer.fit_transform(sample_features)

    assert isinstance(matrix, csr_matrix)


def test_feature_names_available(sample_features):
    vectorizer = MovieTfidfVectorizer()

    vectorizer.fit_transform(sample_features)

    names = vectorizer.get_feature_names()

    assert "space" in names
    assert "science" in names


def test_empty_dataframe():
    vectorizer = MovieTfidfVectorizer()

    with pytest.raises(ValueError):
        vectorizer.fit_transform(pd.DataFrame())


def test_missing_features_column():
    vectorizer = MovieTfidfVectorizer()

    df = pd.DataFrame({
        "movieId": [1, 2]
    })

    with pytest.raises(ValueError):
        vectorizer.fit_transform(df)


def test_empty_documents():
    vectorizer = MovieTfidfVectorizer()

    df = pd.DataFrame({
        "features": ["", "   ", None]
    })

    with pytest.raises(ValueError):
        vectorizer.fit_transform(df)
