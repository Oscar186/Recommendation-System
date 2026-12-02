
import pandas as pd

from src.recommendation.content_based.feature_builder import (
    MovieFeatureBuilder
)


movies = pd.DataFrame({
    "movieId": [1, 2, 3],
    "title": [
        "Toy Story (1995)",
        "Jumanji (1995)",
        "Grumpier Old Men (1995)"
    ],
    "genres": [
        "Adventure|Animation|Children|Comedy|Fantasy",
        "Adventure|Children|Fantasy",
        "Comedy|Romance"
    ]
})

tags = pd.DataFrame({
    "movieId": [1, 1, 2, 3],
    "tag": [
        "Pixar",
        "Animation",
        "Fantasy",
        "Romantic comedy"
    ]
})

datasets = {
    "movies": movies,
    "tags": tags
}

builder = MovieFeatureBuilder()

result = builder.build_features(datasets)

print(result.to_string(index=False))


def test_feature_builder_basic():
    builder = MovieFeatureBuilder()

    result = builder.build_features(datasets)

    assert len(result) == 3
    assert result["movieId"].is_unique
    assert result["features"].notna().all()
    assert "pixar" in result.loc[0, "features"]
    assert "fantasy" in result.loc[1, "features"]
    print("\nFeature builder validation PASSED!")