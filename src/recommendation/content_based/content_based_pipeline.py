
from src.recommendation.content_based.feature_builder import (
    MovieFeatureBuilder
)
from src.recommendation.content_based.tfidf_vectorizer import (
    MovieTfidfVectorizer
)
from src.recommendation.content_based.recommendation import (
    MovieRecommender
)


class ContentBasedRecommenderPipeline:
    """
    End-to-end content-based recommendation pipeline.

    Raw datasets -> Feature Engineering -> TF-IDF -> Recommender
    """

    def __init__(self, max_features=None):
        self.feature_builder = MovieFeatureBuilder()
        self.vectorizer = MovieTfidfVectorizer(
            max_features=max_features
        )

        self.recommender = None
        self.features_df = None
        self.tfidf_matrix = None

    def fit(self, datasets):
        """
        Build movie features and fit the TF-IDF recommender.
        """

        self.features_df = self.feature_builder.build_features(
            datasets
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.features_df
        )

        self.recommender = MovieRecommender(
            self.features_df,
            self.tfidf_matrix
        )

        return self

    def recommend(self, movie_id, top_n=10):
        """
        Generate recommendations for a movie ID.
        """

        if self.recommender is None:
            raise RuntimeError(
                "Pipeline has not been fitted. Call fit() first."
            )

        return self.recommender.recommend(
            movie_id=movie_id,
            top_n=top_n
        )
