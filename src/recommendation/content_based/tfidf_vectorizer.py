
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import pandas as pd


class MovieTfidfVectorizer:
    """
    Converts combined movie text features into TF-IDF vectors.
    """

    def __init__(
        self,
        max_features=None,
        ngram_range=(1, 1),
        stop_words=None,
        min_df=1,
        max_df=1.0
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=stop_words,
            min_df=min_df,
            max_df=max_df
        )

        self.feature_matrix = None
        self.feature_names = None

    def fit_transform(self, features_df):
        """
        Learn vocabulary and generate TF-IDF matrix.
        """

        if not isinstance(features_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if "features" not in features_df.columns:
            raise ValueError(
                "Input DataFrame must contain 'features' column"
            )

        if features_df.empty:
            raise ValueError("Input DataFrame cannot be empty")

        documents = (
            features_df["features"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        if documents.eq("").all():
            raise ValueError(
                "All movie feature documents are empty"
            )

        self.feature_matrix = self.vectorizer.fit_transform(
            documents
        )

        self.feature_matrix = csr_matrix(self.feature_matrix)

        self.feature_names = (
            self.vectorizer.get_feature_names_out()
        )

        return self.feature_matrix

    def get_feature_names(self):
        """
        Return learned vocabulary.
        """

        if self.feature_names is None:
            raise RuntimeError(
                "Vectorizer has not been fitted yet"
            )

        return self.feature_names

    def get_feature_matrix(self):
        """
        Return fitted sparse TF-IDF matrix.
        """

        if self.feature_matrix is None:
            raise RuntimeError(
                "Vectorizer has not been fitted yet"
            )

        return self.feature_matrix
