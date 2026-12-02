
import pandas as pd


class MovieFeatureBuilder:
    """
    Builds combined textual features from movie genres and tags.
    """

    REQUIRED_MOVIE_COLUMNS = {
        "movieId",
        "title",
        "genres"
    }

    REQUIRED_TAG_COLUMNS = {
        "movieId",
        "tag"
    }

    def __init__(self):
        pass

    @staticmethod
    def _clean_text(text):
        """
        Normalize text by converting it to lowercase
        and removing unnecessary whitespace.
        """
        if pd.isna(text):
            return ""

        return " ".join(str(text).lower().strip().split())

    def _validate_columns(self, df, required_columns, dataset_name):
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{dataset_name} is missing columns: {missing}"
            )

    def _prepare_movies(self, movies):
        self._validate_columns(
            movies,
            self.REQUIRED_MOVIE_COLUMNS,
            "movies"
        )

        movies = movies[
            ["movieId", "title", "genres"]
        ].copy()

        movies["genres"] = (
            movies["genres"]
            .fillna("")
            .str.replace("|", " ", regex=False)
            .str.replace("(no genres listed)", "", regex=False)
        )

        movies["genres"] = movies["genres"].apply(
            self._clean_text
        )

        movies["title"] = (
            movies["title"]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        return movies

    def _prepare_tags(self, tags):
        if tags is None or tags.empty:
            return pd.DataFrame(
                columns=["movieId", "tags"]
            )

        self._validate_columns(
            tags,
            self.REQUIRED_TAG_COLUMNS,
            "tags"
        )

        tags = tags[["movieId", "tag"]].copy()

        tags["tag"] = tags["tag"].apply(
            self._clean_text
        )

        tags = tags[tags["tag"] != ""]

        # Remove duplicate tags for each movie.
        tags = tags.drop_duplicates(
            subset=["movieId", "tag"]
        )

        # Aggregate all tags belonging to each movie.
        tags = (
            tags.groupby("movieId")["tag"]
            .apply(lambda values: " ".join(sorted(values)))
            .reset_index(name="tags")
        )

        return tags

    def build_features(self, datasets):
        """
        Generate combined movie features from genres and tags.

        Parameters
        ----------
        datasets : dict
            Dictionary containing movies and tags DataFrames.

        Returns
        -------
        pd.DataFrame
            DataFrame containing movieId, title,
            genres, tags and combined features.
        """

        if not isinstance(datasets, dict):
            raise TypeError(
                "datasets must be a dictionary of DataFrames"
            )

        if "movies" not in datasets:
            raise ValueError(
                "Required dataset 'movies' not found"
            )

        movies = datasets["movies"]

        if not isinstance(movies, pd.DataFrame):
            raise TypeError(
                "'movies' must be a pandas DataFrame"
            )

        tags = datasets.get("tags")

        if tags is not None and not isinstance(tags, pd.DataFrame):
            raise TypeError(
                "'tags' must be a pandas DataFrame"
            )

        movies = self._prepare_movies(movies)
        tags = self._prepare_tags(tags)

        # Join movie metadata with aggregated tags.
        features = movies.merge(
            tags,
            on="movieId",
            how="left",
            validate="one_to_one"
        )

        features["tags"] = features["tags"].fillna("")

        # Combine genres and tags into one text feature.
        features["features"] = (
            features["genres"] + " " + features["tags"]
        ).str.strip()

        return features
