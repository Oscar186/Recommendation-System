
import re

import pandas as pd


class DataPreprocessor:

    @staticmethod
    def preprocess_movies(movies: pd.DataFrame) -> pd.DataFrame:

        df = movies.copy()

        # Extract release year from movie title
        df["release_year"] = (
            df["title"]
            .str.extract(r"\((\d{4})\)$")[0]
            .astype("Int64")
        )

        # Normalize title without modifying original title
        df["normalized_title"] = (
            df["title"]
            .str.replace(r"\s*\(\d{4}\)$", "", regex=True)
            .str.strip()
            .str.lower()
        )

        # Convert genres into a list
        df["genres_list"] = df["genres"].apply(
            lambda value: (
                []
                if value == "(no genres listed)"
                else value.split("|")
            )
        )

        return df

    @staticmethod
    def preprocess_ratings(ratings: pd.DataFrame) -> pd.DataFrame:

        df = ratings.copy()

        # Convert Unix timestamp into UTC datetime
        df["rating_datetime"] = pd.to_datetime(
            df["timestamp"],
            unit="s",
            utc=True
        )

        return df

    @staticmethod
    def preprocess_tags(tags: pd.DataFrame) -> pd.DataFrame:

        df = tags.copy()

        # Normalize tag text
        df["normalized_tag"] = (
            df["tag"]
            .str.strip()
            .str.lower()
        )

        return df

    @staticmethod
    def preprocess_links(links: pd.DataFrame) -> pd.DataFrame:

        # Preserve original IDs and nullable values
        return links.copy()

    def preprocess_all(self, datasets: dict) -> dict:

        return {
            "movies": self.preprocess_movies(datasets["movies"]),
            "ratings": self.preprocess_ratings(datasets["ratings"]),
            "tags": self.preprocess_tags(datasets["tags"]),
            "links": self.preprocess_links(datasets["links"])
        }
