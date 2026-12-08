import pandas as pd 
import pytest 

@pytest.fixture
def sample_datasets():

    ratings = pd.DataFrame({
        "userId": [
            1, 1, 1,
            2, 2, 2,
            3, 3, 3
        ],
        "movieId": [
            10, 20, 30,
            10, 20, 40,
            10, 30, 40
        ],
        "rating": [
            5.0, 4.0, 3.0,
            4.0, 5.0, 3.0,
            5.0, 4.0, 3.0
        ],
        "timestamp": [
            100, 200, 300,
            110, 210, 310,
            120, 220, 320
        ]
    })

    movies = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50],
        "title": [
            "Action Movie",
            "Comedy Movie",
            "Drama Movie",
            "Adventure Movie",
            "Science Fiction Movie"
        ],
        "genres": [
            "Action|Adventure",
            "Comedy",
            "Drama",
            "Adventure|Fantasy",
            "Sci-Fi"
        ]
    })

    tags = pd.DataFrame({
        "movieId": [10, 20, 30, 40],
        "tag": [
            "hero",
            "funny",
            "emotional",
            "journey"
        ]
    })

    return {
        "ratings": ratings,
        "movies": movies,
        "tags": tags
    }