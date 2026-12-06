
import numpy as np
from scipy.sparse import csr_matrix

from src.recommendation.collaborative_filtering import (
    UserBasedCollaborativeFiltering
)


def test_model_fit():
    matrix = csr_matrix([
        [5, 4, 0, 0],
        [5, 4, 1, 0],
        [1, 0, 5, 4],
        [1, 0, 5, 4]
    ])

    model = UserBasedCollaborativeFiltering(k_neighbors=2)
    model.fit(matrix)

    assert model.user_similarity.shape == (4, 4)
    assert np.allclose(np.diag(model.user_similarity), 0)


def test_similar_users():
    matrix = csr_matrix([
        [5, 4, 0, 0],
        [5, 4, 1, 0],
        [1, 0, 5, 4],
        [1, 0, 5, 4]
    ])

    model = UserBasedCollaborativeFiltering(k_neighbors=2)
    model.fit(matrix)

    neighbors = model.get_similar_users(0)

    assert len(neighbors) > 0
    assert neighbors[0][0] == 1
    assert neighbors[0][1] > 0


def test_model_not_fitted():
    model = UserBasedCollaborativeFiltering()

    try:
        model.get_similar_users(0)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass
