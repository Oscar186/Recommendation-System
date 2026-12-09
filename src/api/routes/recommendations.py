
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
)

from src.api.dependencies import get_recommendation_service
from src.api.schemas.recommendation import (
    RecommendationItem,
    RecommendationResponse,
)
from src.recommendation.recommendation_service import (
    RecommendationService,
)


router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"],
)


def build_response(request_type, dataframe):

    records = []

    for row in dataframe.itertuples(index=False):
        records.append(
            RecommendationItem(
                movieId=int(row.movieId),
                title=str(row.title),
                score=float(row.score),
                source=str(row.source),
            )
        )

    return RecommendationResponse(
        request_type=request_type,
        count=len(records),
        recommendations=records,
    )


@router.get(
    "/user/{user_id}",
    response_model=RecommendationResponse,
)
def recommend_for_user(
    user_id: int = Path(ge=1),
    top_n: int = Query(default=10, ge=1, le=100),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):

    recommendations = service.recommend_for_user(
        user_id=user_id,
        top_n=top_n,
    )

    return build_response("user", recommendations)


@router.get(
    "/movie/{movie_id}",
    response_model=RecommendationResponse,
)
def recommend_similar_movies(
    movie_id: int = Path(ge=1),
    top_n: int = Query(default=10, ge=1, le=100),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):

    if movie_id not in service.pipeline.movie_to_index:
        raise HTTPException(
            status_code=404,
            detail=f"Movie ID {movie_id} was not found.",
        )

    recommendations = service.recommend_similar_movies(
        movie_id=movie_id,
        top_n=top_n,
    )

    return build_response("similar_movies", recommendations)


@router.get(
    "/popular",
    response_model=RecommendationResponse,
)
def recommend_popular_movies(
    top_n: int = Query(default=10, ge=1, le=100),
    service: RecommendationService = Depends(
        get_recommendation_service
    ),
):

    recommendations = service.recommend_popular(
        top_n=top_n,
    )

    return build_response("popular", recommendations)
