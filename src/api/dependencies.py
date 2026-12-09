
from fastapi import HTTPException, Request

from src.recommendation.recommendation_service import (
    RecommendationService,
)


def get_recommendation_service(
    request: Request,
) -> RecommendationService:

    service = getattr(
        request.app.state,
        "recommendation_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation service is not available.",
        )

    return service
