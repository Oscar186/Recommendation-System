
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.config import MODEL_PATH
from src.api.routes.recommendations import router
from src.recommendation.model_persistence import ModelPersistence
from src.recommendation.recommendation_service import (
    RecommendationService,
)


logger = logging.getLogger(__name__)


def create_app(
    model_path: Optional[Path] = None,
    pipeline=None,
):

    artifact_path = Path(model_path) if model_path else MODEL_PATH

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        logger.info("Starting recommendation API.")

        app.state.recommendation_service = None

        try:
            if pipeline is not None:
                loaded_pipeline = pipeline
            else:
                loaded_pipeline = ModelPersistence.load(
                    artifact_path
                )

            app.state.recommendation_service = (
                RecommendationService(loaded_pipeline)
            )

            logger.info(
                "Recommendation model loaded successfully."
            )

        except Exception:
            logger.exception(
                "Failed to initialize recommendation service."
            )
            raise

        try:
            yield
        finally:
            app.state.recommendation_service = None

            logger.info("Recommendation API stopped.")

    application = FastAPI(
        title="Movie Recommendation API",
        description=(
            "Production-oriented movie recommendation API "
            "using hybrid recommendation algorithms."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.include_router(router)

    @application.exception_handler(Exception)
    async def unexpected_exception_handler(
        request: Request,
        exc: Exception,
    ):
        logger.exception(
            "Unhandled API error on %s %s",
            request.method,
            request.url.path,
            exc_info=exc,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "An unexpected internal server error occurred."
                )
            },
        )

    @application.get("/", tags=["Health"])
    def root():
        return {
            "message": "Movie Recommendation API",
            "docs": "/docs",
            "health": "/health",
            "live": "/live",
            "ready": "/ready",
        }

    @application.get("/live", tags=["Health"])
    def liveness():
        """
        Indicates whether the API process is running.

        This endpoint does not depend on model availability.
        """

        return {
            "status": "alive",
        }

    @application.get("/ready", tags=["Health"])
    def readiness():
        """
        Indicates whether the recommendation service is initialized.
        """

        service = getattr(
            application.state,
            "recommendation_service",
            None,
        )

        if service is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "model_loaded": False,
                },
            )

        return {
            "status": "ready",
            "model_loaded": True,
        }

    @application.get("/health", tags=["Health"])
    def health():
        """
        Backward-compatible health endpoint.
        """

        service = getattr(
            application.state,
            "recommendation_service",
            None,
        )

        if service is None:
            return {
                "status": "not_ready",
                "model_loaded": False,
            }

        return {
            "status": "healthy",
            "model_loaded": True,
        }

    return application


app = create_app()
