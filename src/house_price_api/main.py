from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from house_price_api.config import Settings, get_settings
from house_price_api.model import ModelNotLoadedError, ModelService
from house_price_api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HouseFeatures,
    ModelInfoResponse,
    PredictionResponse,
)


def configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    model_service = ModelService(settings.model_path)
    logger = logging.getLogger("house_price_api")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if model_service.load():
            logger.info("model loaded: %s", model_service.metadata.get("model_version"))
        else:
            logger.warning("model artifact not found at %s", settings.model_path)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Docker-first ML API for house price prediction.",
        lifespan=lifespan,
    )
    app.state.model_service = model_service

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if model_service.is_loaded else "degraded",
            app_version=settings.app_version,
            model_loaded=model_service.is_loaded,
            model_version=model_service.metadata.get("model_version"),
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
    def model_info() -> ModelInfoResponse:
        return ModelInfoResponse(**model_service.info())

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    def predict(house: HouseFeatures) -> PredictionResponse:
        try:
            return model_service.predict(house)
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["prediction"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        if len(payload.houses) > settings.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Batch size exceeds maximum of {settings.max_batch_size}",
            )

        try:
            predictions = model_service.predict_batch(payload.houses)
            return BatchPredictionResponse(predictions=predictions, count=len(predictions))
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return app


app = create_app()

