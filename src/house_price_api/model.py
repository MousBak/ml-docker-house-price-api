from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from house_price_api.data import FEATURE_COLUMNS
from house_price_api.schemas import HouseFeatures, PredictionResponse


class ModelNotLoadedError(RuntimeError):
    """Raised when the model artifact is unavailable."""


class ModelService:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            return False

        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.metadata = bundle.get("metadata", {})
        return True

    def ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        if not self.load():
            raise ModelNotLoadedError(
                f"Model artifact not found at {self.model_path}. Run `make train` first."
            )

    def info(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_loaded,
            "model_version": self.metadata.get("model_version"),
            "trained_at": self.metadata.get("trained_at"),
            "features": self.metadata.get("features", []),
            "metrics": self.metadata.get("metrics", {}),
            "model_type": self.metadata.get("model_type"),
        }

    def predict(self, house: HouseFeatures) -> PredictionResponse:
        return self.predict_batch([house])[0]

    def predict_batch(self, houses: list[HouseFeatures]) -> list[PredictionResponse]:
        self.ensure_loaded()
        assert self.pipeline is not None

        frame = pd.DataFrame([house.model_dump() for house in houses])
        frame["year_renovated"] = (
            pd.to_numeric(frame["year_renovated"], errors="coerce").fillna(0).astype(int)
        )
        frame = frame[FEATURE_COLUMNS]

        raw_predictions = self.pipeline.predict(frame)
        model_version = self.metadata.get("model_version", "unknown")
        mae = float(self.metadata.get("metrics", {}).get("mae", 65000))

        return [
            _prediction_response(float(prediction), mae, model_version)
            for prediction in raw_predictions
        ]


def _prediction_response(predicted_price: float, mae: float, model_version: str) -> PredictionResponse:
    price = max(0, int(round(predicted_price / 1000) * 1000))
    interval = max(25000, int(round((mae * 1.35) / 1000) * 1000))

    return PredictionResponse(
        predicted_price_usd=price,
        lower_bound_usd=max(0, price - interval),
        upper_bound_usd=price + interval,
        price_band=_price_band(price),
        model_version=model_version,
    )


def _price_band(price: int) -> str:
    if price >= 1_200_000:
        return "luxury"
    if price >= 800_000:
        return "premium"
    if price >= 450_000:
        return "mid_market"
    return "affordable"
