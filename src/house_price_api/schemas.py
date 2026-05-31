from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


NeighborhoodType = Literal["urban_core", "suburban", "coastal", "rural", "tech_corridor"]
PropertyType = Literal["single_family", "townhouse", "condo", "multi_family"]
HeatingType = Literal["gas", "electric", "heat_pump", "none"]
PriceBand = Literal["affordable", "mid_market", "premium", "luxury"]


class HouseFeatures(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sqft_living": 1850,
                "lot_size_sqft": 4200,
                "bedrooms": 3,
                "bathrooms": 2.0,
                "floors": 2,
                "waterfront": False,
                "condition": 4,
                "grade": 8,
                "year_built": 2004,
                "year_renovated": None,
                "neighborhood_type": "suburban",
                "property_type": "single_family",
                "heating_type": "heat_pump",
                "distance_to_center_km": 13.5,
                "school_rating": 8,
                "median_income_k": 92.0,
                "has_garage": True,
            }
        }
    )

    sqft_living: int = Field(ge=250, le=12000)
    lot_size_sqft: int = Field(ge=500, le=250000)
    bedrooms: int = Field(ge=0, le=12)
    bathrooms: float = Field(ge=0.0, le=10.0)
    floors: int = Field(ge=1, le=5)
    waterfront: bool
    condition: int = Field(ge=1, le=5)
    grade: int = Field(ge=1, le=13)
    year_built: int = Field(ge=1900, le=2026)
    year_renovated: int | None = Field(default=None, ge=1900, le=2026)
    neighborhood_type: NeighborhoodType
    property_type: PropertyType
    heating_type: HeatingType
    distance_to_center_km: float = Field(ge=0.0, le=150.0)
    school_rating: int = Field(ge=1, le=10)
    median_income_k: float = Field(ge=20.0, le=350.0)
    has_garage: bool

    @model_validator(mode="after")
    def renovated_after_built(self) -> "HouseFeatures":
        if self.year_renovated is not None and self.year_renovated < self.year_built:
            raise ValueError("year_renovated must be greater than or equal to year_built")
        return self


class BatchPredictionRequest(BaseModel):
    houses: list[HouseFeatures] = Field(min_length=1)


class PredictionResponse(BaseModel):
    predicted_price_usd: int
    lower_bound_usd: int
    upper_bound_usd: int
    price_band: PriceBand
    model_version: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_version: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_version: str | None = None
    trained_at: str | None = None
    features: list[str] = []
    metrics: dict[str, float] = {}
    model_type: str | None = None

