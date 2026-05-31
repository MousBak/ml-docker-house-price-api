from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from house_price_api.config import Settings
from house_price_api.data import generate_housing_data
from house_price_api.main import create_app
from house_price_api.training import save_model_bundle, train_model


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_dir = tmp_path_factory.mktemp("models")
    model_path = model_dir / "house_price_model.joblib"
    data = generate_housing_data(n_samples=1200, random_state=11)
    bundle = train_model(data, random_state=11)
    save_model_bundle(bundle, model_path)
    return model_path


@pytest.fixture()
def sample_house() -> dict:
    return {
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


@pytest.fixture()
def client(trained_model_path: Path) -> TestClient:
    settings = Settings(model_path=trained_model_path)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client

