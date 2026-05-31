from fastapi.testclient import TestClient


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_version"]


def test_model_info_contains_regression_metrics(client: TestClient) -> None:
    response = client.get("/model-info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_loaded"] is True
    assert payload["model_type"] == "GradientBoostingRegressor"
    assert "rmse" in payload["metrics"]
    assert "r2" in payload["metrics"]


def test_predict_returns_price(
    client: TestClient,
    sample_house: dict,
) -> None:
    response = client.post("/predict", json=sample_house)

    assert response.status_code == 200
    payload = response.json()
    assert payload["predicted_price_usd"] > 0
    assert payload["lower_bound_usd"] <= payload["predicted_price_usd"]
    assert payload["upper_bound_usd"] >= payload["predicted_price_usd"]
    assert payload["price_band"] in {"affordable", "mid_market", "premium", "luxury"}


def test_predict_rejects_invalid_renovation_year(
    client: TestClient,
    sample_house: dict,
) -> None:
    sample_house["year_built"] = 2010
    sample_house["year_renovated"] = 2005

    response = client.post("/predict", json=sample_house)

    assert response.status_code == 422


def test_batch_prediction(
    client: TestClient,
    sample_house: dict,
) -> None:
    response = client.post(
        "/predict-batch",
        json={
            "houses": [
                sample_house,
                {**sample_house, "sqft_living": 2600, "grade": 9, "bedrooms": 4},
            ]
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert len(payload["predictions"]) == 2

