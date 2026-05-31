from pathlib import Path

from house_price_api.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_housing_data
from house_price_api.training import save_metrics, save_model_bundle, train_model


def test_generate_housing_data_has_expected_columns() -> None:
    data = generate_housing_data(n_samples=50, random_state=1)

    assert set(FEATURE_COLUMNS).issubset(data.columns)
    assert TARGET_COLUMN in data.columns
    assert len(data) == 50


def test_training_persists_artifacts(tmp_path: Path) -> None:
    data = generate_housing_data(n_samples=500, random_state=2)
    bundle = train_model(data, random_state=2)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    save_model_bundle(bundle, model_path)
    save_metrics(bundle, metrics_path)

    assert model_path.exists()
    assert metrics_path.exists()
    assert bundle["metadata"]["metrics"]["r2"] >= 0.75

