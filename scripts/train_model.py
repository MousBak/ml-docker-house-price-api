from __future__ import annotations

import argparse
from pathlib import Path

from house_price_api.data import generate_housing_data
from house_price_api.training import save_metrics, save_model_bundle, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and persist the house price model.")
    parser.add_argument("--rows", type=int, default=6000, help="Number of synthetic rows to generate.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--model-path", type=Path, default=Path("models/house_price_model.joblib"))
    parser.add_argument("--metrics-path", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/training_data.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = generate_housing_data(n_samples=args.rows, random_state=args.random_state)

    args.data_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.data_path, index=False)

    bundle = train_model(data, random_state=args.random_state)
    save_model_bundle(bundle, args.model_path)
    save_metrics(bundle, args.metrics_path)

    metrics = bundle["metadata"]["metrics"]
    print(f"Saved model to {args.model_path}")
    print(f"RMSE=${metrics['rmse']:,.0f} MAE=${metrics['mae']:,.0f} R2={metrics['r2']:.3f}")


if __name__ == "__main__":
    main()

