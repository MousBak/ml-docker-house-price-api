from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "sqft_living",
    "lot_size_sqft",
    "bedrooms",
    "bathrooms",
    "floors",
    "waterfront",
    "condition",
    "grade",
    "year_built",
    "year_renovated",
    "neighborhood_type",
    "property_type",
    "heating_type",
    "distance_to_center_km",
    "school_rating",
    "median_income_k",
    "has_garage",
]

TARGET_COLUMN = "sale_price_usd"

NUMERIC_FEATURES = [
    "sqft_living",
    "lot_size_sqft",
    "bedrooms",
    "bathrooms",
    "floors",
    "condition",
    "grade",
    "year_built",
    "year_renovated",
    "distance_to_center_km",
    "school_rating",
    "median_income_k",
]

CATEGORICAL_FEATURES = [
    "waterfront",
    "neighborhood_type",
    "property_type",
    "heating_type",
    "has_garage",
]


def generate_housing_data(n_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    neighborhood_type = rng.choice(
        ["urban_core", "suburban", "coastal", "rural", "tech_corridor"],
        size=n_samples,
        p=[0.18, 0.42, 0.12, 0.13, 0.15],
    )
    property_type = rng.choice(
        ["single_family", "townhouse", "condo", "multi_family"],
        size=n_samples,
        p=[0.58, 0.18, 0.17, 0.07],
    )
    heating_type = rng.choice(
        ["gas", "electric", "heat_pump", "none"],
        size=n_samples,
        p=[0.46, 0.28, 0.22, 0.04],
    )

    sqft_mean = np.select(
        [
            property_type == "single_family",
            property_type == "townhouse",
            property_type == "condo",
            property_type == "multi_family",
        ],
        [2250, 1600, 1050, 3100],
        default=1800,
    )
    sqft_living = np.clip(rng.normal(sqft_mean, 520), 300, 9000).round().astype(int)
    lot_multiplier = np.select(
        [property_type == "condo", property_type == "townhouse", property_type == "multi_family"],
        [0.45, 1.2, 2.4],
        default=2.1,
    )
    lot_size_sqft = np.clip(
        sqft_living * lot_multiplier + rng.gamma(shape=2.0, scale=950, size=n_samples),
        600,
        120000,
    ).round().astype(int)

    bedrooms = np.clip(np.round(sqft_living / 650 + rng.normal(0.4, 0.8, n_samples)), 0, 10).astype(int)
    bathrooms = np.clip(np.round((bedrooms * 0.55 + rng.normal(0.9, 0.45, n_samples)) * 2) / 2, 0.5, 8)
    floors = np.clip(np.round(rng.normal(1.7, 0.65, n_samples)), 1, 4).astype(int)
    waterfront = rng.choice([False, True], size=n_samples, p=[0.96, 0.04])
    condition = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.02, 0.08, 0.42, 0.34, 0.14])
    grade = np.clip(np.round(rng.normal(7.4, 1.4, n_samples)), 1, 13).astype(int)
    year_built = rng.integers(1900, 2025, size=n_samples)
    renovated_mask = rng.choice([False, True], size=n_samples, p=[0.82, 0.18])
    year_renovated = np.where(
        renovated_mask,
        rng.integers(np.maximum(year_built, 1985), 2026),
        0,
    )

    distance_to_center_km = np.select(
        [
            neighborhood_type == "urban_core",
            neighborhood_type == "tech_corridor",
            neighborhood_type == "suburban",
            neighborhood_type == "coastal",
            neighborhood_type == "rural",
        ],
        [
            rng.normal(4, 2, n_samples),
            rng.normal(12, 4, n_samples),
            rng.normal(21, 7, n_samples),
            rng.normal(28, 10, n_samples),
            rng.normal(55, 16, n_samples),
        ],
        default=rng.normal(25, 10, n_samples),
    )
    distance_to_center_km = np.clip(distance_to_center_km, 0.3, 120).round(1)

    school_rating = np.clip(
        np.round(
            rng.normal(6.2, 1.8, n_samples)
            + (neighborhood_type == "tech_corridor") * 1.1
            + (neighborhood_type == "coastal") * 0.7
            - (neighborhood_type == "rural") * 0.9
        ),
        1,
        10,
    ).astype(int)
    median_income_k = np.clip(
        rng.normal(78, 24, n_samples)
        + (neighborhood_type == "tech_corridor") * 55
        + (neighborhood_type == "coastal") * 42
        + (neighborhood_type == "urban_core") * 18
        - (neighborhood_type == "rural") * 22,
        25,
        280,
    ).round(1)
    has_garage = rng.choice([False, True], size=n_samples, p=[0.22, 0.78])

    neighborhood_adjustment = np.select(
        [
            neighborhood_type == "urban_core",
            neighborhood_type == "suburban",
            neighborhood_type == "coastal",
            neighborhood_type == "rural",
            neighborhood_type == "tech_corridor",
        ],
        [90000, 45000, 230000, -65000, 160000],
        default=0,
    )
    property_adjustment = np.select(
        [
            property_type == "single_family",
            property_type == "townhouse",
            property_type == "condo",
            property_type == "multi_family",
        ],
        [55000, 25000, -25000, 95000],
        default=0,
    )
    heating_adjustment = np.select(
        [heating_type == "heat_pump", heating_type == "gas", heating_type == "electric", heating_type == "none"],
        [18000, 9000, 3000, -22000],
        default=0,
    )

    current_year = 2026
    effective_year = np.where(year_renovated > 0, year_renovated, year_built)
    effective_age = current_year - effective_year
    noise = rng.normal(0, 52000 + sqft_living * 8, n_samples)

    sale_price_usd = (
        70000
        + sqft_living * 235
        + lot_size_sqft * 8
        + bedrooms * 12000
        + bathrooms * 23000
        + floors * 14000
        + waterfront * 260000
        + condition * 18000
        + grade * 47000
        - effective_age * 1800
        + neighborhood_adjustment
        + property_adjustment
        + heating_adjustment
        - distance_to_center_km * 4500
        + school_rating * 24000
        + median_income_k * 2300
        + has_garage * 28000
        + noise
    )
    sale_price_usd = np.clip(sale_price_usd, 85000, 4_500_000).round().astype(int)

    return pd.DataFrame(
        {
            "sqft_living": sqft_living,
            "lot_size_sqft": lot_size_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floors": floors,
            "waterfront": waterfront,
            "condition": condition,
            "grade": grade,
            "year_built": year_built,
            "year_renovated": year_renovated,
            "neighborhood_type": neighborhood_type,
            "property_type": property_type,
            "heating_type": heating_type,
            "distance_to_center_km": distance_to_center_km,
            "school_rating": school_rating,
            "median_income_k": median_income_k,
            "has_garage": has_garage,
            "sale_price_usd": sale_price_usd,
        }
    )

