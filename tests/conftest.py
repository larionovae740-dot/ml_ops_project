import numpy as np
import pandas as pd


def sample_frame(n=24, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "listing_id": np.arange(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.normal(51.5, 0.05, n),
        "longitude": rng.normal(-0.12, 0.05, n),
        "accommodates": rng.integers(1, 6, n).astype(float),
        "bathrooms": rng.choice([1.0, 2.0, np.nan], n),
        "bedrooms": rng.choice([1.0, 2.0, np.nan], n),
        "beds": rng.integers(1, 4, n).astype(float),
        "minimum_nights": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Croydon"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(40, 300, n),
    })
