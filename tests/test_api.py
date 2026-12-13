import pickle

from fastapi.testclient import TestClient

import api
import train
from tests.conftest import sample_frame


def test_predict_returns_price(tmp_path, monkeypatch):
    features, target = train.prepare_frame(sample_frame())
    pipeline = train.build_pipeline(alpha=1.0)
    pipeline.fit(features, target)
    with (tmp_path / "model.pkl").open("wb") as file:
        pickle.dump(pipeline, file)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    row = features.iloc[0]
    payload = {
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "accommodates": float(row["accommodates"]),
        "bathrooms": None if pd_isna(row["bathrooms"]) else float(row["bathrooms"]),
        "bedrooms": None if pd_isna(row["bedrooms"]) else float(row["bedrooms"]),
        "beds": float(row["beds"]),
        "minimum_nights": float(row["minimum_nights"]),
        "neighbourhood_cleansed": row["neighbourhood_cleansed"],
        "property_type": row["property_type"],
        "room_type": row["room_type"],
    }
    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def pd_isna(value):
    import pandas as pd
    return pd.isna(value)
