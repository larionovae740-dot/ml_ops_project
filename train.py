"""Обучение Pipeline на CSV из S3 и сохранение model.pkl.

Параметры читаются из окружения: KEY_ID, ACCESS_KEY, S3_BUCKET, S3_KEY,
S3_ENDPOINT, S3_REGION. Каталог артефакта задается MODEL_DIR.
"""

import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
NUMERIC = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
REQUIRED_ENV = (
    "KEY_ID",
    "ACCESS_KEY",
    "S3_BUCKET",
    "S3_KEY",
    "S3_ENDPOINT",
    "S3_REGION",
)


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Не задана переменная {name}")
    return value


def read_s3_csv():
    client = boto3.client(
        "s3",
        endpoint_url=require_env("S3_ENDPOINT"),
        aws_access_key_id=require_env("KEY_ID"),
        aws_secret_access_key=require_env("ACCESS_KEY"),
        region_name=require_env("S3_REGION"),
    )
    response = client.get_object(
        Bucket=require_env("S3_BUCKET"),
        Key=require_env("S3_KEY"),
    )
    return pd.read_csv(response["Body"])


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC),
        ("categories", categorical_pipeline, CATEGORICAL),
    ])
    return Pipeline([
        ("prepare", preprocessor),
        ("model", Ridge(alpha=1.0)),
    ])


def main():
    load_dotenv()
    for name in REQUIRED_ENV:
        require_env(name)

    frame = read_s3_csv()
    features = frame.drop(columns=["listing_id", "snapshot_date", TARGET])
    target = frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print(f"Test MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"Test RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
    print(f"Test R2:   {r2_score(y_test, predictions):.3f}")

    model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    print(f"Сохранено: {model_path}")


if __name__ == "__main__":
    main()
