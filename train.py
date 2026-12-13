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


def prepare_frame(frame):
    """Отделить признаки от цены и убрать идентификатор со срезом."""
    features = frame.drop(columns=["listing_id", "snapshot_date", TARGET])
    target = frame[TARGET]
    return features, target


def split_train_test(features, target):
    return train_test_split(features, target, test_size=0.2, random_state=42)


def build_pipeline(alpha=1.0):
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
        ("model", Ridge(alpha=alpha)),
    ])


def regression_metrics(y_true, predictions):
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(root_mean_squared_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def main():
    load_dotenv()
    for name in REQUIRED_ENV:
        require_env(name)

    features, target = prepare_frame(read_s3_csv())
    X_train, X_test, y_train, y_test = split_train_test(features, target)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = regression_metrics(y_test, predictions)

    print(f"Test MAE:  {metrics['mae']:.2f}")
    print(f"Test RMSE: {metrics['rmse']:.2f}")
    print(f"Test R2:   {metrics['r2']:.3f}")

    model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    print(f"Сохранено: {model_path}")


if __name__ == "__main__":
    main()
