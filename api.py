"""Загрузка готового Pipeline и прогноз цены по JSON.

Модель читается из MODEL_DIR/model.pkl при старте приложения. Обучение здесь не выполняется
"""

import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel


def model_path():
    return Path(os.getenv("MODEL_DIR", "/app/artifacts")) / "model.pkl"


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def load_model():
    with model_path().open("rb") as file:
        return pickle.load(file)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request):
    frame = pd.DataFrame([listing.model_dump()])
    price = float(request.app.state.model.predict(frame)[0])
    return {"prediction": round(price, 2)}
