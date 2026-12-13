import pickle

import numpy as np

import train
from tests.conftest import sample_frame


def fitted_pipeline():
    features, target = train.prepare_frame(sample_frame())
    X_train, X_test, y_train, y_test = train.split_train_test(features, target)
    pipeline = train.build_pipeline(alpha=1.0)
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test


def test_pipeline_prediction_count_matches_rows():
    pipeline, X_test, _ = fitted_pipeline()
    predictions = pipeline.predict(X_test)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_predictions_match(tmp_path):
    pipeline, X_test, _ = fitted_pipeline()
    before = pipeline.predict(X_test)
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    with path.open("rb") as file:
        loaded = pickle.load(file)
    after = loaded.predict(X_test)
    assert np.allclose(before, after)
