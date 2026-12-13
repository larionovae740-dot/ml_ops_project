from io import BytesIO

import train
from tests.conftest import sample_frame


def test_prepare_frame_drops_id_and_keeps_target():
    frame = sample_frame()
    features, target = train.prepare_frame(frame)

    assert len(features) == len(target) == len(frame)
    assert "listing_id" not in features.columns
    assert "snapshot_date" not in features.columns
    assert "price" not in features.columns
    assert list(features.columns) == train.NUMERIC + train.CATEGORICAL


def test_read_s3_csv_uses_client_body(monkeypatch):
    payload = sample_frame(n=6).to_csv(index=False).encode()

    class FakeClient:
        def get_object(self, **kwargs):
            assert kwargs["Bucket"] == "bucket"
            assert kwargs["Key"] == "prepared/train.csv"
            return {"Body": BytesIO(payload)}

    monkeypatch.setattr(train.boto3, "client",
                        lambda *args, **kwargs: FakeClient())
    for name, value in {
        "KEY_ID": "test-key",
        "ACCESS_KEY": "test-secret",
        "S3_BUCKET": "bucket",
        "S3_KEY": "prepared/train.csv",
        "S3_ENDPOINT": "https://storage.example",
        "S3_REGION": "ru-central1",
    }.items():
        monkeypatch.setenv(name, value)

    frame = train.read_s3_csv()
    features, target = train.prepare_frame(frame)
    assert len(features) == 6
    assert target.notna().all()
