import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app.sequence_model import SeqCTR
from app.sequence_api import RAW_FIELDS, HISTORY_FIELDS, Predictor, PredictionRequest, app


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    columns = [*RAW_FIELDS, "event_hour", "weekday", "history_count"]
    vocab = {name: {"known": 1, "__MISSING__": 2} for name in columns}
    vocab["event_hour"] = {"7": 1, "8": 2, "9": 3}
    vocab["weekday"] = {"1": 1}
    vocab["history_count"] = {"0": 1, "1": 2, "2": 3}
    sizes = [len(vocab[c]) + 1 for c in columns]
    hist_cols = [columns.index(c) for c in HISTORY_FIELDS]
    torch.manual_seed(42)
    model = SeqCTR(sizes, hist_cols, 3).eval()
    torch.save({"state_dict": model.state_dict(), "sizes": sizes, "hist_cols": hist_cols,
                "history_length": 3}, tmp_path / "sequence.pt")
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "benchmark.json").write_text(json.dumps({
        "columns": columns, "arguments": {"history_length": 3}, "sample_hash": "synthetic"
    }))
    monkeypatch.setenv("CTR_MODEL_DIR", str(tmp_path))
    return tmp_path, model


def payload():
    return {"hour": "14102109", "features": {c: "known" for c in RAW_FIELDS},
            "history": [{"hour": "14102107", "device_id": "known", "site_id": "known",
                         "app_id": None, "device_model": "unseen"}]}


def test_prediction_matches_direct_forward(artifacts):
    path, model = artifacts
    predictor = Predictor(path)
    data = payload()
    expected_x = [1] * len(RAW_FIELDS) + [3, 1, 2]
    expected_h = [[1, 2, 0], [0, 0, 0], [0, 0, 0]]
    expected_mask = [True, False, False]
    assert predictor.tensors(PredictionRequest.model_validate(data)) == (expected_x, expected_h, expected_mask)
    with torch.inference_mode():
        expected = model(torch.tensor([expected_x]), torch.tensor([expected_h]),
                         torch.tensor([expected_mask])).sigmoid().item()
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        result = client.post("/predict", json=data)
        assert result.status_code == 200
        assert result.json()["score"] == pytest.approx(expected, abs=1e-6)
        batch = client.post("/predict/batch", json={"items": [data, data]})
        assert batch.status_code == 200
        assert batch.json()["scores"] == pytest.approx([expected, expected], abs=1e-6)


def test_reject_invalid_history_and_schema(artifacts):
    with TestClient(app) as client:
        data = payload()
        data["history"][0]["hour"] = data["hour"]
        assert client.post("/predict", json=data).status_code == 422
        data = payload()
        data["history"][0]["device_id"] = "wrong"
        assert client.post("/predict", json=data).status_code == 422
        data = payload()
        data["features"].pop("C1")
        assert client.post("/predict", json=data).status_code == 422
        data = payload()
        data["hour"] = "14103209"
        assert client.post("/predict", json=data).status_code == 422


def test_cold_start_and_truncation(artifacts):
    path, _ = artifacts
    predictor = Predictor(path)
    data = payload()
    data["history"] = []
    x, h, valid = predictor.tensors(PredictionRequest.model_validate(data))
    assert x[-1] == 1 and not any(valid)
    assert 0 <= predictor.predict([PredictionRequest.model_validate(data)])[0] <= 1
    data = payload()
    event = data["history"][0]
    data["history"] = [dict(event, hour=h) for h in ["14102108", "14102105", "14102107", "14102106"]]
    data["history"][1]["app_id"] = "known"
    _, h, valid = predictor.tensors(PredictionRequest.model_validate(data))
    assert h == [[1, 2, 0]] * 3 and all(valid)


def test_missing_artifact_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("CTR_MODEL_DIR", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json=payload()).status_code == 503


def test_mismatched_vocab_returns_503(artifacts):
    path, _ = artifacts
    vocab = json.loads((path / "vocab.json").read_text())
    vocab["C1"]["known"] = 9
    (path / "vocab.json").write_text(json.dumps(vocab))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
