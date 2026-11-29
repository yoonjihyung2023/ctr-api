"""Stateless CPU inference for the original chronological SeqCTR benchmark."""
import hashlib
import json
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from .sequence_model import SeqCTR

LOG = logging.getLogger(__name__)
HISTORY_FIELDS = ("site_id", "app_id", "device_model")
DERIVED = {"event_hour", "weekday", "history_count"}
RAW_FIELDS = (
    "C1", "banner_pos", "site_id", "site_domain", "site_category",
    "app_id", "app_domain", "app_category", "device_id", "device_ip",
    "device_model", "device_type", "device_conn_type", "C14", "C15",
    "C16", "C17", "C18", "C19", "C20", "C21",
)
MAX_HISTORY = 200
MAX_BATCH = 32


def parse_hour(value: str) -> datetime:
    if len(value) != 8 or not value.isascii() or not value.isdigit():
        raise ValueError("hour must use Avazu YYMMDDHH format")
    result = datetime.strptime(value, "%y%m%d%H")
    if result.strftime("%y%m%d%H") != value:
        raise ValueError("invalid Avazu hour")
    return result


class HistoryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hour: StrictStr
    device_id: StrictStr
    site_id: StrictStr | None
    app_id: StrictStr | None
    device_model: StrictStr | None

    @field_validator("hour")
    @classmethod
    def validate_hour(cls, value):
        parse_hour(value)
        return value


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hour: StrictStr
    features: dict[str, StrictStr | None]
    history: list[HistoryEvent] = Field(default_factory=list, max_length=MAX_HISTORY)

    @field_validator("hour")
    @classmethod
    def validate_hour(cls, value):
        parse_hour(value)
        return value

    @field_validator("features")
    @classmethod
    def validate_features(cls, value):
        if set(value) != set(RAW_FIELDS):
            missing = sorted(set(RAW_FIELDS) - set(value))
            extra = sorted(set(value) - set(RAW_FIELDS))
            raise ValueError(f"feature schema mismatch: missing={missing}, extra={extra}")
        return value


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[PredictionRequest] = Field(min_length=1, max_length=MAX_BATCH)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


class Predictor:
    def __init__(self, folder: Path):
        paths = {name: folder / name for name in ("sequence.pt", "vocab.json", "benchmark.json")}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing artifact: {path.name}")
        report = json.loads(paths["benchmark.json"].read_text(encoding="utf-8"))
        vocab = json.loads(paths["vocab.json"].read_text(encoding="utf-8"))
        # Only load artifacts from your own trusted training run.
        ckpt = torch.load(paths["sequence.pt"], map_location="cpu", weights_only=True)
        self.columns = report["columns"]
        if len(self.columns) != len(RAW_FIELDS) + len(DERIVED) or set(self.columns) != set(RAW_FIELDS) | DERIVED:
            raise ValueError("unexpected feature schema")
        if set(vocab) != set(self.columns):
            raise ValueError("vocabulary schema mismatch")
        sizes = ckpt["sizes"]
        hist_cols = ckpt["hist_cols"]
        self.length = ckpt["history_length"]
        if type(self.length) is not int or not 1 <= self.length <= MAX_HISTORY:
            raise ValueError("unsupported history length")
        if report["arguments"]["history_length"] != self.length:
            raise ValueError("report and checkpoint history lengths differ")
        if hist_cols != [self.columns.index(name) for name in HISTORY_FIELDS]:
            raise ValueError("history column ordering mismatch")
        if sizes != [len(vocab[name]) + 1 for name in self.columns]:
            raise ValueError("vocabulary dimensions differ from checkpoint")
        for mapping in vocab.values():
            if not isinstance(mapping, dict) or any(type(i) is not int for i in mapping.values()):
                raise ValueError("invalid vocabulary")
            if set(mapping.values()) != set(range(1, len(mapping) + 1)):
                raise ValueError("invalid vocabulary indices")
        self.vocab = vocab
        self.model = SeqCTR(sizes, hist_cols, self.length)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        # Buffers affect feature ordering; check they were not replaced incompatibly.
        expected_offsets = torch.tensor([sum(sizes[:i]) for i in range(len(sizes))])
        if not torch.equal(self.model.offsets, expected_offsets) or not torch.equal(self.model.hist_cols, torch.tensor(hist_cols)):
            raise ValueError("checkpoint feature buffers do not match schema")
        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):
            raise ValueError("nonfinite model parameters")
        self.model.eval()
        hashes = {name: digest(path) for name, path in paths.items()}
        self.metadata = {
            "model": "SASRec-DIN-inspired",
            "artifact_version": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16],
            "history_length": self.length,
            "device": "cpu",
            "benchmark_sample_hash": report.get("sample_hash"),
            "history_source": "client-provided, strictly earlier hours",
            "calibrated": False,
        }

    def encode(self, name, value):
        return self.vocab[name].get("__MISSING__" if value is None else value, 0)

    def tensors(self, item: PredictionRequest):
        event_hour = parse_hour(item.hour)
        device_id = item.features["device_id"]
        events = []
        for event in item.history:
            when = parse_hour(event.hour)
            if when >= event_hour:
                raise ValueError("history must be strictly earlier than the current hour")
            if device_id is None or event.device_id != device_id:
                raise ValueError("history must belong to the current device")
            events.append((when, event))
        # Stable sort: request order breaks ties within earlier hours, like file order.
        events.sort(key=lambda pair: pair[0])
        events = events[-self.length:]
        features = dict(item.features)
        features.update(event_hour=str(event_hour.hour), weekday=str(event_hour.weekday()),
                        history_count=str(len(events)))
        current = [self.encode(name, features[name]) for name in self.columns]
        history = [[self.encode(name, getattr(event, name)) for name in HISTORY_FIELDS]
                   for _, event in events]
        valid = [True] * len(history) + [False] * (self.length - len(history))
        history.extend([[0] * len(HISTORY_FIELDS) for _ in range(self.length - len(history))])
        return current, history, valid

    @torch.inference_mode()
    def predict(self, items):
        data = [self.tensors(item) for item in items]
        x, h, valid = zip(*data)
        scores = self.model(torch.tensor(x, dtype=torch.long),
                            torch.tensor(h, dtype=torch.long),
                            torch.tensor(valid, dtype=torch.bool)).sigmoid().tolist()
        if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
            raise RuntimeError("invalid prediction")
        return scores


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = None
    try:
        threads = int(os.getenv("CTR_THREADS", "1"))
        if not 1 <= threads <= 32:
            raise ValueError("CTR_THREADS must be between 1 and 32")
        torch.set_num_threads(threads)
        app.state.predictor = Predictor(Path(os.getenv("CTR_MODEL_DIR", "artifacts")))
    except Exception:
        LOG.exception("Model could not be loaded; readiness and prediction will return 503")
    yield


app = FastAPI(title="Sequential CTR Prediction API", version="1.0.0", lifespan=lifespan)


def ready(request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Trained model artifacts are not available")
    return predictor


@app.get("/health")
def health():
    return {"ok": True, "service": "ctr-sequence-api"}


@app.get("/ready")
def readiness(request: Request):
    return {"ready": True, "artifact_version": ready(request).metadata["artifact_version"]}


@app.get("/model-info")
def model_info(request: Request):
    return ready(request).metadata


@app.post("/predict")
def predict(item: PredictionRequest, request: Request):
    predictor = ready(request)
    try:
        scores = predictor.predict([item])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"score": scores[0], "model": predictor.metadata["model"],
            "artifact_version": predictor.metadata["artifact_version"]}


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest, request: Request):
    predictor = ready(request)
    try:
        scores = predictor.predict(batch.items)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"scores": scores, "model": predictor.metadata["model"],
            "artifact_version": predictor.metadata["artifact_version"]}
