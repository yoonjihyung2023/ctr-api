
# CTR Prediction API

[![CI](https://github.com/yoonjihyung2023/ctr-api/actions/workflows/ci.yml/badge.svg)](https://github.com/yoonjihyung2023/ctr-api/actions/workflows/ci.yml)

A containerized REST API demonstrating CTR prediction serving for advertising and recommendation systems.

**FastAPI | Python | Docker | GitHub Actions**

## Overview

This project demonstrates the engineering
workflow for exposing CTR-style predictions
through a REST API.

The current implementation uses a deterministic
demo scorer rather than a trained ML model.

## Architecture

```mermaid
flowchart LR
    A[Client] --> B[FastAPI]
    B --> C[Pydantic Validation]
    C --> D[Demo Scorer]
    D --> E[Score 0-1]
```

## Features

- REST API with input validation
- Bounded prediction scores
- Health and model metadata endpoints
- Interactive Swagger documentation
- Docker containerization
- GitHub Actions CI

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/model-info` | Model metadata |
| POST | `/predict` | Demo scoring |
| GET | `/docs` | Swagger UI |

## Quickstart

### Docker

```bash
docker build -t ctr-api .
docker run --rm -p 8000:8000 ctr-api
```

### Local Development

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Swagger UI:

http://localhost:8000/docs

## API Examples

### Health Check

```bash
curl http://localhost:8000/health
```

```json
{
  "ok": true,
  "service": "ctr-api"
}
```

### Model Information

```bash
curl http://localhost:8000/model-info
```

```json
{
  "model": "demo-ctr-model",
  "task": "CTR prediction",
  "output": "score in [0, 1]"
}
```

### Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_001",
    "item_id": "ad_001",
    "features": {
      "hour": 12,
      "device_type": 1
    }
  }'
```

Expected response, rounded for readability:

```json
{
  "score": 0.62,
  "model": "demo-ctr-model"
}
```

## Deployment

- [Swagger UI](https://ctr-api.onrender.com/docs)
- [Health Check](https://ctr-api.onrender.com/health)
- [Model Info](https://ctr-api.onrender.com/model-info)
- [CI Workflow](https://github.com/yoonjihyung2023/ctr-api/actions/workflows/ci.yml)

Hosted endpoint availability may vary.
The service can also be tested locally.

## Limitations

The current scorer is rule-based.
Its output is not a calibrated click probability.

The trained sequential recommendation model
from the related research repository is not
currently integrated into this API.

## Engineering Roadmap

- [ ] Trained model artifact loading
- [ ] Training-serving feature parity
- [ ] Model readiness checks
- [ ] Batch inference
- [ ] Latency and throughput benchmarks

## Related Projects

- [CTR Sequential Recommendation](https://github.com/yoonjihyung2023/ctr-seqrec-avazu)
- [Ranking Evaluation Toolkit](https://github.com/yoonjihyung2023/ranking-eval-toolkit)

## Technology Stack

- Python 3.10
- FastAPI
- Pydantic
- Uvicorn
- Docker
- GitHub Actions


## Verified Trained Model Inference

Validated on November 29, 2026, using the
actual trained SASRec-DIN-inspired model.

| Metric | Result |
|---|---|
| Dataset size | 2,000,000 impressions |
| ROC AUC | 0.742281 |
| LogLoss | 0.392768 |
| Model readiness | HTTP 200 |
| Sample prediction | 0.301808 |
| Artifact version | db981cac8c249176 |

### Verified Capabilities

- Chronological model training and evaluation
- Model checkpoint loading
- Vocabulary-based preprocessing
- FastAPI inference with trained model weights
- GitHub Actions automated testing

The trained model was successfully validated
in a Kaggle environment using FastAPI TestClient.

Public deployment is pending.
Model artifacts are stored privately.


## Inference Performance Benchmark

Benchmarked on November 29, 2026,
using the trained SASRec-DIN-inspired model.

| Metric | Result |
|---|---:|
| Requests | 200 |
| Warm-up requests | 20 |
| Mean latency | 3.77 ms |
| P50 latency | 3.74 ms |
| P95 latency | 4.37 ms |
| P99 latency | 4.76 ms |
| Sequential throughput | 265.01 req/s |
| Successful requests | 200/200 |

### Benchmark Configuration

- Environment: Kaggle
- Framework: PyTorch + FastAPI
- PyTorch threads: 4
- Model: SASRec-DIN-inspired
- Client: FastAPI TestClient
- Concurrency: 1

Results represent warm, in-process API inference
without external network overhead.
Production load testing is pending.
