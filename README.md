# CTR Prediction API

A containerized CTR-style inference API built
with FastAPI and Docker.

## Overview

This repository demonstrates an ML serving
interface for advertising and recommendation
systems.

The current implementation uses a deterministic
demo scorer, not a trained CTR model.

## Architecture

```mermaid
flowchart LR
    A[Client] --> B[FastAPI]
    B --> C[Input Validation]
    C --> D[Demo Scorer]
    D --> E[Bounded Score]
```

## Features

- REST API for CTR-style prediction
- Pydantic request validation
- Bounded prediction scores
- Health check endpoint
- Model metadata endpoint
- Interactive Swagger documentation
- Docker containerization

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10 |
| API | FastAPI |
| Validation | Pydantic |
| Server | Uvicorn |
| Container | Docker |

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

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health |
| GET | /model-info | Model metadata |
| POST | /predict | Demo prediction |
| GET | /docs | Swagger UI |

## Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "ok": true,
  "service": "ctr-api"
}
```

## Prediction Example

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

Expected response (rounded for readability):

```json
{
  "score": 0.62,
  "model": "demo-ctr-model"
}
```

## Model Limitations

The current score is generated using deterministic
rules and is not a calibrated click probability.

This repository does not currently serve the
trained SASRec-DIN-inspired research model.

## Deployment

Demo deployment:

https://ctr-api.onrender.com/docs

The hosted endpoint may be unavailable.
Use the local Docker environment for testing.

## Roadmap

- [ ] Trained model artifact loading
- [ ] Training-serving feature parity
- [ ] Model readiness endpoint
- [ ] Batch inference
- [ ] Latency and throughput benchmarks

## Related Research

CTR prediction and sequential recommendation:

https://github.com/yoonjihyung2023/ctr-seqrec-avazu

Ranking evaluation toolkit:

https://github.com/yoonjihyung2023/ranking-eval-toolkit
