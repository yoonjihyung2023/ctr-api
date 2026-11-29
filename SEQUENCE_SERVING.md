# SASRec-DIN-inspired CTR inference

This is an additive extension for `ctr-api`. It uses the original `SeqCTR`
architecture from the supplied chronological benchmark without changing its weights
or feature mapping. The existing demo `app/main.py` remains unchanged.

## 1. Recover original artifacts

From the same Kaggle run that generated your benchmark report, recover
`sequence.pt`, `vocab.json`, and `benchmark.json`. The reported output path is
`/kaggle/working/ctr_20261128_065503_838302`. Do not mix outputs from different runs.
If artifacts no longer exist, rerun the original benchmark with the same input,
arguments, dependency versions and seed. A retrained model is a new artifact; verify
its results independently rather than assuming the historical metric is reproduced.

The vocabulary may contain pseudonymous device and IP-related identifiers from the
Avazu dataset. Do not commit it, raw data, model files or prediction tables to a
public repository. Check applicable dataset terms before sharing any artifacts.
Keep all three files in a private local folder or access-controlled storage.
Only load checkpoints you trust. The loader uses `weights_only=True` and checks
schema and dimensions; it cannot establish that all three files originated from
the same training run.

## 2. Add source files to ctr-api

Copy these files into their corresponding paths in the existing repository.
Do not replace `app/main.py`, `Dockerfile`, or `README.md` yet. Merge the contents of
`sequence.gitignore.txt` and `sequence.dockerignore.txt` into the corresponding
existing ignore files; do not overwrite other rules. The two `.txt` files are
instructions, not required runtime files. Commit code on a separate branch and
review the new CI workflow. Use `app/sequence_api.py` as the new entrypoint only
after verification.

## 3. Local execution (Python 3.11 recommended)

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-sequence-test.txt
python -m pytest -q checks/test_sequence_api.py
```

Put your trusted artifacts in `artifacts/` (not tracked by git).

```bash
python -m uvicorn app.sequence_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. Check `/ready` first. The API deliberately returns
503 if the model is missing or incompatible; `/health` only verifies the process
is running. You can change `CTR_MODEL_DIR` and `CTR_THREADS` in your environment.

```bash
curl http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/model-info
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data-binary @sequence_request_example.json
```

The included example uses invented categories and is not a real Avazu record.
It demonstrates the schema only, not a performance or calibration claim.

## 4. Docker (local)

```bash
docker build -f Dockerfile.sequence -t ctr-sequence-api .
docker run --rm -p 127.0.0.1:8000:8000 --mount type=bind,source="$(pwd)/artifacts",target=/artifacts,readonly ctr-sequence-api
```

The artifact files must be readable by UID 10001. On Windows, use the absolute
artifact directory as the mount source. The image installs CPU PyTorch and loads
artifacts from a read-only mount. Never bake the private vocabulary into a
public image. Docker has not been built in the authoring environment.

## Input and preprocessing contract

- `hour`: Avazu `YYMMDDHH` string.
- `features`: all 21 raw feature keys, each with a string value or JSON null.
  Preserve the exact strings used during training; a null maps to the original
  `__MISSING__` category. Unseen/rare values map to index 0.
- `history`: caller-supplied earlier impressions belonging to the current
  `device_id`, in stable source order for tied hours. Do not provide labels.
  The server checks strictly earlier hours and matching device IDs, sorts by hour
  stably, retains the last trained history-length events and pads on the right.
- `event_hour`, `weekday`, `history_count` are derived server-side. A missing device
  ID requires an empty history. There is no online feature store; callers must
  provide complete recent history for offline/online parity.
- The server cannot authenticate device ownership or confirm the truth or
  completeness of caller-supplied history.
- `/predict/batch` accepts `{"items":[...]}`, up to 32 items.
- Output score is a sigmoid CTR estimate, not a validated calibrated probability.

## Verification and limitations

Five pytest tests passed locally on CPU PyTorch 2.10.0. A separate small synthetic
training run using the original benchmark's `train_seq`, `encode`, and
`previous_indices` functions produced exactly matching predictions for eight test
events (maximum absolute error 0.0). These checks do not validate the original
2M-row experiment artifacts, historical benchmark metrics, production latency or
actual deployment. The supplied report describes 2 million rows. The original
checkpoint was generated with CUDA PyTorch 2.11; loading it in the CPU environment
must be verified with the actual checkpoint. Dependency installation in a fresh
environment and GitHub Actions have not been run.

Deploy publicly only after artifact licensing/privacy review, authentication,
request size limits, traffic controls and deployment resource validation. This
is a local inference demonstration, not a production-ready service.
