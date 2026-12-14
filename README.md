# M5 Revenue Forecast Service

Deployable 28-day M5 revenue forecasting service built on fine-tuned **Chronos-2** models (`amazon/chronos-2`), with deterministic ensemble selection, coherent bottom-up revenue grouping, MLflow packaging & registry support, a FastAPI backend, and a static web interface.

---

## Architecture & Ensemble Theory

- **Coherent bottom-up forecasting:** The service predicts bottom-level (`item_id × store_id`) daily unit quantiles (`21` Chronos-2 quantile levels) over the next 28 days (`d_{T+1}..d_{T+28}`), multiplies `units_mean × sell_price` into a tidy bottom-level revenue table, and computes every grouping via `pandas.groupby` on that cached table. Every grouping sums exactly to the total.
- **Padding-free batching:** Chronos-2 left-pads every series in a batch to the longest one. For short-history series this shifts the input patch phase and changes upper quantiles, so the service groups inputs by effective context length before batching: every forward pass contains equal-length series and no series is padded. Verified against `ft_val_full_lr5e-6_s1000.npz` with `rtol=1e-3, atol=1e-2` (500-series check: max abs diff `1.75e-04`, zero values outside tolerance).
- **Uncertainty honesty:** Revenue quantiles do **not** add across items or days. Only `revenue_mean` is returned for aggregated groups; `revenue_p10 / p90 = units_q10/q90 × price` are shown **only** for single bottom-series (`item_id × store_id`) daily rows.
- **Why quantile averaging & greedy selection:**
  - For any convex loss (including squared-error WRMSSE terms and pinball loss WSPL), the loss of an averaged forecast is never worse than the average of the members' losses: `(mean f − y)² = mean(f_m − y)² − mean(f_m − mean f)²`.
  - Equal-weight level-wise quantile averaging preserves quantile monotonicity (no crossing) and, by linearity of the trapezoid `qmean`, satisfies `qmean(mean Q) = mean(qmean Q)`.
  - Because all 10 candidate runs share the same base model and training data, errors are correlated and equal weights avoid overfitting on a single validation window. Deterministic greedy forward selection starts from the best valid member (`full_lr5e-6_s1000`, `val_wrmsse_bu=0.5961`, `val_wspl=0.4015`) and stops at `k=1` when no additional member improves WRMSSE by ≥ 0.25% relative (see [selection_report.md](selection_report.md)).

---

## Results

Validation (`d_1886`–`d_1913`) was used for checkpoint comparison and greedy selection, so it is slightly optimistic. The test window (`d_1914`–`d_1941`) was evaluated **once** and not re-tuned.

| model | val WRMSSE | val WSPL | test WRMSSE | test WSPL | test bias |
|---|---:|---:|---:|---:|---:|
| zero-shot (ctx=512) | 0.7471 | 0.4208 | 0.7378 | 0.4206 | -2.23% |
| best single (`full_lr5e-6_s1000`) | 0.5961 | 0.4015 | 0.6953 | 0.4024 | -5.70% |
| selected ensemble (k=1) | 0.5961 | 0.4015 | 0.6953 | 0.4024 | -5.70% |

The selected ensemble is the best single member (`k=1`); adding a second member failed the ≥0.25% WRMSSE improvement rule. Test bias is −5.70% (under-forecast) and is reported as-is rather than tuned on the test window. Raw numbers are in `test_metrics.json`, `ensemble.json`, and `selection_report.md`.

---

## Project Layout

```text
m5-service/
├── m5svc/
│   ├── config.py          # env vars, paths, thresholds (0.25%, k<=5, bias 5%, limits)
│   ├── data.py            # CSV/ZIP/JSON parsing, validation, notebook-ported covariates
│   ├── inference.py       # full + LoRA checkpoint loading, chunked bottom inference
│   ├── ensemble.py        # level-wise quantile averaging + qmean orchestration
│   ├── revenue.py         # bottom-level revenue + coherent groupby aggregation
│   ├── metrics.py         # WRMSSE / WSPL / qmean ported from __notebook_source__.ipynb
│   ├── mlflow_model.py    # MLflow pyfunc M5EnsembleModel
│   ├── model_files.py     # startup presence/size check + SHA-256 verification
│   └── api.py             # FastAPI app, worker queue, templates, static UI mount
├── config/ensemble.json   # ensemble config used by the slim builder (same member path)
├── ensemble.json          # runtime ensemble config (tracked, small)
├── models_manifest.json   # size + SHA-256 of the separately shipped weights
├── results.csv            # candidate metrics (tracked, small)
├── web/                   # zero-build static frontend (HTML/CSS/JS + SVG charts)
├── scripts/
│   ├── select_ensemble.py # deterministic greedy selection -> ensemble.json + report
│   ├── regression_check.py# verifies service Qb vs ft_val_*.npz (rtol=1e-3, atol=1e-2)
│   ├── eval_test_window.py# one-time held-out test window evaluation (d_1914-d_1941)
│   ├── log_to_mlflow.py   # logs candidates, ensemble run, pyfunc model, @champion alias
│   ├── make_slim_models.py# copies only runtime files -> models_slim/ + manifest
│   └── restore_models.py  # verify / download / copy the separately shipped weights
├── models_slim/           # IGNORED: restored weights (227.9 MiB, fp16) — see MODELS.md
├── tests/                 # pytest suite (metrics, ensemble, grouping, history, API, MLflow)
├── Dockerfile
├── docker-compose.yml
├── MODELS.md              # weight restore procedure
├── SIZE_REPORT.md         # before/after repository size measurements
└── requirements.txt
```

---

## Running Locally (Without Docker)

### 1. Environment setup
```powershell
cd "E:\FinalProjectDepi\deployment models\working_output\m5-service"
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
```

Environment variables:
- `MODELS_ROOT`: root that contains the member paths from `ensemble.json` (default: `./models_slim`; restore it first — see [MODELS.md](MODELS.md)). Training/dev scripts point it at the original `working_output` folder instead.
- `ENSEMBLE_PATH`: ensemble config (default: `./ensemble.json`)
- `M5_DIR`: path containing `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` (default on this machine: `E:\DEPI\M5_forecast_competition`, falling back to `MODELS_ROOT/data/csv`)
- `MLFLOW_TRACKING_URI`: optional MLflow tracking server URI (e.g., `http://127.0.0.1:5000`); when unset, loads local `ensemble.json`
- `INFERENCE_BATCH_SIZE`: batch size for Chronos-2 inference (default: `256`)

**Model weights are not in Git.** Restore `models_slim/` once (`python scripts/restore_models.py --verify` shows what is missing) and the API starts with the default `MODELS_ROOT`. Missing or wrongly sized files abort startup with a clear message. The original fp32 training checkpoint stays untouched.

**GPU is optional.** The service detects CUDA automatically and falls back to CPU. Serving a small/200-series sample on CPU is practical; a full 30,490-series forecast is much slower on CPU (the bundled UI warns about this). To force CPU even when a GPU exists, set `CUDA_VISIBLE_DEVICES=""` before starting the API or running a script.

### 2. Ensemble selection & regression check (development data)
```powershell
# These scripts need the original training output (ft/, *.npz, raw CSVs), not models_slim/.
$env:MODELS_ROOT = "E:\FinalProjectDepi\deployment models\working_output"
.venv\Scripts\python.exe scripts\select_ensemble.py
.venv\Scripts\python.exe scripts\regression_check.py
.venv\Scripts\python.exe scripts\eval_test_window.py
# Rebuild the deployable fp16 folder + manifest from the selected checkpoint:
.venv\Scripts\python.exe scripts\make_slim_models.py --src $env:MODELS_ROOT --force
```

### 3. Start the API + Website
```powershell
.venv\Scripts\python.exe -m uvicorn m5svc.api:app --host 0.0.0.0 --port 8000
```
Open <http://localhost:8000> for the web UI, or <http://localhost:8000/docs> for OpenAPI docs.

### 4. Log & register to MLflow (optional local MLflow server)
```powershell
# Terminal 1: start MLflow tracking server
.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000

# Terminal 2: log m5-candidates, m5-ensemble, and register @champion
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe scripts\log_to_mlflow.py
```

Or use a serverless local sqlite store (this is the verified run in this repo):
```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
.venv\Scripts\python.exe scripts\log_to_mlflow.py
```
This creates `mlflow.db` plus the default `mlruns/` artifact store, with 10 `m5-candidates` runs, one `m5-ensemble` run, and registry version 1 of `m5-chronos2-ensemble` under alias `champion`. Point the API at it with `$env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"`; `/api/model-info` will show `source: mlflow`. Each forecast job also logs to the `m5-serving` experiment (latency, totals, zero-forecast share, last observed day).

### 5. Run tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Running With Docker Compose

```bash
# Restore models_slim/ first (see MODELS.md).
export MODELS_ROOT="./models_slim"
export M5_DIR="/path/to/m5_csv_dir"
docker compose up --build
```
- **MLflow UI:** <http://localhost:5000>
- **API + Web UI:** <http://localhost:8000>

`MODELS_ROOT` defaults to `./models_slim` and is mounted read-only at `/models`; the service checks file sizes at startup and exits with a restore hint if anything is missing.

To register the champion model into the compose MLflow server once running:
```bash
docker compose exec api python scripts/log_to_mlflow.py --tracking-uri http://mlflow:5000
docker compose restart api   # pick up models:/m5-chronos2-ensemble@champion
```
Until a model is registered there, the API falls back to the local `ensemble.json` (logged as a warning).

The compose file is validated with `docker compose config` (Docker CLI `29.10.2`, Compose `v5.8.1`), and `.dockerignore` keeps the build context at ~0.4 MB. The stack was also built and run end-to-end with Docker Engine `29.1.3` inside WSL2 (no Windows daemon): both images build (`python:3.12-slim` + `torch 2.6.0+cu118`, 9.99 GB each, shared layers ≈10.5 GB), `mlflow` is healthy, the API serves the registry model (`m5-chronos2-ensemble@champion`, source `mlflow`), and a 200-series sample forecast runs on CPU (~24 s inference).

Two compose-only details are already configured and worth keeping if you edit the file:
- `--allowed-hosts mlflow:5000,localhost:5000,127.0.0.1:5000` — without it MLflow 3 rejects the `mlflow:5000` Host header (`403 Invalid Host header - possible DNS rebinding attack`).
- `--artifacts-destination /mlflow/artifacts --serve-artifacts` — serves artifacts through the tracking server (`mlflow-artifacts:/`), so a client on another machine can load `models:/m5-chronos2-ensemble@champion`. Do not use `--default-artifact-root` with a container-local path for this.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/forecast` | Multipart upload (`sales`, optional `calendar`, `prices`, `history_days`, `end_day`, `use_sample`) → `202 {job_id}` |
| `POST` | `/api/validate` | Same inputs without running models; returns validation report (errors, warnings, date ranges) |
| `GET` | `/api/templates/{sales\|calendar\|prices}.csv` | Downloadable example M5-format CSV files |
| `POST` | `/api/forecast/records` | JSON body `{records, calendar?, prices?, history_days?, end_day?}` → `202 {job_id}` |
| `GET` | `/api/jobs/{id}` | Job status, per-member progress, metadata, and errors |
| `GET` | `/api/jobs/{id}/revenue` | Coherent grouped revenue (`group_by`, `time=none\|day\|week\|month`, `top`, `sort_by`, `ascending`) |
| `GET` | `/api/jobs/{id}/download` | Download CSV (`kind=revenue\|units`, `group_by`, `time`) |
| `GET` | `/api/model-info` | Active model source (`local` or `mlflow`), members, `ctx`, validation & test metrics, runtime device |
| `GET` | `/healthz` | Liveness & hardware check |
