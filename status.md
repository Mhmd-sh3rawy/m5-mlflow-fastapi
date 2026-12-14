# status.md — last updated: 2026-12-14

## Goal (one line)
M5 revenue forecast service: ensemble of fine-tuned Chronos-2, MLflow-ready, website + API.

## Current state
The service is complete and verified end-to-end on this machine. The repo is now **pushed to
GitHub and small enough to push**: model weights are excluded from Git, a 228 MiB fp16
`models_slim/` is shipped separately, and history was rewritten because the first (failed) commit
contained a 456 MB checkpoint. Remote `main` is pushed (latest code commit `e692e38`, followed by
docs commits); a fresh clone takes **1.4 s / 0.431 MB** and passes **17 tests + 1 skip**. See
`MODELS.md` for restore steps and `SIZE_REPORT.md` for measurements.

Runtime (unchanged): `.venv` Python 3.12.10, `torch==2.6.0+cu118` (CUDA available),
`chronos-forecasting==2.3.2`, `mlflow==3.18.1`. Ensemble is `k=1` (`full_lr5e-6_s1000`, ctx 512),
`val_wrmsse=0.59611`, `val_wspl=0.401529`; held-out test `0.695314` / `0.402374`.

## Results (exact)
- **Regression** (`scripts/regression_check.py`, full `sales_train_evaluation`): `n_series_run=30490`, `sample_size=500`, `max_abs_diff=1.75e-04`, `mean_abs_diff=5.18e-07`, `n_values_outside_tolerance=0`, `passed=true`.
- **Validation** (`d_1886..d_1913`): ensemble/selected `WRMSSE=0.59611`, `WSPL=0.401529`, bias `-0.53%`; zero-shot `0.747138`, `0.42082`.
- **Held-out test** (`d_1914..d_1941`, evaluated once): `WRMSSE=0.695314`, `WSPL=0.402374`, bias `-5.696%` (`test_metrics.json`).
- **Serving telemetry**: 200-series sample `forecast_total_revenue=30401.28`, `forecast_total_units=6250.47`, MLflow path `total_latency_s=18.647` (container CPU run ~24 s inference).
- **Slim/default serving smoke (new)**: with default `MODELS_ROOT=./models_slim` (fp16) and `TestClient`, `/healthz` → `models_ready=true`, 200-series sample forecast `done` in **15.1 s**, `total_revenue=31183.69`, `total_units=6472.42`; revenue endpoint returns groups.
- **Packaging (new)**: old `.git` 535.2 MB (single commit `e09112a` with a 455.79 MB loose blob). `.git` backup copied to `..\m5-service-git-backup` before rewriting. New tree: **43 files, 303,051 B (0.289 MB)**; `.git` 0.163 MB; object store `size-pack: 0`, 134.07 KiB loose. `models_slim/` = **227.90 MiB** (fp16, 2 files, SHA-256 `bd233275ab2c...` in `models_manifest.json`).
- **Push/clone (new)**: `git push -u origin main` succeeded (`cde660e`), follow-up retry fix pushed as `e692e38`; `git ls-remote` showed `main` at `e692e38` before the final docs commit. Fresh clone **1.4 s / 0.424 MB**, `pytest -q` → **17 passed, 1 skipped**.
- **fp16 evidence** (500-series validation sample, seed 42): WRMSSE `0.7488304` fp32 vs `0.7488115` fp16 → **−0.0025 % relative** (limit 0.1 %), so fp16 was adopted. Service still loads `torch_dtype=float32`.
- **Restore**: `python scripts/restore_models.py --verify` → both files `OK`, exit 0.
- **Startup failure check**: with `MODELS_ROOT` pointed at an empty folder, `TestClient` startup raises `RuntimeError: Model files are not ready (2 problem(s)...)` listing the missing paths and `MODELS.md → Restore options`.
- **Docker compose**: `docker compose config --quiet` exits `0`; bind source now `...\m5-service\models_slim` → `/models`, `...\working_output\data\csv` → `/m5data`.
- **Tests**: local and clone `pytest -q` → **17 passed, 1 skipped** (the skip is the metrics test whose external `ft_val_*.npz`/`results.csv` pair is absent from `models_slim`; it skips by design).

## Checklist (spec section -> state: DONE / PARTIAL / TODO / BLOCKED)
- [x] 2  select_ensemble.py + ensemble.json + selection_report.md (k=1 `full_lr5e-6_s1000`)
- [x] 3  inference.py / ensemble.py (full regression PASSES: 30490 series, max_abs=1.75e-04, 0 outside tolerance)
- [x] 4  revenue.py + grouping (sums == total for all presets/combinations; intervals only single series × day)
- [x] 5  API endpoints (all 8; tests pass; real 200-series forecast + revenue + download passed)
- [x] 5b History-window option + input validation + templates
- [x] 6  MLflow pyfunc + logging + registry alias + telemetry (local store + compose store verified)
- [x] 7  Website (browser-verified: render, validate, forecast, grouping, CSV, no console errors)
- [x] 8  Tests (15 previously; now 17 passed + 1 skip)
- [x] 9  `.gitignore` + `.dockerignore`; weights ignored, originals untouched
- [x] 10 `models_manifest.json` (size + SHA-256), `scripts/make_slim_models.py`, fp16 slim build verified by load
- [x] 11 `scripts/restore_models.py --verify` (full SHA-256) and fast size check at API startup
- [x] 12 `MODELS.md` restore procedure; `SIZE_REPORT.md` before/after
- [x] 13 Git history rewritten (backup at `..\m5-service-git-backup`) and `git push -u origin main` succeeded (`main` at `e692e38`, then docs commits)
- [x] 14 Fresh clone (1.4 s) + `pytest` (17 passed, 1 skip)

## Decisions made (and why)
- Ensemble selection: `k=1` (`full_lr5e-6_s1000`, ctx 512) vs zero-shot; second member degraded WRMSSE to `0.6007` (+0.77 % worse), so greedy selection stopped.
- **fp16 slim weights**: halves the upload (455.79 → 227.90 MiB); validation-sample WRMSSE changed by −0.0025 % (limit 0.1 %). `--dtype fp32` remains available.
- **History rewrite** instead of `filter-repo`: remote verified empty (`git ls-remote origin` → exit 0, no refs), only one local commit, so re-init was simpler. `.git` was backed up first.
- `MODELS_ROOT` now defaults to `./models_slim` (deployable layout); training scripts set it to `..\working_output` explicitly.
- `models_slim/` mirrors the member path from `ensemble.json` (`ft/<member>/finetuned-ckpt`) so no path rewriting is needed.
- `config/ensemble.json` is a tracked copy of the runtime config for the slim builder (same member path/metrics).
- API model check runs in the FastAPI **lifespan** (not import), so a weight-free clone can collect/run tests; `create_app(check_models=False)` and `M5_SKIP_MODEL_CHECK=1` are the explicit bypasses.
- Compose mounts `${MODELS_ROOT:-./models_slim}` (fp16 sizes match the manifest); image copies `models_manifest.json` and `config/`.
- `log_to_mlflow.py` falls back to the tracked root `results.csv` and logs candidates as optional, so it works with `MODELS_ROOT=models_slim`.
- `results.csv` (4 KB) and `models_manifest.json` are tracked; `mlflow.db`/`mlruns/`, `.npz`, parquet, `.venv`, caches are ignored.

## Files created / changed in this packaging pass
- `SIZE_REPORT.md` — before/after sizes, top files, upload estimates — updated
- `MODELS.md` — layout, ignored-item table, restore A/B/C, verify, env, rebuild — added
- `models_manifest.json` — 2 files, sizes, SHA-256 — generated
- `scripts/make_slim_models.py` — copies runtime files, fp16 conversion, load check, manifest — added/run
- `scripts/restore_models.py` — `--verify` / `--download` / `--copy-from` — added/run
- `m5svc/model_files.py` — manifest loader, fast size check, full SHA-256, clear errors — added
- `m5svc/api.py` — startup model check in lifespan, `/healthz` `models_ready`/`missing_model_files` — updated
- `m5svc/config.py` — `MODELS_ROOT` default `./models_slim` — updated
- `tests/test_model_files.py` + `tests/test_api.py` — manifest tests; `check_models=False` — added/updated
- `.gitignore` / `.dockerignore` — weights/data ignored; manifest kept in image — added/updated
- `docker-compose.yml` / `Dockerfile` / `README.md` — slim mount, manifest/config COPY, docs — updated
- `config/ensemble.json`, `results.csv` — tracked copies — added
- `.git` — backed up to `..\m5-service-git-backup`, then re-initialized — done

## How to run things right now
```powershell
cd "E:\FinalProjectDepi\deployment models\working_output\m5-service"
# verify restored weights (fast; --verify hashes 228 MB)
.venv\Scripts\python.exe scripts\restore_models.py --verify
# tests
.venv\Scripts\python.exe -m pytest -q
# dev data scripts (original outputs, not models_slim)
$env:MODELS_ROOT = "E:\FinalProjectDepi\deployment models\working_output"
.venv\Scripts\python.exe scripts\regression_check.py --member full_lr5e-6_s1000 --sample-only
.venv\Scripts\python.exe scripts\eval_test_window.py
# serve (default MODELS_ROOT=./models_slim)
Remove-Item Env:MODELS_ROOT
.venv\Scripts\python.exe -m uvicorn m5svc.api:app --host 0.0.0.0 --port 8000
```

## Known problems / verified broken
- Old push failures were `HTTP 408` on a 535 MB pack over ~0.5 Mbps ADSL; the new tracked tree is ~0.285 MB. `models_slim/` still needs a separate ~228 MiB transfer (~1.06 h at 60 KB/s).
- Model weights are **not** recoverable from Git. Without `models_slim/`, startup fails by design (`M5_SKIP_MODEL_CHECK=1` only for tests/dev).
- `pytest` shows 1 skip locally because `MODELS_ROOT=models_slim` has no `ft_val_*.npz`; set `MODELS_ROOT=..\working_output` for the full 15-test dev run.
- First clone test hit a Windows `PermissionError` in `status.json` atomic replace while a test reader held the file open. Fixed with a bounded retry in `JobManager._write_status` (`e692e38`); a fresh clone then passed all tests.
- The old 535 MB `.git` backup remains at `..\m5-service-git-backup` (user can delete after confirming the push).
- Docker image was last built/run before the `models_slim` mount change; only `docker compose config` was re-verified, not a fresh `up`.

## Next steps for the next agent
1. (Optional) Re-run the full compose stack against `./models_slim` (`docker compose up --build`), since the bind default changed.
2. (Optional) Delete `..\m5-service-git-backup` once the user confirms the remote history is correct.
3. Fill the two `TODO(user)` links in `MODELS.md` when the weight archive is published.

## TODO(user)
- `TODO(user)`: publish `models_slim/` and fill the Hugging Face repo id in `MODELS.md` §4-A.
- `TODO(user)`: add the Google Drive/other archive link + SHA-256 in `MODELS.md` §4-C.
- `TODO(user)`: confirm fp16 distribution is acceptable (else rebuild `--dtype fp32`, 455.79 MiB).

## Open questions for the user
- None (no force-push was needed; remote verified empty).
