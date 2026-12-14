# MODELS.md — model weights are shipped separately

## 1. Why the weights are not in Git

The selected Chronos-2 checkpoint is a 228–456 MB binary; the earlier Git object store reached
535 MB and `git push` died with `HTTP 408` on a 0.5 Mbps line. Git now tracks only code, configs,
and the small hash manifest; the weights are distributed separately (archive, USB drive, or
Hugging Face Hub) and verified locally.

## 2. Folder layout

Everything below `models_slim/` is ignored by Git. `models_slim/` mirrors the relative `path`
stored in `config/ensemble.json` (`ft/full_lr5e-6_s1000/finetuned-ckpt`), so `MODELS_ROOT`
can point at it without any path rewriting.

```text
m5-service/
├── config/ensemble.json                          (tracked)  member path + selection metadata
├── ensemble.json                                 (tracked)  same content, runtime default
├── models_manifest.json                          (tracked)  size + SHA-256 of every shipped file
├── results.csv                                   (tracked)  candidate metrics table
├── MODELS.md                                     (tracked)
├── SIZE_REPORT.md                                (tracked)
└── models_slim/                                  (IGNORED — restore this)
    └── ft/
        └── full_lr5e-6_s1000/
            └── finetuned-ckpt/
                ├── config.json                     1,118 bytes
                └── model.safetensors              238,975,040 bytes (227.90 MiB)
                                                   sha256: bd233275ab2c0062fc0e39bc3e0b6b3d...
```

The manifest is authoritative. Read it with `python -c "import json; print(json.load(open('models_manifest.json')))"`.

| Member | ctx | Kind | Shipped dtype | Files | Size |
|---|---|---|---|---|---|
| `full_lr5e-6_s1000` | 512 | full fine-tune | **fp16** (weights), fp32 config | `config.json`, `model.safetensors` | 227.91 MiB |
| **Total** | | | | 2 files | **227.91 MiB** |

## 3. Every ignored item

| Path | Size | Purpose | Class | How to get it back |
|---|---|---|---|---|
| `models_slim/ft/full_lr5e-6_s1000/finetuned-ckpt/model.safetensors` | 238,975,040 B (227.90 MiB) | selected member weights (fp16) | **A** | MODELS.md §4 (A/B/C), then `restore_models.py --verify` |
| `models_slim/ft/full_lr5e-6_s1000/finetuned-ckpt/config.json` | 1,118 B | member config | **A** | same archive / Hub repo |
| `..\ft\full_lr5e-6_s1000\finetuned-ckpt\*` | 455.79 MB | original fp32 training output (read-only source) | A source | keep the training output or regenerate with `make_slim_models.py` |
| `..\ft\<9 other runs>\` | 491.3 MB | candidates not selected (`checkpoint-*`, optimizer states) | C | not needed; keep or delete manually |
| `..\ft_val_*.npz` (9) | 697.7 MB | validation references for `regression_check.py` | B | produced by the training notebook; not needed to serve |
| `..\zeroshot_val_default.npz` | 76.5 MB | zero-shot validation reference | B | same as above |
| `..\data\csv\*.csv` (M5 raw CSVs) | ~512 MB | sample/validation input data | B | Kaggle M5 competition download (`M5_DIR`) |
| `data/test_cache/test_*.npz` | 105.7 MB | one-time test-window predictions | B | `scripts/eval_test_window.py` (recomputes from cache) |
| `mlruns/` | 455.9 MB | local MLflow artifact store (incl. logged model copy) | B | `scripts/log_to_mlflow.py` (after restoring weights) |
| `mlflow.db` | 1.1 MB | local MLflow metadata (runs + registry) | B | same as `mlruns/` |
| `data/jobs/` | ~0.6 MB | API runtime job outputs | C | recreated by the API |
| `.venv/` | 5.6 GB | local Python environment | C | `python -m venv .venv` + `pip install -r requirements.txt` |
| `__pycache__/`, `.pytest_cache/`, logs | < 50 MB | caches | C | recreated automatically |

## 4. Restore options

Use **one** of A/B/C, then always run the verification from §5.

### A. Download from the Hugging Face Hub

```bash
pip install huggingface_hub
# Whole repo (mirrors models_slim/ layout):
hf download TODO(user) --local-dir models_slim
# or only the missing files, resumable:
python scripts/restore_models.py --download --repo TODO(user)

python scripts/restore_models.py --verify
```

`TODO(user)`: publish `models_slim/` (or an archive with the same `ft/...` tree) and fill the
repo id above. No URL/checksum is invented here.

### B. Copy from a USB drive or shared folder

```powershell
python scripts/restore_models.py --copy-from "F:\m5-models"
python scripts/restore_models.py --verify
```

`--copy-from` searches the folder recursively, matches files by **name + exact size**, and places
them at the manifest paths. Any internal structure is fine.

Manual copy also works: put `model.safetensors` + `config.json` into
`models_slim/ft/full_lr5e-6_s1000/finetuned-ckpt/`, then verify.

### C. Google Drive / other file host

`TODO(user)`: add the share link and (preferably) a SHA-256 here. Download the archive, unpack it
so that `models_slim/ft/full_lr5e-6_s1000/finetuned-ckpt/model.safetensors` exists, then:

```powershell
python scripts/restore_models.py --verify
```

## 5. Verify the restore

```powershell
python scripts/restore_models.py --verify
```

The service also runs a **fast existence/size check at startup** (no hashing) and refuses to start
with a clear message when files are missing:

```text
RuntimeError: Model files are not ready (2 problem(s), checked existence/size).
  MISSING ft/full_lr5e-6_s1000/finetuned-ckpt/model.safetensors (expected 227.90 MB)
See MODELS.md -> Restore options, then run `python scripts/restore_models.py --verify`.
```

Successful output looks like:

```text
Manifest: ...\models_manifest.json
Models root: ...\models_slim
  OK      ft/full_lr5e-6_s1000/finetuned-ckpt/config.json
  OK      ft/full_lr5e-6_s1000/finetuned-ckpt/model.safetensors
Files: 2, total 227.91 MB

All 2 model files verified OK (size + sha256).
```

If the app starts with an empty `models_slim/`, uvicorn exits and `/healthz` is never served; set
`M5_SKIP_MODEL_CHECK=1` only for tests/dev without weights.

## 6. Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `MODELS_ROOT` | `./models_slim` (relative to the repo) | root that contains the member paths from `ensemble.json` |
| `ENSEMBLE_PATH` | `./ensemble.json` | ensemble config used by the API (the `ft/...` member path) |
| `M5_DIR` | `E:\DEPI\M5_forecast_competition` (dev machine) | folder with `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` |
| `MLFLOW_TRACKING_URI` | empty | when set, the API loads `m5-chronos2-ensemble@champion` from the registry |

Example:

```powershell
$env:MODELS_ROOT = (Resolve-Path .\models_slim)
$env:M5_DIR = "E:\DEPI\M5_forecast_competition"
python -m uvicorn m5svc.api:app --host 0.0.0.0 --port 8000
```

Docker Compose mounts `${MODELS_ROOT:-./models_slim}` at `/models` and defaults `M5_DIR` to
`../data/csv`.

## 7. Regenerate the slim weights from the original training folders

```powershell
# Defaults: --src .. (working_output), --dst ./models_slim, --ensemble ./config/ensemble.json, --dtype fp16
python scripts/make_slim_models.py `
  --src "E:\FinalProjectDepi\deployment models\working_output" `
  --dst .\models_slim --dtype fp16 --force

python scripts/restore_models.py --verify
```

The script copies only `config.json` + weights (+ tokenizer/adapter files if present), never
`checkpoint-*` or optimizer state, then loads the slim copy through `Chronos2Pipeline` and rewrites
`models_manifest.json`.

**Why fp16:** the fp32 weights are 455.79 MB; fp16 halves the download to 227.90 MiB. The 500-series
validation sample gave WRMSSE `0.7488304` (fp32) vs `0.7488115` (fp16), a **−0.0025 % relative
change** (limit: 0.1 %). The service still loads with `torch_dtype=float32`, so runtime behavior and
CPU/GPU support are unchanged. Use `--dtype fp32` to keep full precision.

## 8. Class B/C items

- **Validation `.npz` references**: generated by the training notebook (`ft_val_*.npz`,
  `zeroshot_val_default.npz`). Only `scripts/regression_check.py` and
  `tests/test_metrics_and_ensemble.py` need them; both fail/skip gracefully without them.
- **`data/test_cache/`**: recomputed by `scripts/eval_test_window.py`. The test window is evaluated
  only once by policy; run it again only for a deliberate re-evaluation.
- **`mlruns/` + `mlflow.db`**: recreate after restoring weights with
  `$env:MODELS_ROOT=(Resolve-Path .\models_slim); python scripts/log_to_mlflow.py` (add
  `--skip-candidates` when `results.csv` is unavailable). The API also works without MLflow via the
  local `ensemble.json` fallback.
- **Raw M5 CSVs**: download the M5 competition data from Kaggle and point `M5_DIR` at it.
- **`.venv/`, caches, other candidate runs**: not needed at runtime; reinstall/recreate as needed.

## TODO(user)

- `TODO(user)`: Hugging Face repo id for `models_slim/` (used in §4-A).
- `TODO(user)`: Google Drive or other download link + SHA-256 for the archive (§4-C).
- `TODO(user)`: confirm the fp16 distribution is acceptable (otherwise rebuild with `--dtype fp32`).
