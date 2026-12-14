# SIZE_REPORT.md — repo size investigation

Service root: `E:\FinalProjectDepi\deployment models\working_output\m5-service`
Branch: `main` — remote `https://github.com/Mhmd-sh3rawy/m5-mlflow-fastapi.git` (verified empty at start: `git ls-remote origin` printed no refs and exited `0`).

## BEFORE — measured 2026-12-14

Commands:

```powershell
# total + top-level folders
$all = Get-ChildItem -Recurse -File -Force; ($all | Measure-Object Length -Sum).Sum
Get-ChildItem -Directory -Force | ForEach-Object { (Get-ChildItem $_.FullName -Recurse -File -Force | Measure-Object Length -Sum).Sum }

# 30 largest files
Get-ChildItem -Recurse -File | Sort-Object Length -Descending | Select-Object -First 30 @{n='MB';e={[math]::Round($_.Length/1MB,1)}}, FullName

# Git object store
git count-objects -vH
```

### Total size

| Metric | Value |
|---|---|
| Files | 37,236 |
| Total size | **6.66 GB** (7,150,227,769 bytes) |
| `.git` directory | **535.2 MB** |
| `git count-objects -vH` | `count: 106`, `size: 535.13 MiB`, `in-pack: 0`, `packs: 0`, **`size-pack: 0 bytes`** (all loose objects; no pack yet) |

The 535 MB is the single commit `e09112a` ("first commit to upload to remote"), which tracked the
456 MB model checkpoint inside `mlruns/` plus the two 53 MB test-cache `.npz` files. The earlier
`git push` failed with `HTTP 408`, so the commit never reached the remote.

### Top-level folders (descending)

| Folder | Size |
|---|---|
| `.venv/` | 5,719.9 MB |
| `.git/` | 535.2 MB |
| `mlruns/` | 455.9 MB |
| `data/` | 106.3 MB |
| `tests/` | 0.2 MB |
| `scripts/` | 0.1 MB |
| `m5svc/` | 0.3 MB |
| `web/` | < 0.1 MB |
| `.pytest_cache/` | < 0.1 MB |

Tracked files before: **95 files, 563.9 MB total**. Largest tracked:

| MB | Path |
|---|---|
| 455.79 | `mlruns/2/models/m-4ee6639aa6c94128988849b33bd8bd5a/artifacts/artifacts/finetuned-ckpt/model.safetensors` |
| 53.56 | `data/test_cache/test_full_lr5e-6_s1000.npz` |
| 52.10 | `data/test_cache/test_zeroshot.npz` |
| 1.07 | `mlflow.db` |
| 0.21 | `data/jobs/*/bottom_forecast.parquet` (×3) |
| < 0.05 | code, `__pycache__/*.pyc`, docs |

### 30 largest files on disk

| MB | Path |
|---|---|
| 1215.4 | `.venv\Lib\site-packages\torch\lib\torch_cuda.dll` |
| 623.3 | `.venv\Lib\site-packages\torch\lib\dnnl.lib` |
| 562.6 | `.venv\Lib\site-packages\torch\lib\cudnn_engines_precompiled64_9.dll` |
| 518.9 | `.venv\Lib\site-packages\torch\lib\cublasLt64_11.dll` |
| 455.8 | `mlruns\2\models\m-4ee6639aa6c94128988849b33bd8bd5a\artifacts\artifacts\finetuned-ckpt\model.safetensors` |
| 428.9 | `.git\objects\b2\9780044aada501fd21c5303c267db8fa31de26` (loose copy of the 456 MB weights) |
| 284.6 | `.venv\Lib\site-packages\torch\lib\cusolver64_11.dll` |
| 266.9 | `.venv\Lib\site-packages\torch\lib\cufft64_10.dll` |
| 264.6 | `.venv\Lib\site-packages\torch\lib\cusparse64_11.dll` |
| 239.6 | `.venv\Lib\site-packages\torch\lib\torch_cpu.dll` |
| 229.9 | `.venv\Lib\site-packages\torch\lib\cudnn_adv64_9.dll` |
| 173.6 | `.venv\Lib\site-packages\torch\lib\cusolverMg64_11.dll` |
| 103.1 | `.venv\Lib\site-packages\torch\lib\cudnn_ops64_9.dll` |
| 84.6 | `.venv\Lib\site-packages\torch\lib\cublas64_11.dll` |
| 81.8 | `.venv\Lib\site-packages\torch\lib\cudnn_heuristic64_9.dll` |
| 62.3 | `.venv\Lib\site-packages\torch\lib\curand64_10.dll` |
| 53.6 | `.git\objects\3a\cbb8657aab278f9558f693c941b80385b4a140` (loose copy of `test_full_lr5e-6_s1000.npz`) |
| 53.6 | `data\test_cache\test_full_lr5e-6_s1000.npz` |
| 52.1 | `.git\objects\a2\ebfb8fb2f3155e9508b99c00a03046999966ac` (loose copy of `test_zeroshot.npz`) |
| 52.1 | `data\test_cache\test_zeroshot.npz` |
| 38.7 | `.venv\Lib\site-packages\torch\lib\nvrtc64_112_0.dll` |
| 37.8 | `.venv\Lib\site-packages\torch\lib\libprotoc.lib` |
| 36.0 | `.venv\Lib\site-packages\torch\lib\libprotobuf.lib` |
| 27.3 | `.venv\Lib\site-packages\torch\lib\torch_cpu.lib` |
| 20.6 | `.venv\Lib\site-packages\torch\lib\kineto.lib` |
| 19.6 | `.venv\Lib\site-packages\numpy.libs\libscipy_openblas64_-*.dll` |
| 19.3 | `.venv\Lib\site-packages\scipy.libs\libscipy_openblas64_-*.dll` |
| 18.4 | `.venv\Lib\site-packages\pyarrow\arrow.dll` |
| 16.3 | `.venv\Lib\site-packages\torch\lib\torch_python.dll` |
| 14.4 | `.venv\Lib\site-packages\pyarrow\arrow_flight.dll` |

### Originals outside the repo (must stay untouched)

| Path | Size | Note |
|---|---|---|
| `..\ft\full_lr5e-6_s1000\finetuned-ckpt\model.safetensors` | 455.79 MB | selected member, class A |
| `..\ft\full_lr5e-6_s1000\finetuned-ckpt\config.json` | 2.6 KB | selected member config, class A |
| `..\ft\<other 9 runs>\` | 491.3 MB | not in the selected ensemble, class C |
| `..\ft_val_*.npz` (9 files) | 697.7 MB | validation reference, class B |
| `..\zeroshot_val_default.npz` | 76.5 MB | validation reference, class B |
| `..\data\csv\` (raw M5 CSVs) | ~512 MB | class B (input data) |

## Classification

| Class | Examples | Goes to |
|---|---|---|
| **A. Needed at runtime** | `ft/full_lr5e-6_s1000/finetuned-ckpt/{config.json,model.safetensors}` (the only member in `config/ensemble.json`) | shipped separately as `models_slim/` (see `MODELS.md`) |
| **B. Needed only for development** | `ft_val_*.npz`, `zeroshot_val_default.npz`, `data/test_cache/*.npz`, raw M5 CSVs, local `mlruns/`, `mlflow.db` | ignored; regenerate with the scripts in `MODELS.md` §8 |
| **C. Not needed** | other 9 `ft/<run>/` folders (incl. `checkpoint-*`, optimizer state), `__pycache__`, `.pytest_cache`, `.venv`, logs | ignored; user may delete later (this task does not delete anything) |
| **D. Small and important — in Git** | code (`m5svc/`, `scripts/`, `tests/`, `web/`), `ensemble.json`, `config/ensemble.json`, `selection_report.md`, `test_metrics.json`, `models_manifest.json`, docs | tracked |

## AFTER — measured 2026-12-14 at commit `8c6afc0`

Commands:

```powershell
git count-objects -vH
git ls-files | Measure-Object
git ls-files | ForEach-Object { (Get-Item $_).Length } | Measure-Object -Sum
git clone https://github.com/Mhmd-sh3rawy/m5-mlflow-fastapi.git <temp>
```

### Git state

| Metric | Value |
|---|---|
| Commits | `cde660e` (initial slim commit), `e692e38` (Windows status-write retry), `8c6afc0` (docs) |
| Tracked files | **43** |
| Tracked bytes | **303,051 B (0.289 MB)** |
| Git object store | `count: 58`, `size: 134.07 KiB`, `size-pack: 0` (unpacked) |
| `.git` directory on disk | **170,421 B (0.163 MB)** |
| Largest tracked file | `m5svc/api.py`, 0.027 MB |
| Fresh clone | **1.4 s**, 71 files incl. `.git`, **451,762 B (0.431 MB)** |
| Clone tests | **17 passed, 1 skipped** in 58.6 s |
| Ignored paths in history | none (`models_slim`, `mlruns`, `*.npz`, `.venv`, `mlflow.db`, `finetuned-ckpt` absent) |
| Pushed refs | `main` (initial `cde660e`, Windows retry fix `e692e38`, then docs) |

### Savings table

| | Before | After | Saved |
|---|---|---|---|
| Project folder on disk | 6.66 GB | **6.36 GB** (originals kept; Git copy removed) | −0.30 GB (−4.5 %) |
| Git payload that must be pushed (`size-pack` / loose) | 561,124,475 B (535.13 MiB) | **137,287 B (134.07 KiB)** | **−99.98 %** |
| Everything that must be uploaded to run the service (Git + `models_slim/`) | 561,124,475 B (535.13 MiB) | **239,113,445 B (228.04 MiB)** | **−57.39 %** |
| – code only (Git) | 563.9 MB tracked (weights + test cache included) | **0.289 MB tracked** | −99.95 % (vs 563.9 MB) |
| – weights only (`models_slim/`) | 477,930,472 B (455.79 MiB, fp32) | **238,976,158 B (227.90 MiB, fp16)** | **−50.00 %** |

The 6.36 GB project size is dominated by `.venv/` (5.6 GB), which is ignored and never uploaded.
`..\m5-service-git-backup\` keeps the old 535 MB `.git` as a safety copy and can be deleted by the
user after confirming the push.

### Upload-time estimate at 0.5 Mbps (≈60 KB/s, `seconds = bytes / 62500`)

| Payload | Bytes | Time |
|---|---:|---:|
| Old Git payload (weights inside Git) | 561,124,475 | 8,978 s = **2.49 h** |
| New Git payload (code + history) | 137,287 | 2 s |
| Weights only, fp32 (456 MB) | 477,930,472 | 7,647 s = **2.12 h** |
| Weights only, fp16 (228 MB) | 238,976,158 | 3,824 s = **1.06 h** |
| **Total after (Git + fp16 weights)** | 239,113,445 | 3,826 s = **1.06 h** |

### Formats used

| Member | Original | Shipped | Why |
|---|---|---|---|
| `full_lr5e-6_s1000` | fp32 safetensors, 455.79 MiB | **fp16 safetensors**, 227.90 MiB + fp32 `config.json` | 500-series validation WRMSSE 0.7488304 → 0.7488115 (**−0.0025 %**, limit 0.1 %); halves the slow-line transfer; service still loads `torch_dtype=float32` |

`config/ensemble.json` and `ensemble.json` keep the member path
`ft/full_lr5e-6_s1000/finetuned-ckpt`; `models_slim/` mirrors it. `models_manifest.json` records
size + SHA-256 for every shipped file. Both original fp32 checkpoint and all other training folders
were left untouched.

