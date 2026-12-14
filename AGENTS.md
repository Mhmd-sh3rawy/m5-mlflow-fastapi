# M5 Revenue Forecast Service — build spec

Build a deployable service that loads fine-tuned Chronos-2 models, averages the best ones into an ensemble, is packaged for MLflow, and exposes a website + API. The user uploads M5-style records and gets forecast **revenue** (total and grouped any way M5 can be grouped) for the next 28 days.

Do not invent behaviour that is not described here. Where something must be verified in the real files (marked **VERIFY**), inspect first, then proceed.

---

## READ FIRST — `status.md` handoff (mandatory)

You may run out of tokens/context before the work is finished, and a different agent will continue from where you stopped. The only thing that agent will have is the repo and `status.md`. Therefore:

1. **Your very first action**: if `status.md` already exists in the repo root, read it and continue from it (do not restart). If not, create it from the template below.
2. **Update `status.md` after every milestone** (each numbered section of this spec, each script that works, each test that passes or fails) and **before any long-running command** (inference, training-size downloads, docker builds). Never wait until the end.
3. **When you notice you are running low on budget** (or about to stop for any reason): stop starting new work, finish the file you are editing so the repo is not left broken, and write the final `status.md` update. A half-written `status.md` is a failure; a stale one is almost as bad.
4. Be concrete. Write exact file paths, exact commands, and exact error messages. Do not write "mostly done" — say what is done and what is not.
5. Never mark something as done unless you ran it and it worked. Record the command and the result.

Template for `status.md`:

```markdown
# status.md — last updated: <date/time>

## Goal (one line)
M5 revenue forecast service: ensemble of fine-tuned Chronos-2, MLflow-ready, website + API.

## Current state
<2-4 sentences: what works end-to-end right now, what does not>

## Checklist (spec section -> state: DONE / PARTIAL / TODO / BLOCKED)
- [ ] 2  select_ensemble.py + ensemble.json + selection_report.md
- [ ] 3  inference.py / ensemble.py (regression check vs ft_val_*.npz passing?)
- [ ] 4  revenue.py + grouping (sums == total test passing?)
- [ ] 5  API endpoints (list which exist)
- [ ] 5b History-window option + input validation + templates
- [ ] 6  MLflow pyfunc + logging + registry alias + docker-compose
- [ ] 7  Website (upload, history window, format guide, results)
- [ ] 8  Tests (list which pass / fail)

## Decisions made (and why)
- e.g. ensemble members chosen: ..., k=..., val WRMSSE=..., test WRMSSE=...
- e.g. LoRA checkpoints are merged / adapter-only (VERIFIED by ...)

## Files created / changed
- path — what it does — state

## How to run things right now
- exact commands for: env setup, selection script, API, website, tests, MLflow

## Known problems / things I verified are broken
- exact error text + where

## Next steps for the next agent (in order, most important first)
1. ...
2. ...

## Open questions for the user
- ...
```

**Build in this order** (so that if the budget ends early, the most useful parts already work): (1) repo skeleton + `status.md`; (2) `data.py`, `inference.py` and the regression check against `ft_val_*.npz` for one model; (3) `select_ensemble.py` → `ensemble.json`; (4) `ensemble.py` + `revenue.py` + their tests; (5) API with upload, `history_days` and validation; (6) website; (7) MLflow logging/registry/docker-compose; (8) test-window report and README; (9) stretch goals.

---

## 0. Inputs already on disk

Root (make it an env var `MODELS_ROOT`, default below):

```
E:\FinalProjectDepi\deployment models\working_output\
├── ft\<run_name>\...                 # one folder per fine-tuned model (final model is in finetuned-ckpt)  **VERIFY layout**
├── ft_val_<run_name>.npz             # validation-window forecasts of each model (Qb + agg::<level>)
├── zeroshot_val_default.npz          # zero-shot Chronos-2 reference forecasts
└── results.csv                       # one row per model: wrmsse, wspl, wrmsse_*, bias_pct, config(JSON), status ...
```

The 10 fine-tuned runs (all start from `amazon/chronos-2`, trained on data up to d_1885):

| run_name | mode | notes |
|---|---|---|
| lora_r8_lr1e-5_s1000 | LoRA r=8 | base config: ctx 512, 1000 steps, scope all |
| lora_r8_lr5e-5_s1000 | LoRA | higher lr |
| lora_r8_lr1e-4_s1000 | LoRA | higher lr |
| lora_r8_lr1e-5_s2000 | LoRA | 2000 steps |
| lora_r16_lr1e-5_s1000 | LoRA r=16 | |
| lora_r8_ctx365 | LoRA | **context 365** |
| lora_r8_ctx730 | LoRA | **context 730** |
| lora_r8_bottom_only | LoRA | trained on bottom series only (scope=bottom) |
| full_lr1e-6_s1000 | full fine-tune | |
| full_lr5e-6_s1000 | full fine-tune | |

**Each model must be run with the context length it was trained/evaluated with.** Read it from the `config` JSON column in `results.csv` (key `ctx`), never hard-code 512.

The original training/evaluation notebook is `__notebook_source__.ipynb` (provided with this spec). It is the source of truth for preprocessing, covariates, metrics and the quantile helpers. Port its code; do not re-derive it.

M5 raw files needed (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`): path in env `M5_DIR` (the user keeps them in `E:\DEPI\M5_forecast_competition`).

---

## 1. Repo layout

```
m5-service/
├── m5svc/
│   ├── config.py            # env vars, paths, H=28
│   ├── data.py              # parse/validate uploads, build covariates (ported from notebook)
│   ├── inference.py         # load a model, predict quantiles for bottom series
│   ├── ensemble.py          # quantile averaging + qmean (section 3)
│   ├── revenue.py           # units -> revenue, grouping (section 4)
│   ├── metrics.py           # WRMSSE / WSPL ported from the notebook (used by selection + tests)
│   ├── mlflow_model.py      # pyfunc wrapper (section 6)
│   └── api.py               # FastAPI app (section 5)
├── web/                     # static front-end (section 7)
├── scripts/
│   ├── select_ensemble.py   # section 2
│   ├── log_to_mlflow.py     # section 6
│   └── regression_check.py  # section 8
├── tests/
├── docker-compose.yml       # api + mlflow server
├── Dockerfile
├── pyproject.toml / requirements.txt (pin versions; chronos-forecasting>=2.0, peft, torch, transformers, mlflow, fastapi, uvicorn, pandas, numpy, scipy, pyarrow)
└── README.md
```

---

## 2. Choose the ensemble members (`scripts/select_ensemble.py`)

Theory behind the rule (put a short version in the README):

- For any convex loss, the loss of the average forecast is **never worse than the average of the members' losses** (for squared error: `(mean f − y)² = mean (f_m − y)² − mean (f_m − mean f)²`; the last term is the diversity gain). WRMSSE terms are norms and pinball loss is convex, so this holds for both of our metrics.
- The gain is limited by how correlated the members' errors are. All 10 models come from the same base model and data, so near-duplicates (e.g. lr1e-5 with 1000 vs 2000 steps) add almost nothing. Members that differ in **context length, training mode (LoRA vs full) or scope** add real diversity.
- With one validation window and ~10 candidates, estimated/optimised weights overfit. Use **equal weights on a small, pruned set** (k between 2 and 5).

Algorithm (deterministic, no manual picking):

1. Read `results.csv`. Keep rows with `phase == "4-finetune"`, `window == "val"` and `status` not `failed`. Keep the zero-shot row as reference.
2. Load each member's validation forecasts from `ft_val_<run_name>.npz` (`Qb`, shape `(N, 28, n_levels)`; `N = 30490`, row order = `sales_train_evaluation.csv`). Quantile levels = `Chronos2Pipeline.quantiles` (the notebook calls it `LEVELS_ALL`).
3. Compute with `metrics.py` (ported from the notebook: `prepare_window("val")`, `wrmsse_table`, `wspl_bottom`, `qmean`): per member **WRMSSE of the q-mean point forecast, bottom-up** and **WSPL**.
4. Drop any member that does not beat zero-shot on both WRMSSE and WSPL, or whose `|bias_pct| > 5`.
5. **Greedy forward selection, equal weights, no replacement**:
   - start from the member with the lowest WRMSSE;
   - repeatedly add the member that gives the lowest WRMSSE of the *averaged* forecast (average quantiles level-wise, then q-mean);
   - accept an addition only if WRMSSE improves by at least 0.25 % relative and WSPL does not get worse by more than 0.25 %;
   - stop at k = 5 or when no candidate is accepted.
6. If the final ensemble is not better than the best single member on validation, use that single member (k = 1) and say so.
7. Write `ensemble.json`:
   ```json
   {"members":[{"name":"...","ctx":512,"path":"ft/.../finetuned-ckpt"}],
    "weights":"equal","quantile_levels":[...],"val_wrmsse":0.0,"val_wspl":0.0,
    "selection_path":[{"k":1,"added":"...","wrmsse":0.0,"wspl":0.0}]}
   ```
   plus `selection_report.md` with: single-model table, the greedy path, and a pairwise "mean squared difference between members' q-means" matrix (diversity).

Honesty requirement: the validation window (d_1886–d_1913) was also used for early stopping/checkpoint choice (validation subset ends at d_1913) and for the hyper-parameter comparison, so val numbers are slightly optimistic. After selection, evaluate the ensemble **once** on the test window (history to d_1913, forecast d_1914–d_1941, actuals are in `sales_train_evaluation.csv`) and report it next to the best single model and zero-shot. Do not re-tune on the test result.

---

## 3. Inference and ensembling

**Preprocessing — copy the notebook exactly** (`build_inputs(end_day, "bottom", "predict")` and the code it depends on), refactored into pure functions of `(sales_df, calendar_df, prices_df)` instead of globals:

- target = daily units of the series, starting at its first positive-sales day (leading zeros trimmed); series with no sales at all → forecast 0.
- covariates (past and future, all three): `sell_price` (forward-fill then back-fill **within each series**, never-priced → 0), `snap` (the state's SNAP flag), `event` (1 if `event_name_1` or `event_name_2` is present).
- `Chronos2Pipeline.predict_quantiles(inputs, prediction_length=28, quantile_levels=LEVELS_ALL, batch_size=256, context_length=<member ctx>, cross_learning=False)`; then `np.maximum(.., 0)` and sort along the quantile axis.
- `cross_learning=False` means series are independent, so serving can batch or chunk freely.

Serving only needs **bottom-level (item × store)** forecasts. Do not run the aggregated-series inputs (`_inputs_agg`) in the service.

Run members **one at a time** (load → predict → free GPU memory → next) to keep memory flat. Cache each member's output per request.

**Ensemble (`ensemble.py`)**:

```python
Q_ens = sum(w_m * Q_m for m in members)      # w_m = 1/k, level-wise ("quantile averaging")
point = qmean(Q_ens, levels)                 # trapezoid-weighted mean from the notebook
```

Why quantile averaging and not mixing distributions: a convex combination of sorted quantile vectors stays sorted (no crossing), keeps the intervals as sharp as the members, and `qmean` is linear, so `qmean(mean Q) = mean(qmean Q)`. Mixing CDFs would widen intervals and is only useful if members are over-confident.

Loading a model: `Chronos2Pipeline.from_pretrained(<member path>, device_map=DEVICE)`. **VERIFY** whether LoRA runs saved a merged model or an adapter-only checkpoint; if adapter-only, load `amazon/chronos-2` and apply the adapter (peft), or merge once and cache the merged weights. The notebook patches `peft.tuners.lora.torchao.is_torchao_available = lambda: False` before using peft; keep that guard if the same error appears.

---

## 4. Revenue and grouping (`revenue.py`)

```
revenue[series, day] = units_mean[series, day] * sell_price[series, day]
```

- Price per forecast day comes from `sell_prices.csv` through `calendar.wm_yr_wk`, with the same forward/back-fill as above (if a series has no price at all its revenue is 0).
- Compute revenue **at bottom level once** and store it as a tidy frame:
  `id, item_id, dept_id, cat_id, store_id, state_id, d, date, wm_yr_wk, weekday, month, year, event_name_1, event_type_1, snap, units_mean, units_q10, units_q50, units_q90, price, revenue_mean`.
- **Every grouping is a pandas `groupby` on this cached frame** — changing the grouping in the UI never re-runs the models. Because everything is summed from the bottom level, all groupings add up exactly to the total (coherent).
- Allowed group-by columns (any combination): `state_id, store_id, cat_id, dept_id, item_id, id` and time/calendar columns `d, date, wm_yr_wk, month, year, weekday, event_name_1, event_type_1, snap`. Time grain: `none` (whole 28-day horizon), `day`, `week`, `month`.
- Presets in the UI: Total · State · Store · Category · Department · Item · State×Category · Store×Category · State×Department · Store×Department · Item×State · Item×Store · Weekday · Week.
- "City": M5 has no city column; stores are `CA_1…CA_4, TX_1…TX_3, WI_1…WI_3`. Label `store_id` as "Store / city" in the UI and say so in a tooltip.
- Uncertainty: **revenue sums only add as means**; quantiles of a sum are not the sum of quantiles. Return `revenue_mean` for every grouping. Return `revenue_p10 / p90` (= `units_q10/q90 × price`) **only for single series (item × store) rows**, and mark them as such. Do not display intervals for aggregated groups.

---

## 5. API (`api.py`, FastAPI)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/forecast` | multipart: `sales` (required), `calendar` (optional), `prices` (optional), `history_days` (optional, see 5b). Returns `202 {job_id}` |
| POST | `/api/validate` | same files, **no forecasting**: returns the validation report (errors, warnings, detected last day, number of series, history length available) so the UI can check files before running |
| GET | `/api/templates/{sales\|calendar\|prices}.csv` | downloadable example files in the exact expected format (first ~20 rows of real M5 data) |
| POST | `/api/forecast/records` | JSON body: list of M5-wide records (+ optional calendar/prices) – same job flow |
| GET | `/api/jobs/{id}` | `queued / running (member i of k) / done / failed`, error message if failed |
| GET | `/api/jobs/{id}/revenue?group_by=state_id,cat_id&time=none\|day\|week\|month&top=50` | grouped revenue JSON, plus `total` |
| GET | `/api/jobs/{id}/download?kind=revenue\|units&group_by=...` | CSV |
| GET | `/api/model-info` | ensemble members, ctx, model version/alias, validation + test metrics |
| GET | `/healthz` | liveness |

Input format ("records similar to M5"): the wide layout of `sales_train_evaluation.csv`: `id, item_id, dept_id, cat_id, store_id, state_id, d_1 … d_T`. The forecast is `d_{T+1} … d_{T+28}`.
- If `calendar` / `prices` are not uploaded, use the bundled M5 copies from `M5_DIR`; they must cover the 28 forecast days (M5 covers up to d_1969). If they do not, return a clear 422 explaining which days/weeks are missing.
- If hierarchy columns are missing, derive them from `id` (`{dept}_{item_no}_{store}_evaluation`).
- Validate: required columns, numeric non-negative `d_*` columns that are contiguous, ids unique, max rows (default 35 000), max file size (default 200 MB). Return the list of problems, not just the first.
- Jobs run in a background worker (a single GPU worker queue is enough). Store results under `data/jobs/<id>/` as parquet. Delete jobs older than 24 h.
- Add a "use sample data" option that forecasts ~200 series from the bundled M5 files so the demo works without uploads.

---

## 5b. CSV upload, history window, and telling the user how to format files

### Upload (required)
The user must be able to upload CSV files from the website (drag-and-drop + file picker) for `sales` (required), `calendar` and `prices` (optional; bundled M5 copies are used if omitted). Accept `.csv` (and `.csv.gz` / `.zip` containing one CSV). Read with pandas using explicit dtypes; handle UTF-8 with BOM, `,` or `;` delimiters (auto-detect), and Windows line endings.

### How much history to use (user-selectable)
The user chooses how much of their data the models see. Option `history_days`:

| UI choice | `history_days` |
|---|---|
| Last 3 months | 90 |
| Last 6 months | 180 |
| Last 1 year | 365 |
| Last 2 years (default) | 730 |
| All available data | `null` |

Rules:
- Applied **before** building model inputs: keep only the last `history_days` columns `d_(T-history_days+1) … d_T` of every series (and the matching covariate slices). Leading-zero trimming still happens after this cut.
- The effective context for each member is `min(member ctx, history_days, available history)`. Example: a member with ctx 730 given `history_days=365` uses 365. Never pad with fake data.
- Optional second control "Use data up to day": lets the user pick the last day to use (`end_day`, default = last column), so they can forecast from an earlier cut-off. The forecast is always the 28 days after it, and the calendar/prices must cover them.
- The models were trained and evaluated with contexts of 365–730 days. Show a warning when `history_days < 180` ("shorter history usually lowers accuracy; the models were tuned on 1–2 years") and when the file has fewer than 28 days (refuse; return 422).
- Series with less history than requested are not dropped; they simply use what exists. The validation report lists how many such series there are.
- Record `history_days`, effective contexts, `end_day` in the job metadata and in the MLflow serving run (section 6).

### Telling the user which format to use
The website must make the expected format impossible to miss:

1. A **"Data format guide"** panel on the upload page (collapsible, open by default on first visit) that states, in plain language:
   - **Recommended format: the M5 wide format**, one row per item × store, one column per day. Required columns: `id, item_id, dept_id, cat_id, store_id, state_id, d_1, d_2, …, d_T` (daily units sold; whole numbers ≥ 0; no gaps in the day numbering).
   - `id` pattern: `FOODS_1_001_CA_1_evaluation` (= `item_id` + `_` + `store_id` + `_evaluation`). `store_id` looks like `CA_1`, `state_id` like `CA`.
   - **calendar.csv** (optional): the M5 columns `date, wm_yr_wk, weekday, wday, month, year, d, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI`, with one row per day and **it must extend 28 days beyond the last day of sales**.
   - **sell_prices.csv** (optional): `store_id, item_id, wm_yr_wk, sell_price`, and it must contain prices for the 28 forecast days' weeks (otherwise the last known price is carried forward and the UI says so).
   - What is *not* accepted: dates as column headers, negative or text values in `d_*` columns, missing `d_` numbers, duplicate `id`s.
   - "Minimum history 28 days; 1–2 years recommended."
2. **Download template** buttons for the three files (from `/api/templates/...`).
3. **Instant validation on upload** (calls `/api/validate`): after choosing a file the UI shows a green/amber/red report: rows detected, last day detected (`d_T`), history length available, forecast period dates, items/stores/states found, and a list of concrete fixes ("Column `d_500` is missing between `d_499` and `d_501`", "Calendar ends on 2016-06-19 but the forecast needs 2016-07-17"). The Forecast button is disabled while there are errors; warnings do not block.
4. The same messages are returned by `/api/forecast` (422) in the same wording.
5. *(Stretch goal, only after everything else works)* accept **long format** `id, date, sales` and convert it to wide automatically, and say so in the UI.

---

## 6. MLflow (`mlflow_model.py`, `scripts/log_to_mlflow.py`)

Goal: everything is logged/registered so the user can connect their MLflow server by setting `MLFLOW_TRACKING_URI`.

1. **pyfunc model** `M5EnsembleModel(mlflow.pyfunc.PythonModel)`:
   - `load_context(context)`: read `ensemble.json`, record the member paths from `context.artifacts`, set up lazy per-member loading.
   - `predict(context, model_input, params=None)`: `model_input` = DataFrame in M5-wide format; `params` = `{"calendar_path": ..., "prices_path": ..., "return": "units"|"revenue"}`. Returns the bottom-level forecast frame from section 4.
   - Log with `mlflow.pyfunc.log_model(...)` using `artifacts={member_name: path, "ensemble": "ensemble.json", ...}`, explicit `pip_requirements`, an `input_example` (5 rows, truncated days) and a `signature`. **VERIFY** the installed MLflow version (MLflow 3 uses `name=`, older versions `artifact_path=`).
   - Because full fine-tunes are large, log only the selected members.
2. **Experiment `m5-ensemble`, one run for the ensemble**: params (members, k, ctx per member, weighting, selection thresholds, base model id), metrics (`val_wrmsse`, `val_wspl`, `test_wrmsse`, `test_wspl`, and the same per member as `member.<name>.val_wrmsse`), artifacts (`results.csv`, `ensemble.json`, `selection_report.md`).
   - Also log each of the 10 candidates as a lightweight run in experiment `m5-candidates` (params from the `config` JSON, metrics from `results.csv`, no weights) so the comparison table lives in MLflow.
3. **Registry**: register as `m5-chronos2-ensemble`, set alias `champion`. The API loads `models:/m5-chronos2-ensemble@champion` when `MLFLOW_TRACKING_URI` is set, otherwise the local `ensemble.json` + `ft/` folders. `/api/model-info` shows which source is in use and the version.
4. **Serving telemetry** (experiment `m5-serving`, one run per forecast job): `n_series`, `latency_s` per member and total, `forecast_total_units`, `forecast_total_revenue`, share of series forecast as zero, and a note of the last observed day. This is the hook for later monitoring (compare forecast vs actuals once actuals arrive).
5. `docker-compose.yml`: services `mlflow` (`mlflow server`, sqlite or postgres backend, artifact store volume, port 5000) and `api` (port 8000, GPU optional), with env `MLFLOW_TRACKING_URI=http://mlflow:5000`.

---

## 7. Website (`web/`)

Single page, no build step (plain HTML/JS + one small local charting lib; no CDN dependency). Flow:

1. Upload area for sales CSV (required), calendar and prices (optional), plus a "Use sample data" button. Next to it: the **Data format guide** panel and template download buttons (section 5b), and the live validation report after each file is chosen.
   - **History selector**: Last 3 months / 6 months / 1 year / **2 years (default)** / All data, plus the optional "use data up to day" control. Show the resulting dates ("Using 2015-06-20 → 2016-06-19, forecasting 2016-06-20 → 2016-07-17") and the accuracy warning for short history.
2. "Forecast" button (disabled while validation has errors) → progress (which member is running, i of k).
3. Result view:
   - KPI cards: **total forecast revenue (28 days)**, total units, number of series, forecast period.
   - Group-by builder: chips for each allowed column (multi-select), time-grain selector, presets from section 4, top-N and sort.
   - Table (sortable, with share-of-total %) and a bar/line chart of the current grouping.
   - Download CSV button.
   - Footer line: ensemble members and model version (from `/api/model-info`).
4. Friendly error messages from the validation list in section 5.

---

## 8. Tests and acceptance

- **Regression check (most important)**: for each selected member, run the service pipeline on `sales_train_evaluation` truncated to `d_1885` with the original calendar/prices and compare its `Qb` to `ft_val_<name>.npz` on a random sample of ≥ 500 series. Tolerance `rtol=1e-3, atol=1e-2` (GPU non-determinism). A mismatch means preprocessing or context length differs from the notebook — fix before continuing.
- Ensemble unit tests: quantiles stay non-decreasing; `qmean(mean Q) == mean(qmean Q)`; k = 1 reproduces the member exactly.
- Grouping tests: for every preset and for random column combinations, `sum(group revenue) == total revenue` to float tolerance.
- Metrics test: ported `wrmsse_table` reproduces the numbers in `results.csv` for at least one member (±1e-4).
- API tests: happy path, missing columns, non-contiguous `d_` columns, calendar not covering the horizon, oversized upload, semicolon-delimited CSV, BOM, `.zip` upload.
- History-window tests: `history_days=365` produces model inputs of length ≤ 365 for every member (even the ctx-730 one); `history_days=null` equals the notebook behaviour; `end_day` earlier than the last column ignores later columns completely (change the later values randomly → identical forecasts, same idea as the notebook's leakage test); `history_days < 28` or fewer than 28 days → 422.
- Validation tests: each message in 5b is produced by a matching bad file, and the templates from `/api/templates/*` pass validation and forecast successfully.
- MLflow test: log + register + load back with `mlflow.pyfunc.load_model` against a temporary file store and compare predictions with direct inference.

Deliver: the repo, an up-to-date `status.md` (see the top of this file), `ensemble.json` + `selection_report.md`, the test-window numbers (ensemble vs best single vs zero-shot), and a README with run instructions (local without Docker, and with docker-compose).

---

## 9. Constraints and pitfalls

- 30 490 bottom series × k members is heavy on CPU. Detect CUDA; on CPU, keep the sample/"subset" path working and warn about runtime in the UI. Process in chunks of `batch_size` and report progress.
- Do not run `cross_learning=True` (not used in training/evaluation of these models).
- Do not use the validation/test actuals for anything in the service itself; they are only for selection and reporting.
- Seeds: the notebook uses `SEED = 42`; inference is deterministic up to GPU numerics.
- Never unpickle user uploads; accept CSV/JSON only.
- Keep all thresholds (0.25 %, k ≤ 5, bias 5 %, row/file limits) in `config.py`, not scattered in code.
