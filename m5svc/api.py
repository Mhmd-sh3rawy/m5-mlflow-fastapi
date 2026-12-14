"""FastAPI service for M5 revenue forecasting, validation, templates, and job management."""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from m5svc.config import (
    DEFAULT_HISTORY_DAYS,
    ENSEMBLE_JSON_PATH,
    INFERENCE_BATCH_SIZE,
    JOB_TTL_HOURS,
    JOBS_DIR,
    MLFLOW_MODEL_ALIAS,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    SAMPLE_SERIES_COUNT,
    SERVICE_ROOT,
    WEB_DIR,
)
from m5svc.data import (
    META_COLS,
    PreparedDataset,
    ValidationReport,
    load_bundled_calendar,
    load_bundled_prices,
    load_bundled_sales,
    read_tabular_bytes,
    validate_and_prepare,
)
from m5svc.ensemble import EnsembleResult, load_ensemble_config, run_ensemble
from m5svc.inference import get_device
from m5svc.mlflow_model import UNITS_OUTPUT_COLS
from m5svc.model_files import fast_check, require_models
from m5svc.revenue import (
    ALLOWED_ENTITY_COLS,
    ALLOWED_TIME_COLS,
    GROUPING_PRESETS,
    build_bottom_revenue_frame,
    group_revenue,
    resolve_group_columns,
)

logger = logging.getLogger("m5svc.api")


class RecordsForecastRequest(BaseModel):
    records: list[dict[str, Any]]
    calendar: list[dict[str, Any]] | None = None
    prices: list[dict[str, Any]] | None = None
    history_days: int | None = DEFAULT_HISTORY_DAYS
    end_day: int | None = None


def _parse_optional_int(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    val = str(raw).strip().lower()
    if val in ("", "null", "none", "all"):
        return None
    try:
        return int(val)
    except ValueError as exc:
        raise ValueError(f"Expected an integer or null, got '{raw}'.") from exc


def _split_group_by(group_by: list[str]) -> list[str]:
    cols: list[str] = []
    for item in group_by:
        for part in str(item).split(","):
            p = part.strip()
            if p and p not in cols:
                cols.append(p)
    return cols


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    """Single-worker background job queue with parquet persistence and 24h TTL cleanup."""

    def __init__(self, jobs_dir: Path = JOBS_DIR) -> None:
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[str, PreparedDataset]] = queue.Queue()
        self._lock = threading.Lock()
        self._model_info_cache: dict[str, Any] | None = None
        self._ensemble_cfg_cache: dict[str, Any] | None = None
        self._worker = threading.Thread(
            target=self._worker_loop, name="m5-forecast-worker", daemon=True
        )
        self._worker.start()

    def cleanup_expired_jobs(self, ttl_hours: float = JOB_TTL_HOURS) -> int:
        cutoff = time.time() - ttl_hours * 3600.0
        removed = 0
        if not self.jobs_dir.exists():
            return 0
        for child in self.jobs_dir.iterdir():
            if not child.is_dir():
                continue
            try:
                if child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def resolve_ensemble(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load ensemble config from MLflow Registry @champion when MLFLOW_TRACKING_URI is set, else local."""
        if self._ensemble_cfg_cache is not None and self._model_info_cache is not None:
            return self._ensemble_cfg_cache, self._model_info_cache

        source = "local"
        model_version: str | None = None
        model_uri: str | None = None
        ensemble_cfg: dict[str, Any]

        if MLFLOW_TRACKING_URI:
            try:
                import mlflow
                from mlflow.tracking import MlflowClient

                mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
                client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
                mv = client.get_model_version_by_alias(
                    MLFLOW_MODEL_NAME, MLFLOW_MODEL_ALIAS
                )
                model_uri = f"models:/{MLFLOW_MODEL_NAME}@{MLFLOW_MODEL_ALIAS}"
                pyfunc_loaded = mlflow.pyfunc.load_model(model_uri)
                unwrapped = pyfunc_loaded.unwrap_python_model()
                ensemble_cfg = unwrapped.ensemble_cfg
                source = "mlflow"
                model_version = str(mv.version)
            except Exception as exc:
                logger.warning(
                    "Falling back to local ensemble.json because MLflow model load failed: %s",
                    exc,
                )
                ensemble_cfg = load_ensemble_config(ENSEMBLE_JSON_PATH)
        else:
            ensemble_cfg = load_ensemble_config(ENSEMBLE_JSON_PATH)

        test_metrics = None
        test_metrics_path = SERVICE_ROOT / "test_metrics.json"
        if test_metrics_path.is_file():
            try:
                test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
            except Exception:
                test_metrics = None

        device = get_device()
        gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
        info = {
            "source": source,
            "model_name": MLFLOW_MODEL_NAME if source == "mlflow" else "local-ensemble",
            "model_alias": MLFLOW_MODEL_ALIAS if source == "mlflow" else None,
            "model_version": model_version,
            "model_uri": model_uri,
            "mlflow_tracking_uri": MLFLOW_TRACKING_URI or None,
            "weights": ensemble_cfg.get("weights", "equal"),
            "members": [
                {"name": m["name"], "ctx": m["ctx"]} for m in ensemble_cfg["members"]
            ],
            "val_wrmsse": ensemble_cfg.get("val_wrmsse"),
            "val_wspl": ensemble_cfg.get("val_wspl"),
            "zeroshot_val_wrmsse": ensemble_cfg.get("zeroshot_val_wrmsse"),
            "zeroshot_val_wspl": ensemble_cfg.get("zeroshot_val_wspl"),
            "best_single_name": ensemble_cfg.get("best_single_name"),
            "best_single_val_wrmsse": ensemble_cfg.get("best_single_val_wrmsse"),
            "best_single_val_wspl": ensemble_cfg.get("best_single_val_wspl"),
            "test_metrics": test_metrics,
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": gpu_name,
            "allowed_entity_cols": ALLOWED_ENTITY_COLS,
            "allowed_time_cols": ALLOWED_TIME_COLS,
            "grouping_presets": GROUPING_PRESETS,
        }
        self._ensemble_cfg_cache = ensemble_cfg
        self._model_info_cache = info
        return ensemble_cfg, info

    def invalidate_model_cache(self) -> None:
        self._ensemble_cfg_cache = None
        self._model_info_cache = None

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _status_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "status.json"

    def _write_status(self, job_id: str, payload: dict[str, Any]) -> None:
        p = self._status_path(job_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # On Windows a concurrent reader can briefly hold status.json open, making
        # os.replace fail with WinError 5. Retry instead of failing the forecast job.
        last_exc: PermissionError | None = None
        for _ in range(50):
            try:
                tmp.replace(p)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.01)
        assert last_exc is not None
        raise last_exc

    def read_status(self, job_id: str) -> dict[str, Any] | None:
        p = self._status_path(job_id)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def submit(self, prepared: PreparedDataset) -> dict[str, Any]:
        self.cleanup_expired_jobs()
        job_id = uuid.uuid4().hex[:12]
        status_doc = {
            "job_id": job_id,
            "status": "queued",
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "progress": {
                "member_index": 0,
                "total_members": 0,
                "member_name": None,
                "batch_done": 0,
                "batch_total": 0,
                "message": "Queued for inference",
            },
            "error": None,
            "validation": prepared.report.to_dict(),
            "metadata": {
                "n_series": len(prepared.meta),
                "end_day": prepared.end_day,
                "history_days": prepared.history_days,
                "effective_contexts": {},
                "forecast_start_date": prepared.report.forecast_start_date,
                "forecast_end_date": prepared.report.forecast_end_date,
            },
        }
        self._write_status(job_id, status_doc)
        self._queue.put((job_id, prepared))
        return status_doc

    def _log_serving_telemetry(
        self,
        job_id: str,
        prepared: PreparedDataset,
        ens_res: EnsembleResult,
        bottom_df: pd.DataFrame,
        model_info: dict[str, Any],
    ) -> None:
        if not MLFLOW_TRACKING_URI:
            return
        try:
            import mlflow

            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment("m5-serving")
            with mlflow.start_run(run_name=f"job-{job_id}"):
                mlflow.log_params(
                    {
                        "job_id": job_id,
                        "n_series": len(prepared.meta),
                        "last_observed_day": f"d_{prepared.end_day}",
                        "end_day": prepared.end_day,
                        "history_days": str(prepared.history_days),
                        "effective_contexts": json.dumps(ens_res.effective_contexts),
                        "model_source": model_info.get("source"),
                        "model_version": str(model_info.get("model_version")),
                    }
                )
                metrics: dict[str, float] = {
                    "total_latency_s": ens_res.total_latency_s,
                    "forecast_total_units": float(bottom_df["units_mean"].sum()),
                    "forecast_total_revenue": float(bottom_df["revenue_mean"].sum()),
                    "zero_forecast_share": ens_res.zero_forecast_share,
                }
                for m_name, lat in ens_res.member_latencies_s.items():
                    metrics[f"latency_s.{m_name}"] = float(lat)
                mlflow.log_metrics(metrics)
        except Exception as exc:
            logger.warning("Failed to log serving telemetry to MLflow: %s", exc)

    def _worker_loop(self) -> None:
        while True:
            job_id, prepared = self._queue.get()
            try:
                self._run_job(job_id, prepared)
            except Exception as exc:
                logger.exception("Forecast job %s failed", job_id)
                cur = self.read_status(job_id) or {"job_id": job_id}
                cur["status"] = "failed"
                cur["updated_at"] = _now_iso()
                cur["error"] = str(exc)
                self._write_status(job_id, cur)
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str, prepared: PreparedDataset) -> None:
        ensemble_cfg, model_info = self.resolve_ensemble()
        k = len(ensemble_cfg["members"])

        def _progress(m_idx: int, total_m: int, m_name: str, b_done: int, b_tot: int) -> None:
            cur = self.read_status(job_id) or {"job_id": job_id}
            cur["status"] = "running"
            cur["updated_at"] = _now_iso()
            cur["progress"] = {
                "member_index": m_idx,
                "total_members": total_m,
                "member_name": m_name,
                "batch_done": b_done,
                "batch_total": b_tot,
                "message": f"Running member {m_idx} of {total_m}: {m_name} ({b_done}/{b_tot})",
            }
            self._write_status(job_id, cur)

        _progress(1, k, ensemble_cfg["members"][0]["name"], 0, len(prepared.meta))
        ens_res = run_ensemble(
            prepared=prepared,
            ensemble_cfg=ensemble_cfg,
            batch_size=INFERENCE_BATCH_SIZE,
            progress_cb=_progress,
        )
        bottom_df = build_bottom_revenue_frame(prepared, ens_res)
        parquet_path = self._job_dir(job_id) / "bottom_forecast.parquet"
        bottom_df.to_parquet(parquet_path, index=False)

        total_rev = float(bottom_df["revenue_mean"].sum())
        total_units = float(bottom_df["units_mean"].sum())
        cur = self.read_status(job_id) or {"job_id": job_id}
        cur["status"] = "done"
        cur["updated_at"] = _now_iso()
        cur["progress"] = {
            "member_index": k,
            "total_members": k,
            "member_name": ensemble_cfg["members"][-1]["name"],
            "batch_done": len(prepared.meta),
            "batch_total": len(prepared.meta),
            "message": "Complete",
        }
        cur["metadata"] = {
            "n_series": len(prepared.meta),
            "end_day": prepared.end_day,
            "history_days": prepared.history_days,
            "effective_contexts": ens_res.effective_contexts,
            "member_latencies_s": ens_res.member_latencies_s,
            "total_latency_s": ens_res.total_latency_s,
            "zero_forecast_share": ens_res.zero_forecast_share,
            "total_revenue": total_rev,
            "total_units": total_units,
            "forecast_start_date": prepared.report.forecast_start_date,
            "forecast_end_date": prepared.report.forecast_end_date,
            "model_source": model_info.get("source"),
            "model_version": model_info.get("model_version"),
        }
        self._write_status(job_id, cur)
        self._log_serving_telemetry(job_id, prepared, ens_res, bottom_df, model_info)

    def load_bottom_frame(self, job_id: str) -> pd.DataFrame:
        status = self.read_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if status["status"] == "failed":
            raise HTTPException(
                status_code=422,
                detail=f"Job '{job_id}' failed: {status.get('error')}",
            )
        if status["status"] != "done":
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is currently '{status['status']}'.",
            )
        p = self._job_dir(job_id) / "bottom_forecast.parquet"
        if not p.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Forecast output for job '{job_id}' is missing.",
            )
        return pd.read_parquet(p)


_TEMPLATE_CACHE: dict[str, str] = {}


def _build_template_csv(kind: str) -> str:
    if kind in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[kind]
    if kind not in {"sales", "calendar", "prices"}:
        raise HTTPException(status_code=404, detail=f"Unknown template '{kind}'.")

    sample_sales = load_bundled_sales(nrows=20)
    if kind == "sales":
        csv_text = sample_sales.to_csv(index=False)
    elif kind == "calendar":
        cal = load_bundled_calendar()
        csv_text = cal.to_csv(index=False)
    else:
        prices = load_bundled_prices()
        pairs = set(zip(sample_sales["store_id"], sample_sales["item_id"]))
        mask = [
            (s, i) in pairs
            for s, i in zip(prices["store_id"], prices["item_id"])
        ]
        subset = prices.loc[mask]
        csv_text = subset.to_csv(index=False)

    _TEMPLATE_CACHE[kind] = csv_text
    return csv_text


async def _parse_upload_request(
    sales: UploadFile | None,
    calendar: UploadFile | None,
    prices: UploadFile | None,
    history_days_raw: str | None,
    end_day_raw: str | None,
    use_sample: bool,
) -> tuple[ValidationReport, PreparedDataset | None]:
    errors: list[str] = []
    history_days: int | None = DEFAULT_HISTORY_DAYS
    end_day: int | None = None

    try:
        history_days = _parse_optional_int(history_days_raw)
    except ValueError as exc:
        errors.append(str(exc))
    try:
        end_day = _parse_optional_int(end_day_raw)
    except ValueError as exc:
        errors.append(str(exc))

    sales_df: pd.DataFrame | None = None
    cal_df: pd.DataFrame | None = None
    prices_df: pd.DataFrame | None = None

    if use_sample:
        sales_df = load_bundled_sales(nrows=SAMPLE_SERIES_COUNT)
    elif sales is None:
        errors.append("Sales CSV file is required unless use_sample=true.")
    else:
        try:
            raw_sales = await sales.read()
            sales_df = read_tabular_bytes(
                raw_sales,
                filename=sales.filename or "sales.csv",
                string_cols=tuple(META_COLS),
            )
        except Exception as exc:
            errors.append(f"Could not read sales file: {exc}")

    if calendar is not None:
        try:
            raw_cal = await calendar.read()
            cal_df = read_tabular_bytes(
                raw_cal,
                filename=calendar.filename or "calendar.csv",
                string_cols=(
                    "date",
                    "weekday",
                    "d",
                    "event_name_1",
                    "event_type_1",
                    "event_name_2",
                    "event_type_2",
                ),
            )
        except Exception as exc:
            errors.append(f"Could not read calendar file: {exc}")

    if prices is not None:
        try:
            raw_prices = await prices.read()
            prices_df = read_tabular_bytes(
                raw_prices,
                filename=prices.filename or "sell_prices.csv",
                string_cols=("store_id", "item_id"),
            )
        except Exception as exc:
            errors.append(f"Could not read prices file: {exc}")

    if errors:
        return (
            ValidationReport(
                valid=False,
                errors=errors,
                history_days_requested=history_days,
                using_bundled_calendar=cal_df is None,
                using_bundled_prices=prices_df is None,
            ),
            None,
        )

    assert sales_df is not None
    return validate_and_prepare(
        sales_df=sales_df,
        calendar_df=cal_df,
        prices_df=prices_df,
        history_days=history_days,
        end_day=end_day,
        using_bundled_calendar=cal_df is None,
        using_bundled_prices=prices_df is None,
    )


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Fail fast at startup when the separately shipped model files are absent."""
    if getattr(app.state, "check_models", True) and os.environ.get(
        "M5_SKIP_MODEL_CHECK"
    ) != "1":
        require_models()
    yield


def create_app(jobs_dir: Path = JOBS_DIR, check_models: bool = True) -> FastAPI:
    """Construct the FastAPI application with all routes and static UI mount."""
    app = FastAPI(
        title="M5 Revenue Forecast Service",
        description="Chronos-2 fine-tuned ensemble revenue forecasting service for M5 records.",
        version="1.0.0",
        lifespan=_lifespan,
    )
    app.state.check_models = check_models
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    manager = JobManager(jobs_dir=jobs_dir)
    app.state.job_manager = manager

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        source = "local"
        loaded = ENSEMBLE_JSON_PATH.is_file()
        try:
            _, info = manager.resolve_ensemble()
            source = info["source"]
            loaded = True
        except Exception:
            pass
        try:
            model_issues = fast_check()
            models_ready = not model_issues
        except Exception:
            model_issues = []
            models_ready = False
        return {
            "status": "ok",
            "device": get_device(),
            "cuda_available": torch.cuda.is_available(),
            "ensemble_loaded": loaded,
            "model_source": source,
            "models_ready": models_ready,
            "missing_model_files": len(model_issues),
        }

    @app.get("/api/model-info")
    def model_info() -> dict[str, Any]:
        try:
            _, info = manager.resolve_ensemble()
            return info
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/templates/{kind}.csv")
    def download_template(kind: str) -> PlainTextResponse:
        csv_text = _build_template_csv(kind)
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{kind}_template.csv"'
            },
        )

    @app.post("/api/validate")
    async def validate_upload(
        sales: UploadFile | None = File(None),
        calendar: UploadFile | None = File(None),
        prices: UploadFile | None = File(None),
        history_days: str | None = Form(str(DEFAULT_HISTORY_DAYS)),
        end_day: str | None = Form(None),
        use_sample: bool = Form(False),
    ) -> dict[str, Any]:
        report, _ = await _parse_upload_request(
            sales=sales,
            calendar=calendar,
            prices=prices,
            history_days_raw=history_days,
            end_day_raw=end_day,
            use_sample=use_sample,
        )
        return report.to_dict()

    @app.post("/api/forecast", status_code=202)
    async def submit_forecast(
        sales: UploadFile | None = File(None),
        calendar: UploadFile | None = File(None),
        prices: UploadFile | None = File(None),
        history_days: str | None = Form(str(DEFAULT_HISTORY_DAYS)),
        end_day: str | None = Form(None),
        use_sample: bool = Form(False),
    ) -> JSONResponse:
        report, prepared = await _parse_upload_request(
            sales=sales,
            calendar=calendar,
            prices=prices,
            history_days_raw=history_days,
            end_day_raw=end_day,
            use_sample=use_sample,
        )
        if not report.valid or prepared is None:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": {
                        "message": "; ".join(report.errors),
                        "errors": report.errors,
                        "validation": report.to_dict(),
                    }
                },
            )
        job = manager.submit(prepared)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job["job_id"],
                "status": job["status"],
                "validation": report.to_dict(),
            },
        )

    @app.post("/api/forecast/records", status_code=202)
    def submit_forecast_records(payload: RecordsForecastRequest) -> JSONResponse:
        sales_df = pd.DataFrame(payload.records)
        for col in META_COLS:
            if col in sales_df.columns:
                sales_df[col] = sales_df[col].astype("string")
        cal_df = pd.DataFrame(payload.calendar) if payload.calendar is not None else None
        prices_df = pd.DataFrame(payload.prices) if payload.prices is not None else None

        report, prepared = validate_and_prepare(
            sales_df=sales_df,
            calendar_df=cal_df,
            prices_df=prices_df,
            history_days=payload.history_days,
            end_day=payload.end_day,
            using_bundled_calendar=cal_df is None,
            using_bundled_prices=prices_df is None,
        )
        if not report.valid or prepared is None:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": {
                        "message": "; ".join(report.errors),
                        "errors": report.errors,
                        "validation": report.to_dict(),
                    }
                },
            )
        job = manager.submit(prepared)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job["job_id"],
                "status": job["status"],
                "validation": report.to_dict(),
            },
        )

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        doc = manager.read_status(job_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return doc

    @app.get("/api/jobs/{job_id}/revenue")
    def get_job_revenue(
        job_id: str,
        group_by: list[str] = Query(default=[]),
        time: str = Query(default="none"),
        top: int | None = Query(default=50, ge=1),
        sort_by: str = Query(default="revenue_mean"),
        ascending: bool = Query(default=False),
    ) -> dict[str, Any]:
        df = manager.load_bottom_frame(job_id)
        cols = _split_group_by(group_by)
        try:
            grouped, summary = group_revenue(
                bottom_df=df,
                group_by=cols,
                time_grain=time,
                top=top,
                sort_by=sort_by,
                ascending=ascending,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        rows = grouped.where(pd.notna(grouped), None).to_dict(orient="records")
        return {**summary, "rows": rows}

    @app.get("/api/jobs/{job_id}/download")
    def download_job_csv(
        job_id: str,
        kind: str = Query(default="revenue"),
        group_by: list[str] = Query(default=[]),
        time: str = Query(default="none"),
    ) -> StreamingResponse:
        if kind not in {"revenue", "units"}:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid download kind '{kind}'. Expected 'revenue' or 'units'.",
            )
        df = manager.load_bottom_frame(job_id)
        cols = _split_group_by(group_by)
        try:
            resolved_cols = resolve_group_columns(cols, time)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if kind == "revenue":
            out_df, _ = group_revenue(df, group_by=cols, time_grain=time, top=None)
        elif not resolved_cols:
            out_df = df[UNITS_OUTPUT_COLS].copy()
        else:
            grouped, _ = group_revenue(df, group_by=cols, time_grain=time, top=None)
            total_u = float(df["units_mean"].sum())
            keep = [c for c in resolved_cols if c in grouped.columns] + ["units_mean"]
            out_df = grouped[keep].copy()
            out_df["share_pct"] = (
                100.0 * out_df["units_mean"] / total_u if total_u > 0 else 0.0
            )

        buf = io.StringIO()
        out_df.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="m5_{job_id}_{kind}.csv"'
            },
        )

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app


app = create_app()
