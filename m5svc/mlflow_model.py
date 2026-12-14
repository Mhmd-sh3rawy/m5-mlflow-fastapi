"""MLflow pyfunc wrapper for the M5 Chronos-2 revenue ensemble."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from m5svc.config import INFERENCE_BATCH_SIZE
from m5svc.data import META_COLS, prepare_from_raw_files
from m5svc.ensemble import EnsembleResult, run_ensemble
from m5svc.revenue import build_bottom_revenue_frame

UNITS_OUTPUT_COLS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d",
    "date",
    "wm_yr_wk",
    "weekday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "snap",
    "units_mean",
    "units_q10",
    "units_q50",
    "units_q90",
]


class M5EnsembleModel(mlflow.pyfunc.PythonModel):
    """MLflow PythonModel wrapping sequential Chronos-2 ensemble inference and revenue."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        ensemble_path = Path(context.artifacts["ensemble"])
        raw_cfg = json.loads(ensemble_path.read_text(encoding="utf-8"))
        members = []
        for m in raw_cfg["members"]:
            m_copy = dict(m)
            if m["name"] in context.artifacts:
                m_copy["path"] = context.artifacts[m["name"]]
            members.append(m_copy)
        raw_cfg["members"] = members
        self.ensemble_cfg: dict[str, Any] = raw_cfg
        self.last_telemetry: dict[str, Any] = {}

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        params = params or {}
        if isinstance(model_input, pd.DataFrame):
            sales_df = model_input.copy()
        else:
            sales_df = pd.DataFrame(model_input)

        for col in META_COLS:
            if col in sales_df.columns:
                sales_df[col] = sales_df[col].astype("string")

        cal_path = params.get("calendar_path")
        prices_path = params.get("prices_path")
        calendar_df = (
            pd.read_csv(
                cal_path,
                dtype={
                    "date": "string",
                    "weekday": "string",
                    "d": "string",
                    "event_name_1": "string",
                    "event_type_1": "string",
                    "event_name_2": "string",
                    "event_type_2": "string",
                },
                low_memory=False,
            )
            if cal_path
            else None
        )
        prices_df = (
            pd.read_csv(
                prices_path,
                dtype={"store_id": "string", "item_id": "string"},
                low_memory=False,
            )
            if prices_path
            else None
        )

        history_days = params.get("history_days", None)
        if history_days is not None:
            history_days = int(history_days)
        end_day = params.get("end_day", None)
        if end_day is not None:
            end_day = int(end_day)

        prepared = prepare_from_raw_files(
            sales_df=sales_df,
            calendar_df=calendar_df,
            prices_df=prices_df,
            history_days=history_days,
            end_day=end_day,
        )
        batch_size = int(params.get("batch_size", INFERENCE_BATCH_SIZE))
        ens_res: EnsembleResult = run_ensemble(
            prepared=prepared,
            ensemble_cfg=self.ensemble_cfg,
            batch_size=batch_size,
        )
        bottom_df = build_bottom_revenue_frame(prepared, ens_res)
        self.last_telemetry = {
            "n_series": len(prepared.meta),
            "end_day": prepared.end_day,
            "history_days": prepared.history_days,
            "effective_contexts": ens_res.effective_contexts,
            "member_latencies_s": ens_res.member_latencies_s,
            "total_latency_s": ens_res.total_latency_s,
            "zero_forecast_share": ens_res.zero_forecast_share,
            "forecast_total_units": float(bottom_df["units_mean"].sum()),
            "forecast_total_revenue": float(bottom_df["revenue_mean"].sum()),
        }
        ret_kind = params.get("return", "revenue")
        if ret_kind == "units":
            return bottom_df[UNITS_OUTPUT_COLS].copy()
        if ret_kind == "revenue":
            return bottom_df
        raise ValueError(f"Unsupported return param '{ret_kind}'. Expected 'units' or 'revenue'.")
