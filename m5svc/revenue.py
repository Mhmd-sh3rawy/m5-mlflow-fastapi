"""Bottom-level revenue computation and coherent pandas groupby aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from m5svc.config import H
from m5svc.data import PreparedDataset
from m5svc.ensemble import EnsembleResult

ALLOWED_ENTITY_COLS = ["state_id", "store_id", "cat_id", "dept_id", "item_id", "id"]
ALLOWED_TIME_COLS = [
    "d",
    "date",
    "wm_yr_wk",
    "month",
    "year",
    "weekday",
    "event_name_1",
    "event_type_1",
    "snap",
]
ALLOWED_GROUP_BY = set(ALLOWED_ENTITY_COLS) | set(ALLOWED_TIME_COLS)
ALLOWED_TIME_GRAINS = {"none", "day", "week", "month"}

GROUPING_PRESETS: list[dict[str, Any]] = [
    {"id": "total", "label": "Total", "group_by": [], "time": "none"},
    {"id": "state", "label": "State", "group_by": ["state_id"], "time": "none"},
    {"id": "store", "label": "Store / city", "group_by": ["store_id"], "time": "none"},
    {"id": "cat", "label": "Category", "group_by": ["cat_id"], "time": "none"},
    {"id": "dept", "label": "Department", "group_by": ["dept_id"], "time": "none"},
    {"id": "item", "label": "Item", "group_by": ["item_id"], "time": "none"},
    {"id": "state_cat", "label": "State × Category", "group_by": ["state_id", "cat_id"], "time": "none"},
    {"id": "store_cat", "label": "Store × Category", "group_by": ["store_id", "cat_id"], "time": "none"},
    {"id": "state_dept", "label": "State × Department", "group_by": ["state_id", "dept_id"], "time": "none"},
    {"id": "store_dept", "label": "Store × Department", "group_by": ["store_id", "dept_id"], "time": "none"},
    {"id": "item_state", "label": "Item × State", "group_by": ["item_id", "state_id"], "time": "none"},
    {"id": "item_store", "label": "Item × Store", "group_by": ["item_id", "store_id"], "time": "none"},
    {"id": "weekday", "label": "Weekday", "group_by": ["weekday"], "time": "none"},
    {"id": "week", "label": "Week", "group_by": [], "time": "week"},
]

BOTTOM_FRAME_COLUMNS = [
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
    "price",
    "revenue_mean",
]


def build_bottom_revenue_frame(
    prepared: PreparedDataset,
    ensemble_result: EnsembleResult,
) -> pd.DataFrame:
    """Build the tidy bottom-level (N * H rows) units + price + revenue DataFrame."""
    meta = prepared.meta
    n_series = len(meta)
    ed = prepared.end_day
    fut_cal = prepared.calendar.iloc[ed : ed + H].reset_index(drop=True)
    fut_prices = prepared.price_fill[:, ed : ed + H]

    # State-specific SNAP flag for each (series, forecast_day)
    fut_snap_matrix = prepared.snap_state[prepared.state_idx, ed : ed + H]

    units_mean = ensemble_result.units_mean.astype(np.float64)
    units_q10 = ensemble_result.units_q10.astype(np.float64)
    units_q50 = ensemble_result.units_q50.astype(np.float64)
    units_q90 = ensemble_result.units_q90.astype(np.float64)
    price = fut_prices.astype(np.float64)
    revenue_mean = units_mean * price

    event_name_1 = fut_cal["event_name_1"].fillna("None").astype(str).to_numpy()
    event_type_1 = fut_cal["event_type_1"].fillna("None").astype(str).to_numpy()

    data = {
        "id": np.repeat(meta["id"].astype(str).to_numpy(), H),
        "item_id": np.repeat(meta["item_id"].astype(str).to_numpy(), H),
        "dept_id": np.repeat(meta["dept_id"].astype(str).to_numpy(), H),
        "cat_id": np.repeat(meta["cat_id"].astype(str).to_numpy(), H),
        "store_id": np.repeat(meta["store_id"].astype(str).to_numpy(), H),
        "state_id": np.repeat(meta["state_id"].astype(str).to_numpy(), H),
        "d": np.tile(fut_cal["d"].astype(str).to_numpy(), n_series),
        "date": np.tile(fut_cal["date"].astype(str).to_numpy(), n_series),
        "wm_yr_wk": np.tile(fut_cal["wm_yr_wk"].astype(int).to_numpy(), n_series),
        "weekday": np.tile(fut_cal["weekday"].astype(str).to_numpy(), n_series),
        "month": np.tile(fut_cal["month"].astype(int).to_numpy(), n_series),
        "year": np.tile(fut_cal["year"].astype(int).to_numpy(), n_series),
        "event_name_1": np.tile(event_name_1, n_series),
        "event_type_1": np.tile(event_type_1, n_series),
        "snap": fut_snap_matrix.astype(np.int8).ravel(),
        "units_mean": units_mean.ravel(),
        "units_q10": units_q10.ravel(),
        "units_q50": units_q50.ravel(),
        "units_q90": units_q90.ravel(),
        "price": price.ravel(),
        "revenue_mean": revenue_mean.ravel(),
    }
    return pd.DataFrame(data, columns=BOTTOM_FRAME_COLUMNS)


def resolve_group_columns(group_by: list[str] | None, time_grain: str = "none") -> list[str]:
    """Validate requested group_by columns + time grain and return ordered column list."""
    if time_grain not in ALLOWED_TIME_GRAINS:
        raise ValueError(
            f"Invalid time grain '{time_grain}'. Allowed: {sorted(ALLOWED_TIME_GRAINS)}."
        )
    cols: list[str] = []
    for col in group_by or []:
        c = col.strip()
        if not c:
            continue
        if c not in ALLOWED_GROUP_BY:
            raise ValueError(
                f"Invalid group_by column '{c}'. Allowed: {sorted(ALLOWED_GROUP_BY)}."
            )
        if c not in cols:
            cols.append(c)

    if time_grain == "day":
        for tc in ("d", "date"):
            if tc not in cols:
                cols.append(tc)
    elif time_grain == "week":
        if "wm_yr_wk" not in cols:
            cols.append("wm_yr_wk")
    elif time_grain == "month":
        for tc in ("year", "month"):
            if tc not in cols:
                cols.append(tc)
    return cols


def is_single_series_day_grouping(group_cols: list[str]) -> bool:
    """True only when each group row corresponds to a single (item x store, day) bottom row."""
    has_series = ("id" in group_cols) or (
        "item_id" in group_cols and "store_id" in group_cols
    )
    has_day = ("d" in group_cols) or ("date" in group_cols)
    return bool(has_series and has_day)


def group_revenue(
    bottom_df: pd.DataFrame,
    group_by: list[str] | None = None,
    time_grain: str = "none",
    top: int | None = None,
    sort_by: str = "revenue_mean",
    ascending: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate cached bottom-level revenue DataFrame coherently for any grouping."""
    group_cols = resolve_group_columns(group_by, time_grain)
    total_revenue = float(bottom_df["revenue_mean"].sum())
    total_units = float(bottom_df["units_mean"].sum())
    single_series_day = is_single_series_day_grouping(group_cols)

    if not group_cols:
        grouped = pd.DataFrame(
            [
                {
                    "units_mean": total_units,
                    "revenue_mean": total_revenue,
                    "share_pct": 100.0 if total_revenue > 0 else 0.0,
                }
            ]
        )
    else:
        agg_spec: dict[str, tuple[str, str]] = {
            "units_mean": ("units_mean", "sum"),
            "revenue_mean": ("revenue_mean", "sum"),
        }
        if single_series_day:
            agg_spec["units_q10"] = ("units_q10", "sum")
            agg_spec["units_q50"] = ("units_q50", "sum")
            agg_spec["units_q90"] = ("units_q90", "sum")
            agg_spec["price"] = ("price", "mean")

        grouped = (
            bottom_df.groupby(group_cols, sort=True, dropna=False)
            .agg(**agg_spec)
            .reset_index()
        )
        if single_series_day:
            grouped["revenue_p10"] = grouped["units_q10"] * grouped["price"]
            grouped["revenue_p90"] = grouped["units_q90"] * grouped["price"]
        grouped["share_pct"] = (
            100.0 * grouped["revenue_mean"] / total_revenue
            if total_revenue > 0
            else 0.0
        )

    if sort_by in grouped.columns:
        grouped = grouped.sort_values(by=sort_by, ascending=ascending, kind="mergesort")
    elif group_cols:
        grouped = grouped.sort_values(by="revenue_mean", ascending=False, kind="mergesort")

    total_groups = len(grouped)
    if top is not None and top > 0 and len(grouped) > top:
        grouped = grouped.head(top)

    summary = {
        "total_revenue": total_revenue,
        "total_units": total_units,
        "group_by": group_cols,
        "time_grain": time_grain,
        "total_groups": total_groups,
        "returned_rows": len(grouped),
        "has_intervals": single_series_day,
        "interval_note": (
            "Single series (item × store, day) intervals: revenue_p10/p90 = units_q10/q90 × price."
            if single_series_day
            else "Uncertainty intervals are omitted for aggregated groups because quantiles of a sum are not the sum of quantiles."
        ),
    }
    return grouped.reset_index(drop=True), summary
