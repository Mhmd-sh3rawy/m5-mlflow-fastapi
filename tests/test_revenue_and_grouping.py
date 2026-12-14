"""Tests for bottom-level revenue calculation and coherent grouping invariants."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from m5svc.config import H
from m5svc.data import PreparedDataset, ValidationReport
from m5svc.ensemble import summarize_ensemble
from m5svc.revenue import (
    ALLOWED_ENTITY_COLS,
    ALLOWED_TIME_COLS,
    GROUPING_PRESETS,
    build_bottom_revenue_frame,
    group_revenue,
)


def _make_synthetic_prepared(n_series: int = 12, end_day: int = 60) -> PreparedDataset:
    states = ["CA", "TX", "WI"]
    cats = ["FOODS", "HOBBIES", "HOUSEHOLD"]
    meta_rows = []
    for i in range(n_series):
        st = states[i % 3]
        store = f"{st}_{(i % 2) + 1}"
        cat = cats[i % 3]
        dept = f"{cat}_1"
        item = f"{dept}_{i + 1:03d}"
        meta_rows.append(
            {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": dept,
                "cat_id": cat,
                "store_id": store,
                "state_id": st,
            }
        )
    meta = pd.DataFrame(meta_rows)

    total_days = end_day + H
    dates = pd.date_range("2016-01-01", periods=total_days, freq="D")
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [11601 + (d // 7) for d in range(total_days)],
            "weekday": dates.day_name(),
            "wday": ((dates.dayofweek + 2) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{d + 1}" for d in range(total_days)],
            "event_name_1": [
                "SuperBowl" if d == end_day + 2 else None for d in range(total_days)
            ],
            "event_type_1": [
                "Sporting" if d == end_day + 2 else None for d in range(total_days)
            ],
            "event_name_2": [None] * total_days,
            "event_type_2": [None] * total_days,
            "snap_CA": [1 if d % 3 == 0 else 0 for d in range(total_days)],
            "snap_TX": [1 if d % 4 == 0 else 0 for d in range(total_days)],
            "snap_WI": [1 if d % 5 == 0 else 0 for d in range(total_days)],
        }
    )

    rng = np.random.default_rng(42)
    sales_mat = rng.integers(0, 10, size=(n_series, end_day)).astype(np.float32)
    price_fill = rng.uniform(1.0, 8.0, size=(n_series, total_days)).astype(np.float32)
    # Leave one series unpriced (price=0) to verify zero-price revenue = 0
    price_fill[-1, :] = 0.0

    snap_state = np.stack(
        [calendar[f"snap_{s}"].to_numpy(dtype=np.float32) for s in states]
    )
    state_idx = meta["state_id"].map({s: i for i, s in enumerate(states)}).to_numpy()
    event = calendar["event_name_1"].notna().to_numpy(dtype=np.float32)

    return PreparedDataset(
        meta=meta,
        sales_mat=sales_mat,
        price_fill=price_fill,
        snap_state=snap_state,
        state_idx=state_idx,
        event=event,
        calendar=calendar,
        end_day=end_day,
        history_days=None,
        report=ValidationReport(valid=True, n_series=n_series, last_day=end_day, end_day=end_day),
    )


def test_grouping_sums_equal_total_for_all_presets_and_random_combos() -> None:
    prepared = _make_synthetic_prepared(n_series=15, end_day=60)
    levels = [0.1, 0.5, 0.9]
    rng = np.random.default_rng(7)
    qb = np.sort(rng.uniform(0.5, 5.0, size=(15, H, len(levels))), axis=-1).astype(np.float32)
    ens_res = summarize_ensemble(qb, levels)
    bottom_df = build_bottom_revenue_frame(prepared, ens_res)

    expected_total = float(bottom_df["revenue_mean"].sum())
    assert expected_total > 0.0
    # Unpriced series must contribute 0 revenue
    assert float(bottom_df.loc[bottom_df["id"] == prepared.meta["id"].iloc[-1], "revenue_mean"].sum()) == 0.0

    for preset in GROUPING_PRESETS:
        grouped, summary = group_revenue(
            bottom_df,
            group_by=preset["group_by"],
            time_grain=preset["time"],
            top=None,
        )
        assert np.isclose(summary["total_revenue"], expected_total, rtol=1e-6, atol=1e-5)
        assert np.isclose(float(grouped["revenue_mean"].sum()), expected_total, rtol=1e-6, atol=1e-5)
        assert summary["has_intervals"] is False
        assert "revenue_p10" not in grouped.columns

    all_cols = ALLOWED_ENTITY_COLS + ALLOWED_TIME_COLS
    py_rng = random.Random(42)
    for grain in ("none", "day", "week", "month"):
        for _ in range(10):
            cols = py_rng.sample(all_cols, k=py_rng.randint(1, 3))
            grouped, summary = group_revenue(
                bottom_df, group_by=cols, time_grain=grain, top=None
            )
            assert np.isclose(
                float(grouped["revenue_mean"].sum()), expected_total, rtol=1e-6, atol=1e-5
            )


def test_intervals_only_for_single_series_day_rows() -> None:
    prepared = _make_synthetic_prepared(n_series=6, end_day=40)
    levels = [0.1, 0.5, 0.9]
    rng = np.random.default_rng(9)
    qb = np.sort(rng.uniform(1.0, 6.0, size=(6, H, len(levels))), axis=-1).astype(np.float32)
    ens_res = summarize_ensemble(qb, levels)
    bottom_df = build_bottom_revenue_frame(prepared, ens_res)

    # Single series x day -> has intervals
    single_df, single_sum = group_revenue(bottom_df, group_by=["id"], time_grain="day", top=None)
    assert single_sum["has_intervals"] is True
    assert "revenue_p10" in single_df.columns
    assert "revenue_p90" in single_df.columns
    assert np.allclose(single_df["revenue_p10"], single_df["units_q10"] * single_df["price"])
    assert np.allclose(single_df["revenue_p90"], single_df["units_q90"] * single_df["price"])

    # Aggregated across days (id, time=none) -> no intervals
    agg_days, agg_sum = group_revenue(bottom_df, group_by=["id"], time_grain="none", top=None)
    assert agg_sum["has_intervals"] is False
    assert "revenue_p10" not in agg_days.columns

    # Aggregated across series (state_id, time=day) -> no intervals
    agg_grp, grp_sum = group_revenue(bottom_df, group_by=["state_id"], time_grain="day", top=None)
    assert grp_sum["has_intervals"] is False
    assert "revenue_p10" not in agg_grp.columns
