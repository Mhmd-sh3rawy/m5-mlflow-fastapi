"""Tests for validation rules, CSV formats, history_days slicing, and end_day leakage."""

from __future__ import annotations

import gzip
import io
import zipfile

import numpy as np
import pandas as pd

from m5svc.config import H
from m5svc.data import (
    build_bottom_inputs,
    prepare_from_raw_files,
    read_tabular_bytes,
    validate_and_prepare,
)
from m5svc.inference import effective_context_length


def _sample_tables(n_series: int = 4, n_days: int = 420, cal_days: int = 460):
    states = ["CA", "TX", "WI"]
    rows = []
    for i in range(n_series):
        st = states[i % 3]
        store = f"{st}_1"
        item = f"FOODS_1_{i + 1:03d}"
        row = {
            "id": f"{item}_{store}_evaluation",
            "item_id": item,
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": store,
            "state_id": st,
        }
        for d in range(1, n_days + 1):
            row[f"d_{d}"] = 0 if (i == 0 and d <= 10) else ((d + i) % 5)
        rows.append(row)
    sales_df = pd.DataFrame(rows)

    dates = pd.date_range("2015-01-01", periods=cal_days, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [11501 + (d // 7) for d in range(cal_days)],
            "weekday": dates.day_name(),
            "wday": ((dates.dayofweek + 2) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{d + 1}" for d in range(cal_days)],
            "event_name_1": [None] * cal_days,
            "event_type_1": [None] * cal_days,
            "event_name_2": [None] * cal_days,
            "event_type_2": [None] * cal_days,
            "snap_CA": [0] * cal_days,
            "snap_TX": [0] * cal_days,
            "snap_WI": [0] * cal_days,
        }
    )

    price_rows = []
    weeks = sorted(cal_df["wm_yr_wk"].unique())
    for r in rows:
        for w in weeks:
            price_rows.append(
                {
                    "store_id": r["store_id"],
                    "item_id": r["item_id"],
                    "wm_yr_wk": w,
                    "sell_price": 2.50,
                }
            )
    prices_df = pd.DataFrame(price_rows)
    return sales_df, cal_df, prices_df


def test_history_days_limits_length_and_effective_context() -> None:
    sales_df, cal_df, prices_df = _sample_tables(n_series=4, n_days=420, cal_days=460)
    prep_365 = prepare_from_raw_files(
        sales_df, cal_df, prices_df, history_days=365, end_day=420
    )
    inputs_365, _ = build_bottom_inputs(prep_365, mode="predict")
    assert all(len(item["target"]) <= 365 for item in inputs_365)
    assert all(
        len(item["past_covariates"]["sell_price"]) == len(item["target"])
        for item in inputs_365
    )
    assert all(
        len(item["future_covariates"]["sell_price"]) == H for item in inputs_365
    )
    # Effective context for ctx-730 member given history_days=365 must be 365
    assert effective_context_length(730, prep_365.end_day, prep_365.history_days) == 365

    prep_all = prepare_from_raw_files(
        sales_df, cal_df, prices_df, history_days=None, end_day=420
    )
    inputs_all, _ = build_bottom_inputs(prep_all, mode="predict")
    # Series 0 had 10 leading zeros so full history trims to 410; others have 420
    assert len(inputs_all[0]["target"]) == 410
    assert len(inputs_all[1]["target"]) == 420


def test_end_day_ignores_future_sales_no_leakage() -> None:
    sales_df, cal_df, prices_df = _sample_tables(n_series=4, n_days=420, cal_days=460)
    cutoff = 380
    prep_ref = prepare_from_raw_files(
        sales_df, cal_df, prices_df, history_days=None, end_day=cutoff
    )
    in_ref, idx_ref = build_bottom_inputs(prep_ref, mode="predict")

    mutated = sales_df.copy()
    rng = np.random.default_rng(123)
    for d in range(cutoff + 1, 421):
        mutated[f"d_{d}"] = rng.integers(50, 999, size=len(mutated))

    prep_mut = prepare_from_raw_files(
        mutated, cal_df, prices_df, history_days=None, end_day=cutoff
    )
    in_mut, idx_mut = build_bottom_inputs(prep_mut, mode="predict")

    assert idx_ref == idx_mut
    for a, b in zip(in_ref, in_mut):
        assert np.array_equal(a["target"], b["target"])
        for k in a["past_covariates"]:
            assert np.array_equal(a["past_covariates"][k], b["past_covariates"][k])
            assert np.array_equal(a["future_covariates"][k], b["future_covariates"][k])


def test_validation_rules_and_error_messages() -> None:
    sales_df, cal_df, prices_df = _sample_tables(n_series=3, n_days=60, cal_days=100)

    # Gap in d_ columns (missing d_30)
    bad_gap = sales_df.drop(columns=["d_30"])
    rep, _ = validate_and_prepare(bad_gap, cal_df, prices_df)
    assert not rep.valid
    assert any("d_30" in e and "missing between" in e for e in rep.errors)

    # Date headers rejected
    bad_dates = sales_df.rename(columns={"d_1": "2015-01-01"})
    rep, _ = validate_and_prepare(bad_dates, cal_df, prices_df)
    assert not rep.valid
    assert any("Dates as column headers" in e for e in rep.errors)

    # Negative values rejected
    bad_neg = sales_df.copy()
    bad_neg.loc[0, "d_5"] = -2
    rep, _ = validate_and_prepare(bad_neg, cal_df, prices_df)
    assert not rep.valid
    assert any("Negative sales values" in e for e in rep.errors)

    # Non-numeric values rejected
    bad_txt = sales_df.copy()
    bad_txt["d_5"] = bad_txt["d_5"].astype(object)
    bad_txt.loc[0, "d_5"] = "abc"
    rep, _ = validate_and_prepare(bad_txt, cal_df, prices_df)
    assert not rep.valid
    assert any("Non-numeric" in e for e in rep.errors)

    # Duplicate ids rejected
    bad_dup = pd.concat([sales_df, sales_df.iloc[[0]]], ignore_index=True)
    rep, _ = validate_and_prepare(bad_dup, cal_df, prices_df)
    assert not rep.valid
    assert any("duplicate" in e.lower() for e in rep.errors)

    # Calendar too short
    short_cal = cal_df.iloc[:70].copy()
    rep, _ = validate_and_prepare(sales_df, short_cal, prices_df)
    assert not rep.valid
    assert any("Calendar ends on" in e and "d_88" in e for e in rep.errors)

    # Missing hierarchy cols derived from id cleanly
    id_only = sales_df.drop(columns=["item_id", "dept_id", "cat_id", "store_id", "state_id"])
    rep, prep = validate_and_prepare(id_only, cal_df, prices_df)
    assert rep.valid and prep is not None
    assert list(prep.meta["state_id"]) == ["CA", "TX", "WI"]

    # history_days < 28 rejected
    rep, _ = validate_and_prepare(sales_df, cal_df, prices_df, history_days=20)
    assert not rep.valid

    # history_days < 180 produces warning but valid=True
    rep, _ = validate_and_prepare(sales_df, cal_df, prices_df, history_days=90)
    assert rep.valid
    assert any("Shorter history" in w for w in rep.warnings)

    # Fewer than 28 days in file rejected
    tiny_sales = sales_df[["id"] + [f"d_{i}" for i in range(1, 21)]]
    rep, _ = validate_and_prepare(tiny_sales, cal_df, prices_df)
    assert not rep.valid
    assert any("Minimum history is 28" in e for e in rep.errors)


def test_csv_bom_semicolon_gzip_and_zip_loading() -> None:
    sales_df, _, _ = _sample_tables(n_series=2, n_days=30, cal_days=70)
    csv_semi_bom = ("\ufeff" + sales_df.to_csv(index=False, sep=";", lineterminator="\r\n")).encode("utf-8")
    parsed = read_tabular_bytes(csv_semi_bom, filename="sales.csv")
    assert list(parsed.columns) == list(sales_df.columns)
    assert len(parsed) == 2

    gz_bytes = gzip.compress(sales_df.to_csv(index=False).encode("utf-8"))
    parsed_gz = read_tabular_bytes(gz_bytes, filename="sales.csv.gz")
    assert len(parsed_gz) == 2

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("inner.csv", sales_df.to_csv(index=False))
    parsed_zip = read_tabular_bytes(buf.getvalue(), filename="sales.zip")
    assert len(parsed_zip) == 2
