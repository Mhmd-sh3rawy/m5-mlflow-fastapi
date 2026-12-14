"""Tests for notebook-ported metrics and quantile-averaging ensemble invariants."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from m5svc.config import H, MODELS_ROOT, WINDOWS, resolve_m5_file
from m5svc.data import META_COLS, build_price_matrix, load_bundled_calendar, load_bundled_prices
from m5svc.ensemble import average_quantiles
from m5svc.metrics import (
    build_hierarchy,
    prepare_window,
    qmean,
    quantile_dict,
    wrmsse_table,
    wspl_bottom,
)


def test_ensemble_quantile_invariants() -> None:
    rng = np.random.default_rng(42)
    levels = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    q1 = np.sort(rng.uniform(0.0, 10.0, size=(25, 28, len(levels))), axis=-1).astype(np.float32)
    q2 = np.sort(rng.uniform(0.0, 10.0, size=(25, 28, len(levels))), axis=-1).astype(np.float32)
    q3 = np.sort(rng.uniform(0.0, 10.0, size=(25, 28, len(levels))), axis=-1).astype(np.float32)

    q_ens = average_quantiles([q1, q2, q3])
    assert q_ens.shape == q1.shape
    # Quantiles stay non-decreasing and non-negative
    assert np.all(q_ens >= 0.0)
    assert np.all(np.diff(q_ens, axis=-1) >= -1e-7)

    # Linearity of qmean: qmean(mean Q) == mean(qmean Q)
    lhs = qmean(q_ens, levels)
    rhs = (qmean(q1, levels) + qmean(q2, levels) + qmean(q3, levels)) / 3.0
    assert np.allclose(lhs, rhs, rtol=1e-5, atol=1e-5)

    # k = 1 reproduces the member exactly
    q_single = average_quantiles([q1])
    assert np.allclose(q_single, q1, atol=1e-6)


def test_metrics_reproduce_results_csv() -> None:
    results_path = MODELS_ROOT / "results.csv"
    npz_path = MODELS_ROOT / "ft_val_full_lr5e-6_s1000.npz"
    if not results_path.is_file() or not npz_path.is_file():
        pytest.skip("M5 validation artifacts not present on disk")

    res = pd.read_csv(results_path)
    row = res[(res["model"] == "full_lr5e-6_s1000") & (res["window"] == "val")].iloc[0]

    cfg_path = MODELS_ROOT / "ft" / "full_lr5e-6_s1000" / "finetuned-ckpt" / "config.json"
    levels = json.loads(cfg_path.read_text(encoding="utf-8"))["chronos_config"]["quantiles"]

    val_end = WINDOWS["val"]
    sales = pd.read_csv(
        resolve_m5_file("sales_train_evaluation.csv"),
        dtype={c: "string" for c in META_COLS},
        low_memory=False,
    )
    meta = sales[META_COLS].reset_index(drop=True)
    sales_mat = sales[[f"d_{i}" for i in range(1, val_end + H + 1)]].to_numpy(dtype=np.float32)
    cal = load_bundled_calendar()
    prices = load_bundled_prices()
    p_fill = build_price_matrix(meta, cal, prices)
    hier = build_hierarchy(meta)
    ev = prepare_window(sales_mat, p_fill, hier, end_day=val_end, horizon=H)

    qb = np.load(npz_path)["Qb"]
    point = qmean(qb, levels)
    tab = wrmsse_table(ev, hier, {"m": (point, None)})
    wrmsse_bu = float(tab.loc["WRMSSE (mean of 12)", "m"])
    wspl = float(wspl_bottom(ev, quantile_dict(qb, levels)))

    assert abs(wrmsse_bu - float(row["wrmsse_qmean_bu"])) < 1e-4
    assert abs(wspl - float(row["wspl"])) < 1e-4
