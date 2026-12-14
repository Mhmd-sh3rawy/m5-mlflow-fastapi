"""WRMSSE, WSPL, and quantile helpers ported faithfully from __notebook_source__.ipynb."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from m5svc.config import EVAL_Q, H

BOTTOM = "12 item x store"

LEVELS: dict[str, list[str] | str | None] = {
    "1 total": None,
    "2 state": ["state_id"],
    "3 store": ["store_id"],
    "4 cat": ["cat_id"],
    "5 dept": ["dept_id"],
    "6 state x cat": ["state_id", "cat_id"],
    "7 state x dept": ["state_id", "dept_id"],
    "8 store x cat": ["store_id", "cat_id"],
    "9 store x dept": ["store_id", "dept_id"],
    "10 item": ["item_id"],
    "11 item x state": ["item_id", "state_id"],
    BOTTOM: "bottom",
}


def make_level(meta: pd.DataFrame, keys: list[str] | str | None) -> dict[str, Any]:
    """Build sparse aggregation matrix A and group metadata for one hierarchy level."""
    n_series = len(meta)
    ids = meta["id"].to_numpy()
    if keys is None:
        g = np.zeros(n_series, dtype=int)
        names = ["Total"]
    elif keys == "bottom":
        return {"A": None, "n": n_series, "names": list(ids)}
    else:
        grp = meta.groupby(keys, sort=True)
        g = grp.ngroup().to_numpy()
        names = [
            "|".join(map(str, k if isinstance(k, tuple) else (k,)))
            for k in grp.size().index
        ]
    n_groups = int(g.max()) + 1
    a_mat = sparse.csr_matrix(
        (np.ones(n_series), (g, np.arange(n_series))), shape=(n_groups, n_series)
    )
    return {"A": a_mat, "n": n_groups, "names": names}


def build_hierarchy(meta: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Build all 12 M5 hierarchy levels from bottom-level metadata."""
    return {lvl: make_level(meta, keys) for lvl, keys in LEVELS.items()}


def agg(a_mat: sparse.csr_matrix | None, mat: np.ndarray) -> np.ndarray:
    """Aggregate bottom-level matrix using sparse hierarchy matrix A."""
    return np.asarray(mat) if a_mat is None else np.asarray(a_mat @ mat)


def scales(history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean squared / mean absolute one-step naive difference, leading zeros trimmed."""
    hm = np.asarray(history, dtype=np.float32)
    first = (hm > 0).argmax(1)
    diff = np.diff(hm, axis=1)
    valid = np.arange(diff.shape[1])[None, :] >= first[:, None]
    n_valid = valid.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = (np.square(diff) * valid).sum(1, dtype=np.float64) / n_valid
        s1 = (np.abs(diff) * valid).sum(1, dtype=np.float64) / n_valid
    return np.where(s2 > 0, s2, np.nan), np.where(s1 > 0, s1, np.nan)


def wmean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean ignoring non-finite values and non-positive weights."""
    ok = np.isfinite(values) & (weights > 0)
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum())


def qweights(levels: list[float] | np.ndarray) -> np.ndarray:
    """Trapezoid probability mass of each quantile level (same scheme Chronos uses)."""
    b = np.concatenate([[0.0], np.asarray(levels, dtype=np.float64), [1.0]])
    m = (b[2:] - b[:-2]) / 2.0
    return m / m.sum()


def qmean(quantiles: np.ndarray, levels: list[float] | np.ndarray) -> np.ndarray:
    """Approximate mean forecast from quantile forecasts of shape (..., n_levels)."""
    return np.maximum(
        np.tensordot(quantiles, qweights(levels), axes=([-1], [0])), 0.0
    )


def qidx(levels: list[float] | np.ndarray, q: float) -> int:
    """Locate exact index of quantile q in levels."""
    arr = np.asarray(levels, dtype=np.float64)
    i = int(np.argmin(np.abs(arr - q)))
    assert abs(arr[i] - q) < 1e-6, f"quantile level {q} not in model levels"
    return i


def prepare_window(
    sales_mat: np.ndarray,
    price_fill: np.ndarray,
    hier: dict[str, dict[str, Any]],
    end_day: int,
    horizon: int = H,
) -> dict[str, Any]:
    """Cache actuals, naive scales, and M5 dollar weights for each hierarchy level."""
    hh = sales_mat[:, :end_day]
    y_true = sales_mat[:, end_day : end_day + horizon]
    dollars = (
        sales_mat[:, end_day - 28 : end_day] * price_fill[:, end_day - 28 : end_day]
    ).sum(1, dtype=np.float64)
    per: dict[str, dict[str, np.ndarray]] = {}
    for lvl, spec in hier.items():
        a_mat = spec["A"]
        s2, s1 = scales(agg(a_mat, hh))
        w = agg(a_mat, dollars[:, None])[:, 0]
        per[lvl] = {
            "Y": agg(a_mat, y_true).astype(np.float64),
            "s2": s2,
            "s1": s1,
            "w": w / w.sum(),
        }
    return {
        "E": end_day,
        "Y": y_true,
        "per": per,
        "vol": sales_mat[:, end_day - 28 : end_day].mean(1),
    }


def wrmsse_table(
    ev: dict[str, Any],
    hier: dict[str, dict[str, Any]],
    methods: dict[str, tuple[np.ndarray, dict[str, np.ndarray] | None]],
) -> pd.DataFrame:
    """Compute WRMSSE per hierarchy level and overall mean across 12 levels."""
    rows: dict[str, dict[str, float]] = {}
    for lvl, spec in hier.items():
        pl = ev["per"][lvl]
        row: dict[str, float] = {}
        for label, (bottom, direct) in methods.items():
            pg = (
                direct[lvl]
                if (direct is not None and lvl in direct)
                else agg(spec["A"], bottom)
            )
            row[label] = wmean(
                np.sqrt(((pl["Y"] - pg) ** 2).mean(1) / pl["s2"]), pl["w"]
            )
        rows[lvl] = row
    tab = pd.DataFrame(rows).T
    tab.loc["WRMSSE (mean of 12)"] = tab.mean()
    return tab


def wspl_bottom(ev: dict[str, Any], qdict: dict[float, np.ndarray]) -> float:
    """Scaled pinball loss at the bottom level, dollar-weighted."""
    pl = ev["per"][BOTTOM]
    losses = []
    for q, pred in qdict.items():
        diff = ev["Y"] - pred
        losses.append(np.where(diff >= 0, q * diff, (q - 1) * diff).mean(1))
    return wmean(np.mean(losses, axis=0) / pl["s1"], pl["w"])


def quantile_dict(
    qb: np.ndarray, levels: list[float] | np.ndarray, eval_q: list[float] = EVAL_Q
) -> dict[float, np.ndarray]:
    """Extract {q: (N, H)} dictionary from bottom quantile tensor (N, H, n_levels)."""
    return {q: qb[..., qidx(levels, q)] for q in eval_q}


def bias_pct(ev: dict[str, Any], point: np.ndarray) -> float:
    """Compute percentage bias of point forecast vs actuals."""
    y_mean = float(ev["Y"].mean())
    return 100.0 * (float(point.mean()) - y_mean) / max(y_mean, 1e-9)
