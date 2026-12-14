"""Quantile-averaging ensemble logic and sequential member execution."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from m5svc.config import ENSEMBLE_JSON_PATH, INFERENCE_BATCH_SIZE
from m5svc.data import PreparedDataset
from m5svc.inference import get_device, predict_member
from m5svc.metrics import qidx, qmean


@dataclass
class EnsembleResult:
    """Outputs and telemetry from running an ensemble forecast."""

    q_ens: np.ndarray                     # (N, H, n_levels)
    units_mean: np.ndarray                # (N, H)
    units_q10: np.ndarray                 # (N, H)
    units_q50: np.ndarray                 # (N, H)
    units_q90: np.ndarray                 # (N, H)
    quantile_levels: list[float]
    member_latencies_s: dict[str, float]
    effective_contexts: dict[str, int]
    total_latency_s: float
    zero_forecast_share: float


def load_ensemble_config(path: str | Path = ENSEMBLE_JSON_PATH) -> dict[str, Any]:
    """Load ensemble.json metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Ensemble config not found at {p}. Run scripts/select_ensemble.py first."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def average_quantiles(
    member_quantiles: list[np.ndarray],
    weights: list[float] | None = None,
) -> np.ndarray:
    """Level-wise convex combination of member quantile arrays (quantile averaging)."""
    if not member_quantiles:
        raise ValueError("member_quantiles must be non-empty")
    k = len(member_quantiles)
    if weights is None:
        w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != k or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative and sum to > 0")
        w = w / w.sum()

    acc = np.zeros_like(member_quantiles[0], dtype=np.float64)
    for weight, q_arr in zip(w, member_quantiles):
        acc += weight * np.asarray(q_arr, dtype=np.float64)
    out = np.maximum(acc.astype(np.float32), 0.0)
    return np.sort(out, axis=-1)


def summarize_ensemble(
    q_ens: np.ndarray,
    levels: list[float],
    member_latencies_s: dict[str, float] | None = None,
    effective_contexts: dict[str, int] | None = None,
    total_latency_s: float = 0.0,
) -> EnsembleResult:
    """Extract q-mean point forecast and key quantiles from ensemble tensor."""
    units_mean = qmean(q_ens, levels).astype(np.float32)
    units_q10 = q_ens[..., qidx(levels, 0.1)].astype(np.float32)
    units_q50 = q_ens[..., qidx(levels, 0.5)].astype(np.float32)
    units_q90 = q_ens[..., qidx(levels, 0.9)].astype(np.float32)
    zero_share = float((units_mean.sum(axis=1) <= 1e-9).mean()) if len(units_mean) else 0.0
    return EnsembleResult(
        q_ens=q_ens,
        units_mean=units_mean,
        units_q10=units_q10,
        units_q50=units_q50,
        units_q90=units_q90,
        quantile_levels=[float(x) for x in levels],
        member_latencies_s=member_latencies_s or {},
        effective_contexts=effective_contexts or {},
        total_latency_s=float(total_latency_s),
        zero_forecast_share=zero_share,
    )


def run_ensemble(
    prepared: PreparedDataset,
    ensemble_cfg: dict[str, Any],
    device: str | None = None,
    batch_size: int = INFERENCE_BATCH_SIZE,
    progress_cb: Callable[[int, int, str, int, int], None] | None = None,
    member_loader: Callable[..., tuple[np.ndarray, list[float], int]] | None = None,
) -> EnsembleResult:
    """Run all ensemble members sequentially (load -> predict -> free) and average quantiles."""
    if member_loader is None:
        # Resolve at call time so tests/plugins can substitute the model loader.
        member_loader = predict_member
    t_start = time.perf_counter()
    members = ensemble_cfg["members"]
    if not members:
        raise ValueError("ensemble.json contains no members.")

    dev = device or get_device()
    k = len(members)
    member_arrays: list[np.ndarray] = []
    latencies: dict[str, float] = {}
    eff_contexts: dict[str, int] = {}
    levels_ref: list[float] | None = None

    for idx, member in enumerate(members, start=1):
        name = member["name"]
        ctx = int(member["ctx"])
        path = member["path"]
        t_m = time.perf_counter()

        def _batch_cb(done: int, total: int, _idx=idx, _name=name) -> None:
            if progress_cb is not None:
                progress_cb(_idx, k, _name, done, total)

        if progress_cb is not None:
            progress_cb(idx, k, name, 0, len(prepared.meta))

        qb, levels, eff_ctx = member_loader(
            member_path=path,
            member_ctx=ctx,
            prepared=prepared,
            device=dev,
            batch_size=batch_size,
            progress_cb=_batch_cb,
        )
        latencies[name] = round(time.perf_counter() - t_m, 3)
        eff_contexts[name] = int(eff_ctx)
        if levels_ref is None:
            levels_ref = levels
        elif len(levels) != len(levels_ref) or not np.allclose(levels, levels_ref):
            raise ValueError(f"Quantile levels mismatch for member {name}.")
        member_arrays.append(qb)

    assert levels_ref is not None
    raw_weights = ensemble_cfg.get("weights", "equal")
    weights = None if raw_weights == "equal" else raw_weights
    q_ens = average_quantiles(member_arrays, weights=weights)
    total_s = round(time.perf_counter() - t_start, 3)
    return summarize_ensemble(
        q_ens=q_ens,
        levels=levels_ref,
        member_latencies_s=latencies,
        effective_contexts=eff_contexts,
        total_latency_s=total_s,
    )
