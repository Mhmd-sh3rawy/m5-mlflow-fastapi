"""Tests for length-grouped Chronos-2 batching (no cross-series padding)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from m5svc import inference


class _FakePipe:
    """Records batch shapes and returns each series' marker value as its forecast."""

    def __init__(self) -> None:
        self.quantiles = [0.1, 0.5, 0.9]
        self.calls: list[list[int]] = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size, context_length, cross_learning):
        lengths = [len(x["target"]) for x in inputs]
        self.calls.append(lengths)
        assert len(set(lengths)) == 1, f"mixed lengths in one call: {lengths}"
        out = []
        for x in inputs:
            marker = float(x["target"][-1])
            out.append(torch.full((1, prediction_length, len(quantile_levels)), marker))
        return out, None


def test_predict_quantiles_groups_by_length(monkeypatch) -> None:
    lengths = [300, 100, 300, 250, 100, 300]
    inputs = [{"target": np.array([0.0, float(i + 1)])} for i in range(len(lengths))]
    for inp, ln in zip(inputs, lengths):
        inp["target"] = np.zeros(ln, dtype=np.float32)
        inp["target"][-1] = float(ln)  # marker = length
    active = [2, 5, 7, 9, 11, 13]

    monkeypatch.setattr(inference, "build_bottom_inputs", lambda prepared, mode="predict": (inputs, active))

    prepared = SimpleNamespace(meta=list(range(20)), end_day=1000, history_days=None)
    pipe = _FakePipe()
    qb, levels, eff_ctx = inference.predict_quantiles_bottom(pipe, prepared, member_ctx=512, batch_size=2)

    # Every call must contain only equal-length series.
    assert sorted(calls for calls in pipe.calls) == sorted([[100, 100], [250], [300, 300], [300]])
    assert eff_ctx == 512

    # Outputs must be written back to the original active row indices in order.
    for j, row in enumerate(active):
        assert np.allclose(qb[row], lengths[j])
    # Non-active rows stay zero.
    assert np.all(qb[0] == 0.0) and np.all(qb[1] == 0.0)
