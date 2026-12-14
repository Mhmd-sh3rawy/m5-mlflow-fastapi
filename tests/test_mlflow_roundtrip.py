"""MLflow roundtrip test: log, register, load back, and compare vs direct inference."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

import m5svc.ensemble as ens_mod
from m5svc.config import H
from m5svc.data import META_COLS, prepare_from_raw_files
from m5svc.ensemble import run_ensemble
from m5svc.mlflow_model import M5EnsembleModel
from m5svc.revenue import build_bottom_revenue_frame


def test_mlflow_log_register_load_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create temporary checkpoint artifact directory and ensemble.json
    ckpt_dir = tmp_path / "dummy_ckpt"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text('{"model_type":"t5"}', encoding="utf-8")

    ens_cfg = {
        "members": [{"name": "m1", "ctx": 128, "path": str(ckpt_dir)}],
        "weights": "equal",
        "quantile_levels": [0.1, 0.5, 0.9],
        "val_wrmsse": 0.54,
        "val_wspl": 0.40,
    }
    ens_json = tmp_path / "ensemble.json"
    ens_json.write_text(json.dumps(ens_cfg), encoding="utf-8")

    # Deterministic predictor stub so MLflow packaging roundtrip matches direct call
    def _stub_predict_member(
        member_path,
        member_ctx,
        prepared,
        device=None,
        batch_size=256,
        progress_cb=None,
    ):
        n = len(prepared.meta)
        levels = [0.1, 0.5, 0.9]
        last_vals = prepared.sales_mat[:, -1:]
        q = np.stack(
            [
                np.repeat(last_vals * 0.8, H, axis=1),
                np.repeat(last_vals * 1.0, H, axis=1),
                np.repeat(last_vals * 1.2, H, axis=1),
            ],
            axis=-1,
        ).astype(np.float32)
        return q, levels, min(int(member_ctx), prepared.end_day)

    monkeypatch.setattr(ens_mod, "predict_member", _stub_predict_member)

    # Sample input (3 rows, 40 days)
    rows = []
    for i, (st, cat) in enumerate([("CA", "FOODS"), ("TX", "HOBBIES"), ("WI", "HOUSEHOLD")]):
        r = {
            "id": f"{cat}_1_{i + 1:03d}_{st}_1_evaluation",
            "item_id": f"{cat}_1_{i + 1:03d}",
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": f"{st}_1",
            "state_id": st,
        }
        for d in range(1, 41):
            r[f"d_{d}"] = float((d + i) % 7 + 1)
        rows.append(r)
    sales_df = pd.DataFrame(rows)
    for c in META_COLS:
        sales_df[c] = sales_df[c].astype("string")

    # Direct inference reference
    prepared = prepare_from_raw_files(sales_df, history_days=30)
    direct_res = run_ensemble(prepared, ens_cfg, member_loader=_stub_predict_member)
    direct_df = build_bottom_revenue_frame(prepared, direct_res)

    # Log and register in a temporary MLflow SQLite + artifact store
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = (tmp_path / "mlartifacts").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    exp_name = "test-m5-roundtrip"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_root)
    mlflow.set_experiment(exp_name)

    sig = infer_signature(
        sales_df,
        direct_df,
        params={"history_days": 30, "return": "revenue"},
    )
    reg_name = "test-m5-ensemble"

    with mlflow.start_run():
        log_sig = inspect.signature(mlflow.pyfunc.log_model)
        kw = {
            "python_model": M5EnsembleModel(),
            "artifacts": {"ensemble": str(ens_json), "m1": str(ckpt_dir)},
            "pip_requirements": ["mlflow", "pandas", "numpy", "pyarrow"],
            "signature": sig,
            "input_example": sales_df,
            "registered_model_name": reg_name,
        }
        if "name" in log_sig.parameters:
            kw["name"] = "model"
        else:
            kw["artifact_path"] = "model"
        info = mlflow.pyfunc.log_model(**kw)

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        reg_name, "champion", str(info.registered_model_version)
    )

    loaded = mlflow.pyfunc.load_model(f"models:/{reg_name}@champion")
    # Ensure unwrapped ensemble uses our stub inside this test process
    unwrapped = loaded.unwrap_python_model()
    assert unwrapped.ensemble_cfg["members"][0]["name"] == "m1"

    mlflow_df = loaded.predict(sales_df, params={"history_days": 30, "return": "revenue"})
    pd.testing.assert_frame_equal(
        mlflow_df.reset_index(drop=True),
        direct_df.reset_index(drop=True),
        check_exact=False,
        atol=1e-5,
    )
