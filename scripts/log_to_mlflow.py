"""Log M5 candidates, ensemble run, pyfunc model, and champion alias to MLflow."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from m5svc.config import (
    BASE_MODEL_ID,
    ENSEMBLE_JSON_PATH,
    MLFLOW_MODEL_ALIAS,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_ROOT,
    SELECTION_REPORT_PATH,
)
from m5svc.data import META_COLS, load_bundled_sales
from m5svc.ensemble import load_ensemble_config
from m5svc.inference import resolve_checkpoint_path
from m5svc.mlflow_model import M5EnsembleModel


def _pip_requirements() -> list[str]:
    req_file = SERVICE_ROOT / "requirements.txt"
    if req_file.is_file():
        lines = [
            ln.strip()
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("--")
        ]
        if lines:
            return lines
    return [
        "chronos-forecasting>=2.0",
        "peft",
        "torch",
        "transformers",
        "mlflow",
        "pandas",
        "numpy",
        "scipy",
        "pyarrow",
    ]


def _make_input_example(n_rows: int = 5, n_days: int = 60) -> pd.DataFrame:
    sales = load_bundled_sales(nrows=n_rows)
    day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    return sales[META_COLS + day_cols].copy()


def log_candidates_experiment(models_root: Path = MODELS_ROOT) -> int:
    """Log each fine-tuned candidate row from results.csv into experiment m5-candidates."""
    import mlflow

    results_path = models_root / "results.csv"
    if not results_path.is_file():
        results_path = SERVICE_ROOT / "results.csv"
    if not results_path.is_file():
        print(f"[mlflow] no results.csv under {models_root}; skipping candidate runs")
        return 0
    df = pd.read_csv(results_path)
    ft = df[(df["phase"] == "4-finetune") & (df["window"] == "val")].copy()

    mlflow.set_experiment("m5-candidates")
    count = 0
    for _, row in ft.iterrows():
        name = str(row["model"])
        cfg = json.loads(str(row["config"])) if pd.notna(row["config"]) else {}
        with mlflow.start_run(run_name=name):
            params = {k: str(v) for k, v in cfg.items()}
            params["status"] = str(row.get("status", ""))
            params["phase"] = str(row.get("phase", ""))
            params["window"] = str(row.get("window", ""))
            mlflow.log_params(params)

            metric_cols = [
                "wrmsse",
                "wspl",
                "wrmsse_median_bu",
                "wrmsse_qmean_bu",
                "wrmsse_qmean_direct",
                "train_s",
                "batch_used",
                "bias_pct",
                "best_eval_loss",
                "best_step",
                "last_train_loss",
            ]
            metrics: dict[str, float] = {}
            for col in metric_cols:
                val = row.get(col)
                if pd.notna(val) and np.isfinite(float(val)):
                    metrics[col] = float(val)
            if metrics:
                mlflow.log_metrics(metrics)
        count += 1
    return count


def log_ensemble_and_register(
    models_root: Path = MODELS_ROOT,
    ensemble_json: Path = ENSEMBLE_JSON_PATH,
    selection_report: Path = SELECTION_REPORT_PATH,
    registered_name: str = MLFLOW_MODEL_NAME,
    alias: str = MLFLOW_MODEL_ALIAS,
    skip_candidate_runs: bool = False,
) -> tuple[str, str]:
    """Log ensemble run + pyfunc model, register model, and assign champion alias."""
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    if not skip_candidate_runs:
        log_candidates_experiment(models_root=models_root)

    ensemble_cfg = load_ensemble_config(ensemble_json)
    test_metrics_path = SERVICE_ROOT / "test_metrics.json"
    test_metrics: dict[str, Any] = {}
    if test_metrics_path.is_file():
        test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))

    # Build member val_wrmsse lookup from results.csv (weights folder first, then repo root)
    results_csv = models_root / "results.csv"
    if not results_csv.is_file():
        results_csv = SERVICE_ROOT / "results.csv"
    if results_csv.is_file():
        res_df = pd.read_csv(results_csv)
        res_by_name = {
            str(r["model"]): r
            for _, r in res_df[res_df["phase"] == "4-finetune"].iterrows()
        }
    else:
        res_by_name = {}

    artifacts: dict[str, str] = {"ensemble": str(ensemble_json)}
    for member in ensemble_cfg["members"]:
        ckpt = resolve_checkpoint_path(member["path"])
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for {member['name']}: {ckpt}")
        artifacts[member["name"]] = str(ckpt)

    input_example = _make_input_example(n_rows=5, n_days=60)
    # Build signature from expected output schema (avoid downloading base model if offline)
    from m5svc.revenue import BOTTOM_FRAME_COLUMNS

    sample_out = pd.DataFrame(
        {
            col: (
                pd.Series(["x"], dtype="string")
                if col in ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "date", "weekday", "event_name_1", "event_type_1")
                else (
                    pd.Series([1], dtype="int64")
                    if col in ("wm_yr_wk", "month", "year", "snap")
                    else pd.Series([0.0], dtype="float64")
                )
            )
            for col in BOTTOM_FRAME_COLUMNS
        }
    )
    signature = infer_signature(
        input_example,
        sample_out,
        params={
            "calendar_path": "",
            "prices_path": "",
            "history_days": 730,
            "return": "revenue",
        },
    )

    mlflow.set_experiment("m5-ensemble")
    with mlflow.start_run(run_name=f"ensemble-k{len(ensemble_cfg['members'])}") as run:
        params: dict[str, Any] = {
            "members": ",".join(m["name"] for m in ensemble_cfg["members"]),
            "k": len(ensemble_cfg["members"]),
            "weights": str(ensemble_cfg.get("weights", "equal")),
            "selection_thresholds": json.dumps(ensemble_cfg.get("selection_thresholds", {})),
            "base_model_id": BASE_MODEL_ID,
        }
        for m in ensemble_cfg["members"]:
            params[f"ctx.{m['name']}"] = int(m["ctx"])
        mlflow.log_params(params)

        metrics: dict[str, float] = {
            "val_wrmsse": float(ensemble_cfg["val_wrmsse"]),
            "val_wspl": float(ensemble_cfg["val_wspl"]),
        }
        if "ensemble_test_wrmsse" in test_metrics:
            metrics["test_wrmsse"] = float(test_metrics["ensemble_test_wrmsse"])
        if "ensemble_test_wspl" in test_metrics:
            metrics["test_wspl"] = float(test_metrics["ensemble_test_wspl"])
        for m in ensemble_cfg["members"]:
            row = res_by_name.get(m["name"])
            if row is not None and pd.notna(row.get("wrmsse_qmean_bu")):
                metrics[f"member.{m['name']}.val_wrmsse"] = float(row["wrmsse_qmean_bu"])
            if row is not None and pd.notna(row.get("wspl")):
                metrics[f"member.{m['name']}.val_wspl"] = float(row["wspl"])
        mlflow.log_metrics(metrics)

        if results_csv.is_file():
            mlflow.log_artifact(str(results_csv))
        if ensemble_json.is_file():
            mlflow.log_artifact(str(ensemble_json))
        if selection_report.is_file():
            mlflow.log_artifact(str(selection_report))
        if test_metrics_path.is_file():
            mlflow.log_artifact(str(test_metrics_path))

        log_sig = inspect.signature(mlflow.pyfunc.log_model)
        log_kwargs: dict[str, Any] = {
            "python_model": M5EnsembleModel(),
            "artifacts": artifacts,
            "code_paths": [str(SERVICE_ROOT / "m5svc")],
            "pip_requirements": _pip_requirements(),
            "signature": signature,
            "input_example": input_example,
            "registered_model_name": registered_name,
        }
        if "name" in log_sig.parameters:
            log_kwargs["name"] = "model"
        else:
            log_kwargs["artifact_path"] = "model"

        model_info = mlflow.pyfunc.log_model(**log_kwargs)

        client = MlflowClient()
        version = str(model_info.registered_model_version)
        client.set_registered_model_alias(registered_name, alias, version)
        return run.info.run_id, version


def main() -> None:
    parser = argparse.ArgumentParser(description="Log ensemble and candidates to MLflow.")
    parser.add_argument("--tracking-uri", type=str, default=MLFLOW_TRACKING_URI)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--ensemble-json", type=Path, default=ENSEMBLE_JSON_PATH)
    parser.add_argument("--selection-report", type=Path, default=SELECTION_REPORT_PATH)
    parser.add_argument("--registered-name", type=str, default=MLFLOW_MODEL_NAME)
    parser.add_argument("--alias", type=str, default=MLFLOW_MODEL_ALIAS)
    parser.add_argument("--skip-candidates", action="store_true")
    args = parser.parse_args()

    if args.tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(args.tracking_uri)

    run_id, version = log_ensemble_and_register(
        models_root=args.models_root,
        ensemble_json=args.ensemble_json,
        selection_report=args.selection_report,
        registered_name=args.registered_name,
        alias=args.alias,
        skip_candidate_runs=args.skip_candidates,
    )
    print(
        f"Logged run {run_id}; registered {args.registered_name} v{version} "
        f"with alias @{args.alias}"
    )


if __name__ == "__main__":
    main()
