"""Central configuration, paths, and thresholds for the M5 revenue forecast service."""

from __future__ import annotations

import os
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent.parent

# Runtime weights live in ./models_slim (restored separately; see MODELS.md).
# Dev/training scripts point MODELS_ROOT at the training output folder instead.
MODELS_ROOT = Path(
    os.environ.get(
        "MODELS_ROOT",
        str(SERVICE_ROOT / "models_slim"),
    )
)
if "HF_HOME" not in os.environ and MODELS_ROOT.exists():
    os.environ.setdefault("HF_HOME", str(MODELS_ROOT / ".hf_cache"))

M5_DIR = Path(
    os.environ.get(
        "M5_DIR",
        r"E:\DEPI\M5_forecast_competition",
    )
)

ENSEMBLE_JSON_PATH = Path(
    os.environ.get("ENSEMBLE_PATH", str(SERVICE_ROOT / "ensemble.json"))
)
SELECTION_REPORT_PATH = SERVICE_ROOT / "selection_report.md"
JOBS_DIR = Path(os.environ.get("JOBS_DIR", str(SERVICE_ROOT / "data" / "jobs")))
WEB_DIR = SERVICE_ROOT / "web"

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "amazon/chronos-2")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
MLFLOW_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "m5-chronos2-ensemble")
MLFLOW_MODEL_ALIAS = os.environ.get("MLFLOW_MODEL_ALIAS", "champion")

# Core forecasting constants (from __notebook_source__.ipynb)
SEED = 42
H = 28
LAST_OBS = 1941
WINDOWS = {"val": 1885, "test": 1913}
TRAIN_END = WINDOWS["val"]
COV_NAMES = ["sell_price", "snap", "event"]
EVAL_Q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
STATES = ["CA", "TX", "WI"]

# Ensemble selection thresholds
MIN_WRMSSE_IMPROVEMENT = 0.0025  # 0.25% relative improvement required to accept member
MAX_WSPL_DEGRADATION = 0.0025    # 0.25% relative WSPL degradation tolerance
MAX_ENSEMBLE_K = 5
MAX_BIAS_PCT = 5.0

# Validation, upload, and serving limits
MAX_UPLOAD_ROWS = int(os.environ.get("MAX_UPLOAD_ROWS", "35000"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(200 * 1024 * 1024)))
MIN_HISTORY_DAYS = 28
SHORT_HISTORY_WARN_DAYS = 180
DEFAULT_HISTORY_DAYS = 730
JOB_TTL_HOURS = 24
INFERENCE_BATCH_SIZE = int(os.environ.get("INFERENCE_BATCH_SIZE", "256"))
SAMPLE_SERIES_COUNT = 200


def resolve_m5_file(filename: str) -> Path:
    """Locate an M5 CSV file under M5_DIR, falling back to MODELS_ROOT/data/csv."""
    search_roots = [M5_DIR, MODELS_ROOT / "data" / "csv", MODELS_ROOT]
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
        hits = sorted(root.rglob(filename))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"{filename} not found under M5_DIR={M5_DIR} or MODELS_ROOT={MODELS_ROOT}"
    )
