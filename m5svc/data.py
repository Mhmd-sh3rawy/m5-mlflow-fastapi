"""Data loading, CSV/JSON validation, and notebook-faithful covariate preprocessing."""

from __future__ import annotations

import csv
import gzip
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m5svc.config import (
    COV_NAMES,
    H,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_ROWS,
    MIN_HISTORY_DAYS,
    SHORT_HISTORY_WARN_DAYS,
    STATES,
    resolve_m5_file,
)

META_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
REQUIRED_CALENDAR_COLS = [
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
REQUIRED_PRICE_COLS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]

_DAY_COL_RE = re.compile(r"^d_(\d+)$")
_DATE_LIKE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")
_M5_ID_RE = re.compile(
    r"^(?P<item_id>(?P<cat>[A-Za-z0-9]+)_(?P<dept_num>\d+)_(?P<item_num>\d+))_"
    r"(?P<store_id>(?P<state>[A-Za-z]+)_\d+)(?:_(?:evaluation|validation))?$"
)


@dataclass
class ValidationReport:
    """Structured validation outcome returned by /api/validate and /api/forecast."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_series: int = 0
    last_day: int | None = None
    end_day: int | None = None
    history_days_requested: int | None = None
    history_days_available: int | None = None
    series_shorter_than_requested: int = 0
    n_items: int = 0
    n_stores: int = 0
    states: list[str] = field(default_factory=list)
    history_start_date: str | None = None
    history_end_date: str | None = None
    forecast_start_date: str | None = None
    forecast_end_date: str | None = None
    using_bundled_calendar: bool = True
    using_bundled_prices: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "n_series": self.n_series,
            "last_day": self.last_day,
            "end_day": self.end_day,
            "history_days_requested": self.history_days_requested,
            "history_days_available": self.history_days_available,
            "series_shorter_than_requested": self.series_shorter_than_requested,
            "n_items": self.n_items,
            "n_stores": self.n_stores,
            "states": self.states,
            "history_start_date": self.history_start_date,
            "history_end_date": self.history_end_date,
            "forecast_start_date": self.forecast_start_date,
            "forecast_end_date": self.forecast_end_date,
            "using_bundled_calendar": self.using_bundled_calendar,
            "using_bundled_prices": self.using_bundled_prices,
        }


@dataclass
class PreparedDataset:
    """Validated and matrix-encoded M5 dataset ready for model inference and revenue."""

    meta: pd.DataFrame
    sales_mat: np.ndarray        # (N, end_day) float32
    price_fill: np.ndarray       # (N, N_ALL_DAYS) float32
    snap_state: np.ndarray       # (3, N_ALL_DAYS) float32
    state_idx: np.ndarray        # (N,) int64
    event: np.ndarray            # (N_ALL_DAYS,) float32
    calendar: pd.DataFrame
    end_day: int
    history_days: int | None
    report: ValidationReport


def _detect_delimiter(sample_text: str) -> str:
    """Detect ',' vs ';' delimiter from header/sample lines."""
    first_line = sample_text.splitlines()[0] if sample_text else ""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=",;")
        if dialect.delimiter in (",", ";"):
            return dialect.delimiter
    except csv.Error:
        pass
    return ";" if first_line.count(";") > first_line.count(",") else ","


def _extract_csv_bytes(raw: bytes, filename: str) -> bytes:
    """Decompress .csv.gz or single-CSV .zip payloads into raw CSV bytes."""
    lower = filename.lower()
    if lower.endswith(".gz"):
        return gzip.decompress(raw)
    if lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            csv_names = [
                name
                for name in zf.namelist()
                if not name.endswith("/")
                and not name.startswith("__MACOSX/")
                and name.lower().endswith(".csv")
            ]
            if len(csv_names) != 1:
                raise ValueError(
                    f"ZIP archive '{filename}' must contain exactly 1 CSV file "
                    f"(found {len(csv_names)})."
                )
            return zf.read(csv_names[0])
    return raw


def read_tabular_bytes(
    raw: bytes,
    filename: str = "upload.csv",
    max_bytes: int = MAX_UPLOAD_BYTES,
    string_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Read CSV / CSV.GZ / single-CSV ZIP with BOM, delimiter, and CRLF handling."""
    if len(raw) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"File '{filename}' exceeds the maximum upload size of {limit_mb:.0f} MB."
        )
    csv_bytes = _extract_csv_bytes(raw, filename)
    if len(csv_bytes) > max_bytes * 4:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Decompressed CSV '{filename}' is too large (upload limit {limit_mb:.0f} MB)."
        )
    text = csv_bytes.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise ValueError(f"File '{filename}' is empty.")
    sep = _detect_delimiter(text)
    dtype_map = {col: "string" for col in string_cols}
    return pd.read_csv(
        io.StringIO(text),
        sep=sep,
        dtype=dtype_map if dtype_map else None,
        low_memory=False,
    )


_CALENDAR_CACHE: pd.DataFrame | None = None
_PRICES_CACHE: pd.DataFrame | None = None


def load_bundled_calendar() -> pd.DataFrame:
    """Load bundled M5 calendar.csv with explicit string dtypes on text columns.

    The returned frame is cached and must be treated as read-only (callers copy
    before mutating); this keeps repeated /api/validate calls fast.
    """
    global _CALENDAR_CACHE
    if _CALENDAR_CACHE is None:
        path = resolve_m5_file("calendar.csv")
        _CALENDAR_CACHE = pd.read_csv(
            path,
            dtype={
                "date": "string",
                "weekday": "string",
                "d": "string",
                "event_name_1": "string",
                "event_type_1": "string",
                "event_name_2": "string",
                "event_type_2": "string",
            },
            low_memory=False,
        )
    return _CALENDAR_CACHE


def load_bundled_prices() -> pd.DataFrame:
    """Load bundled M5 sell_prices.csv (cached; treat as read-only)."""
    global _PRICES_CACHE
    if _PRICES_CACHE is None:
        path = resolve_m5_file("sell_prices.csv")
        _PRICES_CACHE = pd.read_csv(
            path,
            dtype={"store_id": "string", "item_id": "string"},
            low_memory=False,
        )
    return _PRICES_CACHE


def load_bundled_sales(nrows: int | None = None) -> pd.DataFrame:
    """Load bundled M5 sales_train_evaluation.csv."""
    path = resolve_m5_file("sales_train_evaluation.csv")
    return pd.read_csv(
        path,
        nrows=nrows,
        dtype={col: "string" for col in META_COLS},
        low_memory=False,
    )


def _derive_hierarchy_columns(df: pd.DataFrame, errors: list[str]) -> pd.DataFrame:
    """Ensure item_id, dept_id, cat_id, store_id, state_id exist; derive from id if missing."""
    df = df.copy()
    missing_meta = [c for c in META_COLS if c != "id" and c not in df.columns]
    if not missing_meta:
        return df

    parsed = df["id"].astype(str).str.extract(_M5_ID_RE)
    if parsed.isna().any().any():
        bad_ids = df.loc[parsed.isna().any(axis=1), "id"].head(3).tolist()
        errors.append(
            f"Missing hierarchy columns {missing_meta} could not be derived from 'id' "
            f"(expected pattern like FOODS_1_001_CA_1_evaluation; examples: {bad_ids})."
        )
        return df

    if "item_id" not in df.columns:
        df["item_id"] = parsed["item_id"]
    if "dept_id" not in df.columns:
        df["dept_id"] = parsed["cat"] + "_" + parsed["dept_num"]
    if "cat_id" not in df.columns:
        df["cat_id"] = parsed["cat"]
    if "store_id" not in df.columns:
        df["store_id"] = parsed["store_id"]
    if "state_id" not in df.columns:
        df["state_id"] = parsed["state"]
    return df


def ffill_rows(arr: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs strictly along axis=1 (within each series)."""
    idx = np.where(~np.isnan(arr), np.arange(arr.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    return np.take_along_axis(arr, idx, axis=1)


def bfill_rows(arr: np.ndarray) -> np.ndarray:
    """Back-fill NaNs strictly along axis=1 (within each series)."""
    return ffill_rows(arr[:, ::-1])[:, ::-1]


def build_price_matrix(
    meta: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
) -> np.ndarray:
    """Build (N, N_ALL_DAYS) forward/back-filled sell_price matrix matching the notebook."""
    weeks = np.sort(calendar["wm_yr_wk"].unique())
    day_week_idx = (
        pd.Series(np.arange(len(weeks)), index=weeks)
        .loc[calendar["wm_yr_wk"]]
        .to_numpy()
    )
    pw = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"].unstack(
        "wm_yr_wk"
    )
    pw = pw.reindex(columns=weeks)
    pw = pw.reindex(pd.MultiIndex.from_arrays([meta["store_id"], meta["item_id"]]))
    p_raw = pw.to_numpy(dtype=np.float32)[:, day_week_idx]
    p_fill = np.ascontiguousarray(bfill_rows(ffill_rows(p_raw)))
    np.nan_to_num(p_fill, copy=False)
    return p_fill


def validate_and_prepare(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame | None = None,
    prices_df: pd.DataFrame | None = None,
    history_days: int | None = None,
    end_day: int | None = None,
    using_bundled_calendar: bool = False,
    using_bundled_prices: bool = False,
) -> tuple[ValidationReport, PreparedDataset | None]:
    """Validate M5-wide sales, calendar, and prices and construct model-ready matrices."""
    errors: list[str] = []
    warnings: list[str] = []

    if sales_df is None or len(sales_df) == 0:
        errors.append("Sales table has no rows.")
        return (
            ValidationReport(
                valid=False,
                errors=errors,
                history_days_requested=history_days,
                using_bundled_calendar=using_bundled_calendar,
                using_bundled_prices=using_bundled_prices,
            ),
            None,
        )

    if len(sales_df) > MAX_UPLOAD_ROWS:
        errors.append(
            f"Sales file has {len(sales_df):,} rows, exceeding the limit of {MAX_UPLOAD_ROWS:,}."
        )

    if "id" not in sales_df.columns:
        errors.append("Missing required column 'id' in sales file.")
        sales_work = sales_df.copy()
    else:
        sales_work = _derive_hierarchy_columns(sales_df, errors)
        if sales_work["id"].isna().any():
            errors.append("Column 'id' contains blank/missing values.")
        dups = sales_work["id"][sales_work["id"].duplicated()].head(3).tolist()
        if dups:
            errors.append(
                f"Column 'id' contains duplicate values (e.g. {dups}). Every series id must be unique."
            )

    # Check day columns
    date_cols = [c for c in sales_work.columns if _DATE_LIKE_RE.match(str(c))]
    if date_cols:
        errors.append(
            f"Dates as column headers are not accepted (found {date_cols[:3]}). "
            "Use M5 day columns d_1, d_2, ..., d_T."
        )

    day_nums: list[tuple[int, str]] = []
    for col in sales_work.columns:
        m = _DAY_COL_RE.match(str(col))
        if m:
            day_nums.append((int(m.group(1)), str(col)))
    day_nums.sort(key=lambda x: x[0])

    last_day: int | None = None
    ordered_day_cols: list[str] = []
    if not day_nums:
        errors.append("No daily sales columns (d_1, d_2, ..., d_T) found in sales file.")
    else:
        nums = [n for n, _ in day_nums]
        if nums[0] != 1:
            errors.append(f"Day columns must start at d_1 (found d_{nums[0]} first).")
        expected = list(range(nums[0], nums[-1] + 1))
        missing_nums = sorted(set(expected) - set(nums))
        if missing_nums:
            m0 = missing_nums[0]
            errors.append(
                f"Column `d_{m0}` is missing between `d_{m0 - 1}` and `d_{m0 + 1}` "
                f"({len(missing_nums)} gap(s) in d_1..d_{nums[-1]})."
            )
        last_day = nums[-1]
        ordered_day_cols = [col for _, col in day_nums]

        # Numeric & non-negative validation on all d_* columns
        day_block = sales_work[ordered_day_cols].apply(pd.to_numeric, errors="coerce")
        if day_block.isna().any().any():
            bad_cols = day_block.columns[day_block.isna().any()].tolist()[:5]
            errors.append(
                f"Non-numeric or missing values found in daily columns {bad_cols}. "
                "All d_* values must be numbers >= 0."
            )
        elif (day_block.to_numpy(dtype=np.float64) < 0).any():
            neg_cols = day_block.columns[(day_block < 0).any()].tolist()[:5]
            errors.append(
                f"Negative sales values found in columns {neg_cols}. All d_* values must be >= 0."
            )

    # Validate end_day & history_days
    effective_end_day = end_day if end_day is not None else last_day
    if last_day is not None:
        if last_day < MIN_HISTORY_DAYS:
            errors.append(
                f"Minimum history is {MIN_HISTORY_DAYS} days; sales file only has {last_day} days."
            )
        if effective_end_day is not None:
            if effective_end_day < MIN_HISTORY_DAYS:
                errors.append(
                    f"end_day={effective_end_day} is below the minimum required history of {MIN_HISTORY_DAYS} days."
                )
            if effective_end_day > last_day:
                errors.append(
                    f"end_day={effective_end_day} exceeds the last available sales day d_{last_day}."
                )

    if history_days is not None:
        if history_days < MIN_HISTORY_DAYS:
            errors.append(
                f"history_days={history_days} is below the minimum of {MIN_HISTORY_DAYS} days."
            )
        elif history_days < SHORT_HISTORY_WARN_DAYS:
            warnings.append(
                "Shorter history usually lowers accuracy; the models were tuned on 1–2 years."
            )

    # Validate states
    states_present: list[str] = []
    if "state_id" in sales_work.columns:
        states_present = sorted(sales_work["state_id"].dropna().astype(str).unique().tolist())
        unknown_states = [s for s in states_present if s not in STATES]
        if unknown_states:
            errors.append(
                f"Unsupported state_id values {unknown_states}. Supported states: {STATES}."
            )

    # Load / validate calendar
    if calendar_df is None:
        calendar_df = load_bundled_calendar()
        using_bundled_calendar = True

    missing_cal_cols = [c for c in REQUIRED_CALENDAR_COLS if c not in calendar_df.columns]
    if missing_cal_cols:
        errors.append(f"Calendar is missing required columns: {missing_cal_cols}.")
    else:
        cal_d = calendar_df["d"].astype(str)
        if not cal_d.str.match(r"^d_\d+$").all():
            errors.append("Calendar column 'd' must contain values formatted like d_1, d_2, ...")
        else:
            cal_nums = cal_d.str[2:].astype(int).to_numpy()
            if not np.array_equal(cal_nums, np.arange(1, len(calendar_df) + 1)):
                errors.append(
                    "Calendar rows must be contiguous and ordered from d_1 to d_N without gaps."
                )
            elif effective_end_day is not None:
                needed_day = effective_end_day + H
                if len(calendar_df) < needed_day:
                    last_cal_date = str(calendar_df["date"].iloc[-1])
                    errors.append(
                        f"Calendar ends on {last_cal_date} (d_{len(calendar_df)}) "
                        f"but the 28-day forecast needs d_{needed_day}."
                    )

    # Load / validate prices
    if prices_df is None:
        prices_df = load_bundled_prices()
        using_bundled_prices = True

    missing_price_cols = [c for c in REQUIRED_PRICE_COLS if c not in prices_df.columns]
    if missing_price_cols:
        errors.append(f"Prices file is missing required columns: {missing_price_cols}.")
    else:
        if not using_bundled_prices:
            dup_mask = prices_df.duplicated(
                subset=["store_id", "item_id", "wm_yr_wk"], keep=False
            )
            if bool(dup_mask.any()):
                sample = prices_df.loc[dup_mask, ["store_id", "item_id", "wm_yr_wk"]].head(3)
                errors.append(
                    "Prices file contains duplicate (store_id, item_id, wm_yr_wk) rows "
                    f"(e.g. {sample.to_dict(orient='records')}). Each price must appear once."
                )
        price_num = pd.to_numeric(prices_df["sell_price"], errors="coerce")
        if price_num.isna().any():
            errors.append("Prices column 'sell_price' contains non-numeric or missing values.")
        elif (price_num < 0).any():
            errors.append("Prices column 'sell_price' contains negative values.")

    # Compute date summaries and short-series counts when possible
    history_start_date = None
    history_end_date = None
    forecast_start_date = None
    forecast_end_date = None
    series_shorter = 0
    history_available = effective_end_day

    if (
        calendar_df is not None
        and "date" in calendar_df.columns
        and effective_end_day is not None
        and len(calendar_df) >= effective_end_day
    ):
        start_d = (
            max(1, effective_end_day - history_days + 1)
            if history_days is not None
            else 1
        )
        history_start_date = str(calendar_df["date"].iloc[start_d - 1])
        history_end_date = str(calendar_df["date"].iloc[effective_end_day - 1])
        if len(calendar_df) >= effective_end_day + H:
            forecast_start_date = str(calendar_df["date"].iloc[effective_end_day])
            forecast_end_date = str(calendar_df["date"].iloc[effective_end_day + H - 1])

            if (
                not missing_price_cols
                and "wm_yr_wk" in calendar_df.columns
            ):
                fut_weeks = set(
                    calendar_df["wm_yr_wk"]
                    .iloc[effective_end_day : effective_end_day + H]
                    .unique()
                    .tolist()
                )
                known_weeks = set(prices_df["wm_yr_wk"].unique().tolist())
                missing_fut_weeks = sorted(fut_weeks - known_weeks)
                if missing_fut_weeks:
                    warnings.append(
                        f"Prices file has no entries for forecast week(s) {missing_fut_weeks}; "
                        "the last known price for each item will be carried forward."
                    )

    n_items = int(sales_work["item_id"].nunique()) if "item_id" in sales_work.columns else 0
    n_stores = int(sales_work["store_id"].nunique()) if "store_id" in sales_work.columns else 0

    if errors:
        report = ValidationReport(
            valid=False,
            errors=errors,
            warnings=warnings,
            n_series=len(sales_work),
            last_day=last_day,
            end_day=effective_end_day,
            history_days_requested=history_days,
            history_days_available=history_available,
            series_shorter_than_requested=series_shorter,
            n_items=n_items,
            n_stores=n_stores,
            states=states_present,
            history_start_date=history_start_date,
            history_end_date=history_end_date,
            forecast_start_date=forecast_start_date,
            forecast_end_date=forecast_end_date,
            using_bundled_calendar=using_bundled_calendar,
            using_bundled_prices=using_bundled_prices,
        )
        return report, None

    assert effective_end_day is not None
    meta = sales_work[META_COLS].reset_index(drop=True).copy()
    used_cols = ordered_day_cols[:effective_end_day]
    sales_mat = np.ascontiguousarray(
        sales_work[used_cols].to_numpy(dtype=np.float32)
    )

    if history_days is not None:
        start_idx = max(0, effective_end_day - history_days)
        window_sales = sales_mat[:, start_idx:effective_end_day]
        pos = window_sales > 0
        has_pos = pos.any(1)
        first_pos = pos.argmax(1)
        eff_lens = np.where(has_pos, window_sales.shape[1] - first_pos, 0)
        series_shorter = int((eff_lens < history_days).sum())
        if series_shorter > 0:
            warnings.append(
                f"{series_shorter:,} of {len(meta):,} series have fewer than {history_days} days "
                "of active history and will use all available observations."
            )

    p_fill = build_price_matrix(meta, calendar_df, prices_df)
    snap_state = np.stack(
        [calendar_df[f"snap_{s}"].to_numpy(dtype=np.float32) for s in STATES]
    )
    state_idx = meta["state_id"].map({s: i for i, s in enumerate(STATES)}).to_numpy()
    event = (
        calendar_df["event_name_1"].notna() | calendar_df["event_name_2"].notna()
    ).to_numpy(dtype=np.float32)

    report = ValidationReport(
        valid=True,
        errors=[],
        warnings=warnings,
        n_series=len(meta),
        last_day=last_day,
        end_day=effective_end_day,
        history_days_requested=history_days,
        history_days_available=history_available,
        series_shorter_than_requested=series_shorter,
        n_items=n_items,
        n_stores=n_stores,
        states=states_present,
        history_start_date=history_start_date,
        history_end_date=history_end_date,
        forecast_start_date=forecast_start_date,
        forecast_end_date=forecast_end_date,
        using_bundled_calendar=using_bundled_calendar,
        using_bundled_prices=using_bundled_prices,
    )

    prepared = PreparedDataset(
        meta=meta,
        sales_mat=sales_mat,
        price_fill=p_fill,
        snap_state=snap_state,
        state_idx=state_idx,
        event=event,
        calendar=calendar_df.reset_index(drop=True),
        end_day=effective_end_day,
        history_days=history_days,
        report=report,
    )
    return report, prepared


def build_bottom_inputs(
    prepared: PreparedDataset,
    end_day: int | None = None,
    history_days: int | None = None,
    mode: str = "predict",
) -> tuple[list[dict[str, Any]], list[int]]:
    """Build Chronos-2 bottom-level input dicts, faithfully matching the notebook."""
    assert mode in ("predict", "fit")
    ed = prepared.end_day if end_day is None else end_day
    hd = prepared.history_days if history_days is None else history_days
    assert ed + H <= len(prepared.calendar), "calendar does not cover forecast horizon"
    assert ed <= prepared.sales_mat.shape[1], "end_day exceeds sales history"

    start_idx = max(0, ed - hd) if hd is not None else 0
    window = prepared.sales_mat[:, start_idx:ed]
    pos = window > 0
    first_rel = pos.argmax(1)
    has = pos.any(1)
    fut = slice(ed, ed + H)

    cov_fn = {
        "sell_price": lambda i, sl: prepared.price_fill[i, sl],
        "snap": lambda i, sl: prepared.snap_state[prepared.state_idx[i], sl],
        "event": lambda i, sl: prepared.event[sl],
    }

    inputs: list[dict[str, Any]] = []
    active_indices: list[int] = []
    for i in np.flatnonzero(has):
        start_i = start_idx + int(first_rel[i])
        sl = slice(start_i, ed)
        inputs.append(
            {
                "target": prepared.sales_mat[i, sl],
                "past_covariates": {k: cov_fn[k](i, sl) for k in COV_NAMES},
                "future_covariates": {
                    k: (cov_fn[k](i, fut) if mode == "predict" else None)
                    for k in COV_NAMES
                },
            }
        )
        active_indices.append(int(i))
    return inputs, active_indices


def prepare_from_raw_files(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame | None = None,
    prices_df: pd.DataFrame | None = None,
    history_days: int | None = None,
    end_day: int | None = None,
) -> PreparedDataset:
    """Validate and prepare dataset, raising ValueError on validation errors."""
    report, prepared = validate_and_prepare(
        sales_df=sales_df,
        calendar_df=calendar_df,
        prices_df=prices_df,
        history_days=history_days,
        end_day=end_day,
        using_bundled_calendar=calendar_df is None,
        using_bundled_prices=prices_df is None,
    )
    if not report.valid or prepared is None:
        raise ValueError("; ".join(report.errors))
    return prepared
