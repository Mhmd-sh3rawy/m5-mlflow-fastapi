"""Regression check: verify service preprocessing + inference matches ft_val_<name>.npz."""

from __future__ import annotations

import argparse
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
    ENSEMBLE_JSON_PATH,
    MODELS_ROOT,
    SEED,
    WINDOWS,
    resolve_m5_file,
)
from m5svc.data import (
    META_COLS,
    load_bundled_calendar,
    load_bundled_prices,
    prepare_from_raw_files,
)
from m5svc.ensemble import load_ensemble_config
from m5svc.inference import get_device, predict_member


def check_member(
    member_name: str,
    member_ctx: int,
    member_path: str | Path,
    sample_size: int = 500,
    seed: int = SEED,
    rtol: float = 1e-3,
    atol: float = 1e-2,
    models_root: Path = MODELS_ROOT,
    device: str | None = None,
    full_dataset: bool = True,
) -> dict[str, Any]:
    """Compare service Qb on truncated d_1885 history against ft_val_<name>.npz.

    By default the whole `sales_train_evaluation` is run through the service pipeline
    (exactly as the notebook produced the reference). Chronos-2 output depends very
    slightly on batch composition, so running only the sampled rows can move a couple
    of low-volume series by more than the tolerance even when preprocessing is identical.
    Set full_dataset=False for a quick smoke check.
    """
    npz_path = models_root / f"ft_val_{member_name}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Validation reference not found: {npz_path}")

    ref_qb = np.load(npz_path)["Qb"]
    n_total = ref_qb.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_total, size=min(sample_size, n_total), replace=False))

    sales_path = resolve_m5_file("sales_train_evaluation.csv")
    val_end = WINDOWS["val"]
    usecols = META_COLS + [f"d_{i}" for i in range(1, val_end + 1)]
    sales_df = pd.read_csv(
        sales_path,
        usecols=usecols,
        dtype={c: "string" for c in META_COLS},
        low_memory=False,
    )
    sales_use = sales_df if full_dataset else sales_df.iloc[idx].reset_index(drop=True)
    cal_df = load_bundled_calendar()
    prices_df = load_bundled_prices()

    prepared = prepare_from_raw_files(
        sales_df=sales_use,
        calendar_df=cal_df,
        prices_df=prices_df,
        history_days=None,
        end_day=val_end,
    )
    qb_pred, levels, eff_ctx = predict_member(
        member_path=member_path,
        member_ctx=member_ctx,
        prepared=prepared,
        device=device or get_device(),
    )
    ref_sub = ref_qb[idx]
    pred_sub = qb_pred[idx] if full_dataset else qb_pred
    diff = np.abs(pred_sub - ref_sub)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    close = bool(np.allclose(pred_sub, ref_sub, rtol=rtol, atol=atol))
    return {
        "member": member_name,
        "ctx": member_ctx,
        "effective_ctx": eff_ctx,
        "n_series_run": int(len(prepared.meta)),
        "sample_size": len(idx),
        "n_levels": len(levels),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "n_values_outside_tolerance": int((diff > atol + rtol * np.abs(ref_sub)).sum()),
        "passed": close,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Regression check vs ft_val_*.npz")
    parser.add_argument("--member", type=str, default=None, help="Single member name to check")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--ensemble-json", type=Path, default=ENSEMBLE_JSON_PATH)
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Run only the sampled rows instead of the full dataset (faster, less faithful).",
    )
    args = parser.parse_args()

    results_csv = pd.read_csv(args.models_root / "results.csv")
    targets: list[dict[str, Any]] = []
    if args.member:
        row = results_csv[results_csv["model"] == args.member].iloc[0]
        cfg = json.loads(str(row["config"]))
        targets.append(
            {
                "name": args.member,
                "ctx": int(cfg["ctx"]),
                "path": f"ft/{args.member}/finetuned-ckpt",
            }
        )
    else:
        ens = load_ensemble_config(args.ensemble_json)
        targets = ens["members"]

    all_ok = True
    for m in targets:
        res = check_member(
            member_name=m["name"],
            member_ctx=int(m["ctx"]),
            member_path=m["path"],
            sample_size=args.sample_size,
            rtol=args.rtol,
            atol=args.atol,
            models_root=args.models_root,
            full_dataset=not args.sample_only,
        )
        print(json.dumps(res))
        if not res["passed"]:
            all_ok = False

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
