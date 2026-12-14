"""Evaluate the selected ensemble once on the held-out M5 test window (d_1914-d_1941)."""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    H,
    INFERENCE_BATCH_SIZE,
    MODELS_ROOT,
    SELECTION_REPORT_PATH,
    WINDOWS,
    resolve_m5_file,
)
from m5svc.data import (
    META_COLS,
    build_price_matrix,
    load_bundled_calendar,
    load_bundled_prices,
    prepare_from_raw_files,
)
from m5svc.ensemble import average_quantiles, load_ensemble_config
from m5svc.inference import (
    _load_chronos_pipeline,
    free_pipeline,
    get_device,
    predict_member,
    predict_quantiles_bottom,
)
from m5svc.metrics import (
    bias_pct,
    build_hierarchy,
    prepare_window,
    qmean,
    quantile_dict,
    wrmsse_table,
    wspl_bottom,
)


def _eval_test_qb(
    qb: np.ndarray,
    levels: list[float],
    ev_test: dict[str, Any],
    hier: dict[str, Any],
) -> dict[str, float]:
    point = qmean(qb, levels)
    tab = wrmsse_table(ev_test, hier, {"m": (point, None)})
    return {
        "wrmsse_bu": float(tab.loc["WRMSSE (mean of 12)", "m"]),
        "wspl": float(wspl_bottom(ev_test, quantile_dict(qb, levels))),
        "bias_pct": float(bias_pct(ev_test, point)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time test window evaluation (d_1914-d_1941).")
    parser.add_argument("--ensemble-json", type=Path, default=ENSEMBLE_JSON_PATH)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--output-json", type=Path, default=SERVICE_ROOT / "test_metrics.json")
    parser.add_argument("--batch-size", type=int, default=INFERENCE_BATCH_SIZE)
    args = parser.parse_args()

    ens_cfg = load_ensemble_config(args.ensemble_json)
    levels = [float(x) for x in ens_cfg["quantile_levels"]]
    test_end = WINDOWS["test"]

    sales_full = pd.read_csv(
        resolve_m5_file("sales_train_evaluation.csv"),
        dtype={c: "string" for c in META_COLS},
        low_memory=False,
    )
    cal = load_bundled_calendar()
    prices = load_bundled_prices()

    meta = sales_full[META_COLS].reset_index(drop=True)
    sales_mat = sales_full[[f"d_{i}" for i in range(1, test_end + H + 1)]].to_numpy(dtype=np.float32)
    p_fill = build_price_matrix(meta, cal, prices)
    hier = build_hierarchy(meta)
    ev_test = prepare_window(sales_mat, p_fill, hier, end_day=test_end, horizon=H)

    # Leakage-free prepared input truncated to test_end = d_1913
    sales_hist = sales_full[META_COLS + [f"d_{i}" for i in range(1, test_end + 1)]].copy()
    prepared = prepare_from_raw_files(
        sales_df=sales_hist,
        calendar_df=cal,
        prices_df=prices,
        history_days=None,
        end_day=test_end,
    )

    cache_dir = SERVICE_ROOT / "data" / "test_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    member_qbs: dict[str, np.ndarray] = {}
    for m in ens_cfg["members"]:
        name = m["name"]
        cache_file = cache_dir / f"test_{name}.npz"
        if cache_file.is_file():
            qb = np.load(cache_file)["Qb"]
            print(f"[test] loaded cached {name} from {cache_file}")
        else:
            t0 = time.perf_counter()
            print(f"[test] running member {name} (ctx={m['ctx']}) on {device}...")

            def _member_progress(done: int, total: int, _name: str = name) -> None:
                step = max(1, 10 * args.batch_size)
                if done == total or done % step == 0:
                    print(f"[test] {_name}: {done}/{total} series", flush=True)

            qb, _, _ = predict_member(
                member_path=m["path"],
                member_ctx=int(m["ctx"]),
                prepared=prepared,
                device=device,
                batch_size=args.batch_size,
                progress_cb=_member_progress,
            )
            np.savez_compressed(cache_file, Qb=qb)
            print(f"[test] {name} finished in {time.perf_counter() - t0:.1f}s")
        member_qbs[name] = qb

    # Best single model (guaranteed to be member[0] if greedy started from it)
    best_name = ens_cfg["best_single_name"]
    if best_name not in member_qbs:
        row = pd.read_csv(args.models_root / "results.csv")
        r = row[row["model"] == best_name].iloc[0]
        ctx_b = int(json.loads(str(r["config"]))["ctx"])
        qb_b, _, _ = predict_member(
            member_path=f"ft/{best_name}/finetuned-ckpt",
            member_ctx=ctx_b,
            prepared=prepared,
            device=device,
            batch_size=args.batch_size,
        )
        member_qbs[best_name] = qb_b

    # Zero-shot reference
    zs_cache = cache_dir / "test_zeroshot.npz"
    if zs_cache.is_file():
        zs_qb = np.load(zs_cache)["Qb"]
        print(f"[test] loaded cached zero-shot from {zs_cache}")
    else:
        t0 = time.perf_counter()
        print(f"[test] running zero-shot ({BASE_MODEL_ID}, ctx=512) on {device}...")
        pipe = _load_chronos_pipeline(BASE_MODEL_ID, device)
        try:
            def _zs_progress(done: int, total: int) -> None:
                step = max(1, 10 * args.batch_size)
                if done == total or done % step == 0:
                    print(f"[test] zero-shot: {done}/{total} series", flush=True)

            zs_qb, _, _ = predict_quantiles_bottom(
                pipe=pipe,
                prepared=prepared,
                member_ctx=512,
                batch_size=args.batch_size,
                progress_cb=_zs_progress,
            )
        finally:
            free_pipeline(pipe)
        np.savez_compressed(zs_cache, Qb=zs_qb)
        print(f"[test] zero-shot finished in {time.perf_counter() - t0:.1f}s")

    q_ens = average_quantiles([member_qbs[m["name"]] for m in ens_cfg["members"]])
    ens_metrics = _eval_test_qb(q_ens, levels, ev_test, hier)
    best_metrics = _eval_test_qb(member_qbs[best_name], levels, ev_test, hier)
    zs_metrics = _eval_test_qb(zs_qb, levels, ev_test, hier)

    summary = {
        "window": "test (d_1914..d_1941)",
        "best_single_name": best_name,
        "ensemble_test_wrmsse": round(ens_metrics["wrmsse_bu"], 6),
        "ensemble_test_wspl": round(ens_metrics["wspl"], 6),
        "ensemble_test_bias_pct": round(ens_metrics["bias_pct"], 3),
        "best_single_test_wrmsse": round(best_metrics["wrmsse_bu"], 6),
        "best_single_test_wspl": round(best_metrics["wspl"], 6),
        "best_single_test_bias_pct": round(best_metrics["bias_pct"], 3),
        "zeroshot_test_wrmsse": round(zs_metrics["wrmsse_bu"], 6),
        "zeroshot_test_wspl": round(zs_metrics["wspl"], 6),
        "zeroshot_test_bias_pct": round(zs_metrics["bias_pct"], 3),
    }
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Append test table to selection_report.md
    if SELECTION_REPORT_PATH.is_file():
        report_txt = SELECTION_REPORT_PATH.read_text(encoding="utf-8")
        marker = "## Held-Out Test Window Evaluation"
        if marker in report_txt:
            report_txt = report_txt.split(marker)[0].rstrip() + "\n"
        test_md = "\n".join(
            [
                "",
                marker + " (`d_1914`–`d_1941`, evaluated once)",
                "",
                "| model | test_wrmsse_bu | test_wspl | bias_pct |",
                "|---|---:|---:|---:|",
                f"| zero-shot (ctx=512) | {zs_metrics['wrmsse_bu']:.4f} | {zs_metrics['wspl']:.4f} | {zs_metrics['bias_pct']:+.2f}% |",
                f"| best single (`{best_name}`) | {best_metrics['wrmsse_bu']:.4f} | {best_metrics['wspl']:.4f} | {best_metrics['bias_pct']:+.2f}% |",
                f"| ensemble (k={len(ens_cfg['members'])}) | {ens_metrics['wrmsse_bu']:.4f} | {ens_metrics['wspl']:.4f} | {ens_metrics['bias_pct']:+.2f}% |",
                "",
            ]
        )
        SELECTION_REPORT_PATH.write_text(report_txt + test_md, encoding="utf-8")


if __name__ == "__main__":
    main()
