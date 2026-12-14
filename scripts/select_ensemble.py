"""Deterministic greedy ensemble selection on the M5 validation window (d_1886-d_1913)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running directly as `python scripts/select_ensemble.py`
SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from m5svc.config import (
    ENSEMBLE_JSON_PATH,
    H,
    MAX_BIAS_PCT,
    MAX_ENSEMBLE_K,
    MAX_WSPL_DEGRADATION,
    MIN_WRMSSE_IMPROVEMENT,
    MODELS_ROOT,
    SELECTION_REPORT_PATH,
    WINDOWS,
    resolve_m5_file,
)
from m5svc.data import META_COLS, build_price_matrix, load_bundled_calendar, load_bundled_prices
from m5svc.ensemble import average_quantiles
from m5svc.metrics import (
    BOTTOM,
    bias_pct,
    build_hierarchy,
    prepare_window,
    qmean,
    quantile_dict,
    wrmsse_table,
    wspl_bottom,
)


def _load_quantile_levels(models_root: Path) -> list[float]:
    """Read Chronos-2 quantile levels from an existing full checkpoint config.json."""
    for cfg_path in sorted((models_root / "ft").glob("*/finetuned-ckpt/config.json")):
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        q = data.get("chronos_config", {}).get("quantiles")
        if q:
            return [float(x) for x in q]
    from chronos import Chronos2Pipeline
    import torch

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", dtype=torch.float32)
    return [float(x) for x in pipe.quantiles]


def _eval_qb(
    qb: np.ndarray,
    levels: list[float],
    ev_val: dict[str, Any],
    hier: dict[str, Any],
) -> tuple[float, float, float, np.ndarray]:
    """Compute bottom-up q-mean WRMSSE, WSPL, bias_pct, and q-mean point forecast."""
    point = qmean(qb, levels)
    tab = wrmsse_table(ev_val, hier, {"m": (point, None)})
    wrmsse_bu = float(tab.loc["WRMSSE (mean of 12)", "m"])
    wspl = float(wspl_bottom(ev_val, quantile_dict(qb, levels)))
    bias = float(bias_pct(ev_val, point))
    return wrmsse_bu, wspl, bias, point


def select_ensemble(
    models_root: Path = MODELS_ROOT,
    output_json: Path = ENSEMBLE_JSON_PATH,
    output_report: Path = SELECTION_REPORT_PATH,
) -> dict[str, Any]:
    """Run deterministic pruning + greedy forward selection and write artifacts."""
    results_path = models_root / "results.csv"
    res = pd.read_csv(results_path)
    levels = _load_quantile_levels(models_root)

    # Load M5 sales, calendar, prices up to val window
    sales_path = resolve_m5_file("sales_train_evaluation.csv")
    sales = pd.read_csv(
        sales_path, dtype={c: "string" for c in META_COLS}, low_memory=False
    )
    calendar = load_bundled_calendar()
    prices = load_bundled_prices()

    val_end = WINDOWS["val"]
    needed_cols = [f"d_{i}" for i in range(1, val_end + H + 1)]
    meta = sales[META_COLS].reset_index(drop=True)
    sales_mat = sales[needed_cols].to_numpy(dtype=np.float32)
    p_fill = build_price_matrix(meta, calendar, prices)
    hier = build_hierarchy(meta)
    ev_val = prepare_window(sales_mat, p_fill, hier, end_day=val_end, horizon=H)

    # Reference zero-shot
    zs_path = models_root / "zeroshot_val_default.npz"
    zs_qb = np.load(zs_path)["Qb"]
    zs_wrmsse, zs_wspl, zs_bias, _ = _eval_qb(zs_qb, levels, ev_val, hier)

    # Candidate fine-tuned runs
    ft_rows = res[
        (res["phase"] == "4-finetune")
        & (res["window"] == "val")
        & (res["status"].astype(str).str.lower() != "failed")
    ].copy()

    candidates: list[dict[str, Any]] = []
    qmeans: dict[str, np.ndarray] = {}
    qbs: dict[str, np.ndarray] = {}

    for _, row in ft_rows.iterrows():
        name = str(row["model"])
        cfg = json.loads(str(row["config"]))
        ctx = int(cfg["ctx"])
        npz_path = models_root / f"ft_val_{name}.npz"
        ckpt_rel = f"ft/{name}/finetuned-ckpt"
        if not npz_path.is_file() or not (models_root / ckpt_rel).is_dir():
            continue
        qb = np.load(npz_path)["Qb"]
        wrmsse_bu, wspl, bias, point = _eval_qb(qb, levels, ev_val, hier)
        qbs[name] = qb
        qmeans[name] = point

        beats_zs = (wrmsse_bu < zs_wrmsse) and (wspl < zs_wspl)
        bias_ok = abs(bias) <= MAX_BIAS_PCT
        kept = beats_zs and bias_ok
        reason = "kept"
        if not beats_zs:
            reason = "dropped (does not beat zero-shot on both WRMSSE & WSPL)"
        elif not bias_ok:
            reason = f"dropped (|bias_pct|={abs(bias):.2f}% > {MAX_BIAS_PCT}%)"

        candidates.append(
            {
                "name": name,
                "mode": cfg.get("mode", ""),
                "ctx": ctx,
                "scope": cfg.get("scope", "all"),
                "path": ckpt_rel,
                "val_wrmsse_bu": wrmsse_bu,
                "val_wspl": wspl,
                "bias_pct": bias,
                "csv_wrmsse_direct": float(row.get("wrmsse", np.nan)),
                "kept": kept,
                "status_note": reason,
            }
        )

    survivors = [c for c in candidates if c["kept"]]
    if not survivors:
        raise RuntimeError(
            "No fine-tuned candidates survived pruning (beat zero-shot on both WRMSSE and WSPL with |bias| <= 5%)."
        )

    survivors.sort(key=lambda c: c["val_wrmsse_bu"])
    best_single = survivors[0]

    selected: list[dict[str, Any]] = [best_single]
    selected_names: set[str] = {best_single["name"]}
    cur_wrmsse = best_single["val_wrmsse_bu"]
    cur_wspl = best_single["val_wspl"]
    selection_path: list[dict[str, Any]] = [
        {
            "k": 1,
            "added": best_single["name"],
            "wrmsse": round(cur_wrmsse, 6),
            "wspl": round(cur_wspl, 6),
            "rel_wrmsse_change_pct": 0.0,
            "rel_wspl_change_pct": 0.0,
        }
    ]

    stopped_reason = ""
    while len(selected) < MAX_ENSEMBLE_K:
        best_cand: dict[str, Any] | None = None
        best_cand_wrmsse = np.inf
        best_cand_wspl = np.inf

        for cand in survivors:
            if cand["name"] in selected_names:
                continue
            trial_qbs = [qbs[m["name"]] for m in selected] + [qbs[cand["name"]]]
            q_avg = average_quantiles(trial_qbs)
            w_trial, s_trial, _, _ = _eval_qb(q_avg, levels, ev_val, hier)
            if w_trial < best_cand_wrmsse:
                best_cand = cand
                best_cand_wrmsse = w_trial
                best_cand_wspl = s_trial

        if best_cand is None:
            stopped_reason = "No remaining surviving candidates."
            break

        rel_wrmsse_imp = (cur_wrmsse - best_cand_wrmsse) / cur_wrmsse
        rel_wspl_deg = (best_cand_wspl - cur_wspl) / cur_wspl
        if (
            rel_wrmsse_imp >= MIN_WRMSSE_IMPROVEMENT
            and rel_wspl_deg <= MAX_WSPL_DEGRADATION
        ):
            selected.append(best_cand)
            selected_names.add(best_cand["name"])
            cur_wrmsse = best_cand_wrmsse
            cur_wspl = best_cand_wspl
            selection_path.append(
                {
                    "k": len(selected),
                    "added": best_cand["name"],
                    "wrmsse": round(cur_wrmsse, 6),
                    "wspl": round(cur_wspl, 6),
                    "rel_wrmsse_change_pct": round(-100.0 * rel_wrmsse_imp, 4),
                    "rel_wspl_change_pct": round(100.0 * rel_wspl_deg, 4),
                }
            )
        else:
            stopped_reason = (
                f"Stopped at k={len(selected)}: best next candidate `{best_cand['name']}` "
                f"gave WRMSSE={best_cand_wrmsse:.4f} ({-100.0 * rel_wrmsse_imp:+.3f}% change) "
                f"and WSPL={best_cand_wspl:.4f} ({100.0 * rel_wspl_deg:+.3f}% change), "
                f"which did not meet the >= {MIN_WRMSSE_IMPROVEMENT * 100:.2f}% WRMSSE improvement threshold."
            )
            break

    # Fallback check: ensemble must beat best single member on validation
    fallback_note = ""
    if len(selected) > 1 and cur_wrmsse >= best_single["val_wrmsse_bu"]:
        selected = [best_single]
        cur_wrmsse = best_single["val_wrmsse_bu"]
        cur_wspl = best_single["val_wspl"]
        selection_path = selection_path[:1]
        fallback_note = (
            "Final ensemble did not beat the best single member on validation; "
            f"falling back to k=1 ({best_single['name']})."
        )

    ensemble_doc: dict[str, Any] = {
        "members": [
            {"name": m["name"], "ctx": m["ctx"], "path": m["path"]} for m in selected
        ],
        "weights": "equal",
        "quantile_levels": levels,
        "val_wrmsse": round(cur_wrmsse, 6),
        "val_wspl": round(cur_wspl, 6),
        "zeroshot_val_wrmsse": round(zs_wrmsse, 6),
        "zeroshot_val_wspl": round(zs_wspl, 6),
        "best_single_name": best_single["name"],
        "best_single_val_wrmsse": round(best_single["val_wrmsse_bu"], 6),
        "best_single_val_wspl": round(best_single["val_wspl"], 6),
        "selection_thresholds": {
            "min_wrmsse_improvement_rel": MIN_WRMSSE_IMPROVEMENT,
            "max_wspl_degradation_rel": MAX_WSPL_DEGRADATION,
            "max_k": MAX_ENSEMBLE_K,
            "max_abs_bias_pct": MAX_BIAS_PCT,
        },
        "selection_path": selection_path,
    }
    output_json.write_text(json.dumps(ensemble_doc, indent=2), encoding="utf-8")

    # Pairwise diversity matrix: mean squared difference between members' q-means
    cand_names = [c["name"] for c in candidates]
    div_mat = pd.DataFrame(index=cand_names, columns=cand_names, dtype=float)
    for n1 in cand_names:
        for n2 in cand_names:
            div_mat.loc[n1, n2] = float(np.mean((qmeans[n1] - qmeans[n2]) ** 2))

    def _df_to_md(df: pd.DataFrame) -> list[str]:
        cols = [str(c) for c in df.columns]
        out = [
            "| model | " + " | ".join(cols) + " |",
            "|---|" + "|".join(["---:"] * len(cols)) + "|",
        ]
        for idx_name, row in df.iterrows():
            vals = " | ".join(f"{float(row[c]):.4f}" for c in df.columns)
            out.append(f"| {idx_name} | {vals} |")
        return out

    # Build selection_report.md
    lines: list[str] = [
        "# Ensemble Selection Report",
        "",
        "## Method & Honesty Note",
        "- Selection is performed deterministically on the validation window (`d_1886`–`d_1913`, bottom-up `qmean` WRMSSE and bottom-level WSPL).",
        "- Because `d_1886`–`d_1913` was also used for checkpoint selection/hyperparameter comparison during fine-tuning, validation metrics are slightly optimistic. Test-window evaluation (`d_1914`–`d_1941`) is run separately once without re-tuning.",
        f"- Pruning rule: drop candidates that fail to beat zero-shot (`WRMSSE={zs_wrmsse:.4f}`, `WSPL={zs_wspl:.4f}`) on both metrics or have `|bias_pct| > {MAX_BIAS_PCT:.1f}%`.",
        f"- Greedy forward rule (equal weights, no replacement): accept addition only if WRMSSE improves by ≥ {MIN_WRMSSE_IMPROVEMENT*100:.2f}% relative and WSPL worsens by ≤ {MAX_WSPL_DEGRADATION*100:.2f}% relative, up to `k={MAX_ENSEMBLE_K}`.",
        "",
    ]
    if fallback_note:
        lines += [f"> **Note:** {fallback_note}", ""]

    lines += [
        "## Single-Model Validation Results (Bottom-Up)",
        "",
        "| model | mode | ctx | scope | val_wrmsse_bu | val_wspl | bias_pct | status |",
        "|---|---|---:|---|---:|---:|---:|---|",
        f"| zero-shot | zeroshot | 512 | bottom | {zs_wrmsse:.4f} | {zs_wspl:.4f} | {zs_bias:+.2f}% | reference |",
    ]
    for c in sorted(candidates, key=lambda x: x["val_wrmsse_bu"]):
        lines.append(
            f"| {c['name']} | {c['mode']} | {c['ctx']} | {c['scope']} | "
            f"{c['val_wrmsse_bu']:.4f} | {c['val_wspl']:.4f} | {c['bias_pct']:+.2f}% | {c['status_note']} |"
        )

    lines += [
        "",
        "## Greedy Forward Selection Path",
        "",
        "| k | added | val_wrmsse | val_wspl | rel_wrmsse_change | rel_wspl_change |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for step in selection_path:
        lines.append(
            f"| {step['k']} | {step['added']} | {step['wrmsse']:.4f} | {step['wspl']:.4f} | "
            f"{step['rel_wrmsse_change_pct']:+.3f}% | {step['rel_wspl_change_pct']:+.3f}% |"
        )

    lines += [
        "",
        "## Final Selected Ensemble",
        f"- **Members (k={len(selected)}, equal weights):** "
        + ", ".join(f"`{m['name']}` (ctx={m['ctx']})" for m in selected),
        f"- **Validation WRMSSE (bottom-up q-mean):** `{cur_wrmsse:.4f}` (best single: `{best_single['val_wrmsse_bu']:.4f}`, zero-shot: `{zs_wrmsse:.4f}`)",
        f"- **Validation WSPL:** `{cur_wspl:.4f}` (best single: `{best_single['val_wspl']:.4f}`, zero-shot: `{zs_wspl:.4f}`)",
        *(["- **Selection stop reason:** " + stopped_reason] if stopped_reason else []),
        "",
        "## Pairwise Diversity Matrix (Mean Squared Difference Between Members' q-means)",
        "",
        *_df_to_md(div_mat),
        "",
    ]
    output_report.write_text("\n".join(lines), encoding="utf-8")
    return ensemble_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Select Chronos-2 ensemble members.")
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--output-json", type=Path, default=ENSEMBLE_JSON_PATH)
    parser.add_argument("--output-report", type=Path, default=SELECTION_REPORT_PATH)
    args = parser.parse_args()

    doc = select_ensemble(
        models_root=args.models_root,
        output_json=args.output_json,
        output_report=args.output_report,
    )
    print(
        f"Selected k={len(doc['members'])} members: "
        + ", ".join(m["name"] for m in doc["members"])
    )
    print(
        f"val_wrmsse={doc['val_wrmsse']:.4f} | val_wspl={doc['val_wspl']:.4f} "
        f"(wrote {args.output_json} and {args.output_report})"
    )


if __name__ == "__main__":
    main()
