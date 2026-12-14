"""Model loading (full checkpoints & LoRA adapters) and bottom-series quantile inference."""

from __future__ import annotations

import gc
import inspect
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from m5svc.config import (
    BASE_MODEL_ID,
    H,
    INFERENCE_BATCH_SIZE,
    MODELS_ROOT,
    SEED,
)
from m5svc.data import PreparedDataset, build_bottom_inputs


def get_device() -> str:
    """Detect CUDA if available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _patch_peft_torchao() -> None:
    """Apply the notebook's torchao availability guard before loading PEFT LoRA weights."""
    try:
        import peft.tuners.lora.torchao as _pt

        _pt.is_torchao_available = lambda: False
    except Exception:
        pass


def resolve_checkpoint_path(member_path: str | Path) -> Path:
    """Resolve relative member paths against MODELS_ROOT."""
    p = Path(member_path)
    if p.is_absolute():
        return p
    return MODELS_ROOT / p


def is_lora_checkpoint(ckpt_path: Path) -> bool:
    """Return True if checkpoint directory holds a PEFT adapter rather than full weights."""
    return (ckpt_path / "adapter_config.json").is_file() and not (
        ckpt_path / "config.json"
    ).is_file()


def _load_chronos_pipeline(model_id_or_path: str, device: str):
    """Load Chronos2Pipeline with float32 dtype across chronos-forecasting API variants."""
    from chronos import Chronos2Pipeline

    sig = inspect.signature(Chronos2Pipeline.from_pretrained)
    kwargs: dict[str, Any] = {"device_map": device}
    if "dtype" in sig.parameters:
        kwargs["dtype"] = torch.float32
    elif "torch_dtype" in sig.parameters:
        kwargs["torch_dtype"] = torch.float32
    return Chronos2Pipeline.from_pretrained(model_id_or_path, **kwargs)


def load_member_pipeline(
    member_path: str | Path,
    device: str | None = None,
    base_model_id: str = BASE_MODEL_ID,
    merge_lora: bool = True,
):
    """Load either a full fine-tuned Chronos-2 checkpoint or base + LoRA adapter."""
    dev = device or get_device()
    ckpt = resolve_checkpoint_path(member_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt}")

    if is_lora_checkpoint(ckpt):
        _patch_peft_torchao()
        from peft import PeftModel

        pipe = _load_chronos_pipeline(base_model_id, dev)
        peft_model = PeftModel.from_pretrained(pipe.model, str(ckpt))
        if merge_lora:
            pipe.model = peft_model.merge_and_unload()
        else:
            pipe.model = peft_model
        pipe.model.to(dev)
        pipe.model.eval()
        return pipe

    pipe = _load_chronos_pipeline(str(ckpt), dev)
    pipe.model.eval()
    return pipe


def free_pipeline(pipe: Any) -> None:
    """Release pipeline references and clear CUDA cache."""
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def effective_context_length(
    member_ctx: int,
    end_day: int,
    history_days: int | None,
) -> int:
    """Compute effective context = min(member ctx, history_days, available history)."""
    parts = [int(member_ctx), int(end_day)]
    if history_days is not None:
        parts.append(int(history_days))
    return max(1, min(parts))


def predict_quantiles_bottom(
    pipe: Any,
    prepared: PreparedDataset,
    member_ctx: int,
    batch_size: int = INFERENCE_BATCH_SIZE,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, list[float], int]:
    """Run Chronos-2 quantile inference on active bottom series.

    Inputs are grouped by their effective context length before batching. Chronos-2
    left-pads every series in a batch to the longest one, which shifts the patch
    phase of shorter series and measurably changes their upper quantiles. Grouping
    by length means no series is ever padded, matching the reference forecasts.

    Returns (Qb shape (N, H, n_levels), quantile_levels, effective_ctx).
    """
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    levels = [float(q) for q in pipe.quantiles]
    n_series = len(prepared.meta)
    n_levels = len(levels)
    eff_ctx = effective_context_length(
        member_ctx=member_ctx,
        end_day=prepared.end_day,
        history_days=prepared.history_days,
    )

    inputs, active_idx = build_bottom_inputs(prepared, mode="predict")
    qb = np.zeros((n_series, H, n_levels), dtype=np.float32)
    total = len(inputs)
    if total == 0:
        return qb, levels, eff_ctx

    chunk_size = max(1, int(batch_size))
    # Group by length after Chronos crops each series to `context_length=eff_ctx`.
    groups: dict[int, list[int]] = {}
    for pos, inp in enumerate(inputs):
        groups.setdefault(min(len(inp["target"]), eff_ctx), []).append(pos)

    out: list[np.ndarray | None] = [None] * total
    done = 0
    with torch.inference_mode():
        for length in sorted(groups):
            positions = groups[length]
            for start in range(0, len(positions), chunk_size):
                js = positions[start : start + chunk_size]
                qs, _ = pipe.predict_quantiles(
                    [inputs[j] for j in js],
                    prediction_length=H,
                    quantile_levels=levels,
                    batch_size=chunk_size,
                    context_length=eff_ctx,
                    cross_learning=False,
                )
                for j, q in zip(js, qs):
                    arr = np.asarray(q[0].cpu().numpy())
                    out[j] = np.sort(np.maximum(arr, 0.0)).astype(np.float32)
                done += len(js)
                if progress_cb is not None:
                    progress_cb(done, total)

    qb[active_idx] = np.stack([arr for arr in out if arr is not None]).astype(
        np.float32
    )
    return qb, levels, eff_ctx


def predict_member(
    member_path: str | Path,
    member_ctx: int,
    prepared: PreparedDataset,
    device: str | None = None,
    batch_size: int = INFERENCE_BATCH_SIZE,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, list[float], int]:
    """Load one member, run bottom-series prediction, and immediately free memory."""
    pipe = load_member_pipeline(member_path, device=device)
    try:
        return predict_quantiles_bottom(
            pipe=pipe,
            prepared=prepared,
            member_ctx=member_ctx,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )
    finally:
        free_pipeline(pipe)
