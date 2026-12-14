"""Copy only the inference-time files of the selected ensemble members into models_slim/.

Reads config/ensemble.json, copies config/weights/tokenizer files (never optimizer or
``checkpoint-*`` state), optionally converts full safetensors weights to fp16, verifies the
slim copy loads through Chronos2Pipeline, and writes models_manifest.json with SHA-256.

The source folders are read-only here: this script only copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from m5svc.config import MODELS_ROOT

DEFAULT_SRC = SERVICE_ROOT.parent
DEFAULT_DST = MODELS_ROOT
DEFAULT_ENSEMBLE = SERVICE_ROOT / "config" / "ensemble.json"
MANIFEST_PATH = SERVICE_ROOT / "models_manifest.json"

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "added_tokens.json",
)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
FULL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not cfg.get("members"):
        raise ValueError(f"{path} has no members")
    return cfg


def _copy_file(src: Path, dst: Path, force: bool) -> None:
    if dst.exists() and not force:
        raise FileExistsError(f"{dst} exists; pass --force to overwrite")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _convert_fp16(src: Path, dst: Path) -> None:
    """Convert a safetensors file to fp16. Integer buffers are kept unchanged."""
    import torch
    from safetensors.torch import load_file, save_file

    state = load_file(str(src))
    converted = {
        key: (value.half() if value.is_floating_point() else value)
        for key, value in state.items()
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(dst))
    del state, converted
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _member_files(ckpt: Path) -> tuple[list[str], str]:
    """Return (relative filenames to copy, kind) for one checkpoint folder."""
    if (ckpt / "adapter_config.json").is_file() and not (ckpt / "config.json").is_file():
        names = [n for n in ADAPTER_FILES if (ckpt / n).is_file()]
        if not any(n.startswith("adapter_model") for n in names):
            raise FileNotFoundError(f"LoRA adapter weights missing in {ckpt}")
        return names, "adapter"
    names = ["config.json"]
    weights = [n for n in FULL_WEIGHT_FILES if (ckpt / n).is_file()]
    if not weights:
        raise FileNotFoundError(f"No model.safetensors/pytorch_model.bin in {ckpt}")
    names.extend(weights)
    names.extend(n for n in TOKENIZER_FILES if (ckpt / n).is_file())
    return names, "full"


def _verify_load(dst_ckpt: Path) -> None:
    """Load the slim copy through the same loader the service uses (no predictions)."""
    from m5svc.inference import _load_chronos_pipeline, free_pipeline

    pipe = _load_chronos_pipeline(str(dst_ckpt), "cpu")
    free_pipeline(pipe)
    print(f"[verify] loaded slim checkpoint OK: {dst_ckpt}")


def build(
    src_root: Path,
    dst_root: Path,
    ensemble_path: Path,
    dtype: str,
    force: bool,
    verify_load: bool,
) -> dict[str, Any]:
    cfg = _load_config(ensemble_path)
    manifest_members: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    for member in cfg["members"]:
        name = str(member["name"])
        rel = Path(str(member["path"]))
        src_ckpt = src_root / rel
        dst_ckpt = dst_root / rel
        if not src_ckpt.is_dir():
            raise FileNotFoundError(f"Source checkpoint not found: {src_ckpt}")

        names, kind = _member_files(src_ckpt)
        used_dtype = "adapter" if kind == "adapter" else "float32"
        if kind == "full" and dtype == "fp16" and "model.safetensors" in names:
            used_dtype = "float16"
        dst_ckpt.mkdir(parents=True, exist_ok=True)

        for filename in names:
            src = src_ckpt / filename
            dst = dst_ckpt / filename
            if (
                kind == "full"
                and dtype == "fp16"
                and filename == "model.safetensors"
            ):
                if dst.exists() and not force:
                    raise FileExistsError(f"{dst} exists; pass --force to overwrite")
                print(f"[copy] {src} -> {dst} (fp16)")
                _convert_fp16(src, dst)
                continue
            print(f"[copy] {src} -> {dst}")
            _copy_file(src, dst, force)
            if kind == "full" and filename == "config.json" and used_dtype == "float16":
                config = json.loads(dst.read_text(encoding="utf-8"))
                config["dtype"] = "float16"
                dst.write_text(json.dumps(config, indent=2), encoding="utf-8")

        if verify_load:
            _verify_load(dst_ckpt)

        for filename in names:
            target = dst_ckpt / filename
            files.append(
                {
                    "path": (rel / filename).as_posix(),
                    "size": target.stat().st_size,
                    "sha256": sha256_file(target),
                    "member": name,
                    "dtype": "float16"
                    if filename == "model.safetensors" and used_dtype == "float16"
                    else ("adapter" if kind == "adapter" else "float32"),
                }
            )
        manifest_members.append(
            {
                "name": name,
                "ctx": int(member["ctx"]),
                "path": rel.as_posix(),
                "kind": kind,
                "dtype": used_dtype,
                "size": sum((dst_ckpt / n).stat().st_size for n in names),
            }
        )

    manifest = {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "layout": "File paths are relative to MODELS_ROOT (default: ./models_slim).",
        "dtype": "float16" if any(m["dtype"] == "float16" for m in manifest_members) else "float32",
        "members": manifest_members,
        "files": files,
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build models_slim/ and models_manifest.json.")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Original training output root")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST, help="Slim models root")
    parser.add_argument("--ensemble", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--force", action="store_true", help="Overwrite existing slim files")
    parser.add_argument(
        "--no-load-check",
        action="store_true",
        help="Skip the Chronos2Pipeline load check (not recommended)",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    manifest = build(
        src_root=args.src.resolve(),
        dst_root=args.dst.resolve(),
        ensemble_path=args.ensemble.resolve(),
        dtype=args.dtype,
        force=args.force,
        verify_load=not args.no_load_check,
    )
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total = sum(f["size"] for f in manifest["files"])
    print("\n[summary]")
    for member in manifest["members"]:
        print(
            f"  {member['name']}: {member['dtype']}, "
            f"{member['size'] / (1024 * 1024):.2f} MB"
        )
    print(f"  models_slim total: {total / (1024 * 1024):.2f} MB")
    print(f"  manifest: {args.manifest} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
