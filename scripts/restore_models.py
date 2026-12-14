"""Verify, restore, or copy the separately shipped model files listed in models_manifest.json."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from m5svc.config import MODELS_ROOT
from m5svc.model_files import (
    MANIFEST_PATH,
    ModelIssue,
    fast_check,
    format_issues,
    full_verify,
    load_manifest,
    sha256_file,
)

MB = 1024 * 1024


def _print_report(models_root: Path, manifest_path: Path, full: bool) -> list[ModelIssue]:
    manifest = load_manifest(manifest_path)
    issues = full_verify(models_root, manifest_path) if full else fast_check(models_root, manifest_path)
    bad = {issue.path: issue for issue in issues}
    print(f"Manifest: {manifest_path}")
    print(f"Models root: {models_root}")
    checked = "size + sha256" if full else "existence + size"
    for entry in manifest["files"]:
        rel = str(entry["path"])
        issue = bad.get(rel)
        if issue is not None:
            print(f"  {issue.kind:7s} {rel}")
        else:
            print(f"  OK      {rel}")
    total = sum(int(e["size"]) for e in manifest["files"])
    print(f"Files: {len(manifest['files'])}, total {total / MB:.2f} MB")
    if issues:
        print("\n" + format_issues(issues, full=full))
    else:
        print(f"\nAll {len(manifest['files'])} model files verified OK ({checked}).")
    return issues


def _download(models_root: Path, repo: str, revision: str | None) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise SystemExit("huggingface_hub is required: pip install huggingface_hub") from exc

    manifest = load_manifest()
    for entry in manifest["files"]:
        rel = str(entry["path"])
        expected = int(entry["size"])
        target = models_root / rel
        if target.is_file() and target.stat().st_size == expected:
            print(f"  skip    {rel} (already present)")
            continue
        print(f"  download {rel} from {repo}")
        kwargs = {"repo_id": repo, "filename": rel, "local_dir": str(models_root)}
        if revision:
            kwargs["revision"] = revision
        hf_hub_download(**kwargs)


def _copy_from(models_root: Path, source_dir: Path) -> None:
    """Copy expected files from any structure under source_dir (matched by name + size)."""
    manifest = load_manifest()
    index: dict[str, list[Path]] = {}
    for candidate in source_dir.rglob("*"):
        if candidate.is_file():
            index.setdefault(candidate.name, []).append(candidate)
    for entry in manifest["files"]:
        rel = str(entry["path"])
        expected = int(entry["size"])
        target = models_root / rel
        if target.is_file() and target.stat().st_size == expected:
            print(f"  skip    {rel} (already present)")
            continue
        name = Path(rel).name
        matches = [p for p in index.get(name, []) if p.stat().st_size == expected]
        if not matches:
            print(f"  MISSING {rel} (no {name} with size {expected} under {source_dir})")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(matches[0], target)
        print(f"  copied  {rel} <- {matches[0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--verify", action="store_true", help="Full SHA-256 verification (default)")
    parser.add_argument("--download", action="store_true", help="Download missing files from HF Hub")
    parser.add_argument("--repo", type=str, default=None, help="Hugging Face repo id (with --download)")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--copy-from", type=Path, default=None, help="Copy files from a USB/network folder")
    args = parser.parse_args()

    models_root = args.models_root.resolve()
    models_root.mkdir(parents=True, exist_ok=True)

    if args.download:
        if not args.repo:
            parser.error("--download requires --repo <owner/name>")
        print(f"Downloading model files into {models_root} (resumable)...")
        _download(models_root, args.repo, args.revision)
    if args.copy_from:
        print(f"Copying model files from {args.copy_from} into {models_root}...")
        _copy_from(models_root, args.copy_from.resolve())

    print()
    issues = _print_report(models_root, args.manifest, full=True)
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
