"""Fast model-presence checks and full SHA-256 verification against models_manifest.json."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from m5svc.config import MODELS_ROOT, SERVICE_ROOT

MANIFEST_PATH = SERVICE_ROOT / "models_manifest.json"
RESTORE_HINT = (
    "See MODELS.md -> Restore options, then run "
    "`python scripts/restore_models.py --verify`."
)


@dataclass(frozen=True)
class ModelIssue:
    """A missing, incorrectly sized, or corrupt model file."""

    kind: str  # "MISSING" | "SIZE" | "CORRUPT"
    path: str
    expected: int
    actual: int | None = None

    def describe(self) -> str:
        if self.kind == "MISSING":
            return f"MISSING {self.path} (expected {_mb(self.expected)})"
        if self.kind == "SIZE":
            return (
                f"SIZE    {self.path} (expected {_mb(self.expected)}, "
                f"found {_mb(self.actual or 0)})"
            )
        return f"CORRUPT {self.path} (sha256 mismatch, expected {_mb(self.expected)})"


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MB"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load the tracked manifest or raise a clear error."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Model manifest not found: {path}. "
            "This repository is incomplete; see MODELS.md."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_files(manifest: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield per-file manifest entries (path is relative to MODELS_ROOT)."""
    for entry in manifest.get("files", []):
        if not entry.get("path"):
            raise ValueError("models_manifest.json entry has no 'path'")
        yield entry


def fast_check(
    models_root: Path = MODELS_ROOT,
    manifest_path: Path = MANIFEST_PATH,
) -> list[ModelIssue]:
    """Check file presence and sizes only (safe during API startup)."""
    manifest = load_manifest(manifest_path)
    issues: list[ModelIssue] = []
    for entry in manifest_files(manifest):
        rel = str(entry["path"])
        expected = int(entry["size"])
        target = models_root / rel
        if not target.is_file():
            issues.append(ModelIssue("MISSING", rel, expected))
            continue
        actual = target.stat().st_size
        if actual != expected:
            issues.append(ModelIssue("SIZE", rel, expected, actual))
    return issues


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream a file through SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def full_verify(
    models_root: Path = MODELS_ROOT,
    manifest_path: Path = MANIFEST_PATH,
) -> list[ModelIssue]:
    """Check presence, size, and SHA-256 for every manifest file."""
    manifest = load_manifest(manifest_path)
    issues: list[ModelIssue] = []
    for entry in manifest_files(manifest):
        rel = str(entry["path"])
        expected = int(entry["size"])
        target = models_root / rel
        if not target.is_file():
            issues.append(ModelIssue("MISSING", rel, expected))
            continue
        actual = target.stat().st_size
        if actual != expected:
            issues.append(ModelIssue("SIZE", rel, expected, actual))
            continue
        if sha256_file(target) != str(entry["sha256"]).lower():
            issues.append(ModelIssue("CORRUPT", rel, expected, actual))
    return issues


def format_issues(issues: list[ModelIssue], *, full: bool = False) -> str:
    """Render a clear, copy-friendly failure message."""
    checked = "SHA-256" if full else "existence/size"
    lines = [
        f"Model files are not ready ({len(issues)} problem(s), checked {checked}).",
    ]
    lines.extend("  " + issue.describe() for issue in issues)
    lines.append(RESTORE_HINT)
    return "\n".join(lines)


def require_models(
    models_root: Path = MODELS_ROOT,
    manifest_path: Path = MANIFEST_PATH,
) -> None:
    """Raise RuntimeError with restore instructions if any file is missing/mis-sized."""
    try:
        issues = fast_check(models_root, manifest_path)
    except FileNotFoundError as exc:
        raise RuntimeError(str(exc)) from exc
    if issues:
        raise RuntimeError(format_issues(issues))
