"""Tests for the separately shipped model manifest and restore checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from m5svc.model_files import fast_check, full_verify, format_issues, sha256_file


def _write_manifest(tmp_path: Path, payload: bytes) -> tuple[Path, Path]:
    root = tmp_path / "models"
    target = root / "m" / "model.safetensors"
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)
    manifest = {
        "files": [
            {
                "path": "m/model.safetensors",
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "member": "m",
                "dtype": "float16",
            }
        ]
    }
    manifest_path = tmp_path / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest_path


def test_fast_check_and_full_verify(tmp_path: Path) -> None:
    root, manifest = _write_manifest(tmp_path, b"abc123")
    assert fast_check(root, manifest) == []
    assert full_verify(root, manifest) == []
    assert sha256_file(root / "m" / "model.safetensors") == hashlib.sha256(b"abc123").hexdigest()


def test_missing_and_wrong_size_are_reported(tmp_path: Path) -> None:
    root, manifest = _write_manifest(tmp_path, b"abc123")
    target = root / "m" / "model.safetensors"
    target.write_bytes(b"short")
    issues = fast_check(root, manifest)
    assert [i.kind for i in issues] == ["SIZE"]
    assert "SIZE" in format_issues(issues)

    target.unlink()
    issues = fast_check(root, manifest)
    assert [i.kind for i in issues] == ["MISSING"]
    assert "MODELS.md" in format_issues(issues)


def test_corrupt_file_is_reported(tmp_path: Path) -> None:
    root, manifest = _write_manifest(tmp_path, b"abc123")
    (root / "m" / "model.safetensors").write_bytes(b"abc124")
    issues = full_verify(root, manifest)
    assert [i.kind for i in issues] == ["CORRUPT"]
