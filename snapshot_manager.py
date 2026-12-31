"""Timestamped local .zip snapshot backup & verified one-click restore manager."""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

MANIFEST_NAME = "manifest.json"
DEFAULT_FILES = (
    "jugnu_history.json",
    "jugnu_settings.json",
    "bookmarks.json",
    "memories.json",
    "snippets.json",
    "prompts_library.json",
    "jugnu_tasks.json",
    "personas.json",
    "scratchpad.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_safe_member(name: str) -> bool:
    norm = os.path.normpath(name)
    return bool(name) and not os.path.isabs(name) and not norm.startswith("..") and "/" not in name and "\\" not in name


def create_snapshot(
    base_dir: str = ".",
    snapshot_dir: str = "snapshots",
    files: Optional[Iterable[str]] = None,
    label: str = "snapshot",
) -> str:
    """Bundle existing local JSON/data files into a timestamped .zip with SHA-256 manifest."""
    os.makedirs(snapshot_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    zip_path = os.path.join(snapshot_dir, f"{label}_{ts}.zip")
    manifest: Dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat(), "files": {}}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in (files or DEFAULT_FILES):
            if not _is_safe_member(fname):
                continue
            full = os.path.join(base_dir, fname)
            if not os.path.isfile(full):
                continue
            with open(full, "rb") as f:
                data = f.read()
            zf.writestr(fname, data)
            manifest["files"][fname] = {"sha256": _sha256_bytes(data), "size": len(data)}
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))
    return zip_path


def verify_snapshot(zip_path: str) -> Dict[str, Any]:
    """Verify snapshot archive structure, safe paths, and SHA-256 checksums."""
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"Snapshot not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        if MANIFEST_NAME not in zf.namelist():
            raise ValueError("Invalid snapshot: missing manifest.json.")
        manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError("Invalid snapshot manifest: 'files' must be an object.")
        for fname, meta in files.items():
            if not _is_safe_member(fname):
                raise ValueError(f"Unsafe path in snapshot manifest: {fname}")
            if fname not in zf.namelist():
                raise ValueError(f"Missing file in snapshot archive: {fname}")
            expected = meta.get("sha256") if isinstance(meta, dict) else None
            actual = _sha256_bytes(zf.read(fname))
            if not expected or expected != actual:
                raise ValueError(f"Checksum mismatch for '{fname}'.")
    return manifest


def restore_snapshot(zip_path: str, base_dir: str = ".") -> List[str]:
    """Verify snapshot integrity first, then atomically restore all archived files."""
    manifest = verify_snapshot(zip_path)
    os.makedirs(base_dir, exist_ok=True)
    restored: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for fname in manifest["files"]:
            data = zf.read(fname)
            target = os.path.join(base_dir, fname)
            tmp = f"{target}.tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, target)
            restored.append(fname)
    return restored


def list_snapshots(snapshot_dir: str = "snapshots") -> List[str]:
    """List .zip snapshots newest-first."""
    if not os.path.isdir(snapshot_dir):
        return []
    paths = [os.path.join(snapshot_dir, n) for n in os.listdir(snapshot_dir) if n.endswith(".zip")]
    return sorted(paths, key=os.path.getmtime, reverse=True)


def prune_snapshots(snapshot_dir: str = "snapshots", keep: int = 5) -> int:
    """Remove oldest snapshots keeping only the latest `keep` archives."""
    removed = 0
    for old in list_snapshots(snapshot_dir)[max(0, keep):]:
        try:
            os.remove(old)
            removed += 1
        except OSError:
            pass
    return removed
