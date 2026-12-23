"""Saved fine-tuned SAM3 checkpoints offered for model selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from utils.io import _path_is_within_root_impl


def _path_has_symlink_component(path: Path) -> bool:
    candidate = path if path.is_absolute() else path.absolute()
    checks = [candidate]
    checks.extend(candidate.parents)
    for component in checks:
        if component == component.parent:
            continue
        if component.is_symlink():
            return True
    return False


def _safe_path_mtime_impl(path: Path) -> float:
    if path.is_symlink():
        return 0.0
    try:
        return path.stat().st_mtime
    except Exception:
        return 0.0


def _describe_run_dir_impl(run_dir: Path) -> Dict[str, Any]:
    run_root = run_dir.resolve()
    checkpoints_dir = run_dir / "checkpoints"
    marker_path = run_dir / ".promoted"
    checkpoints: List[Dict[str, Any]] = []
    if checkpoints_dir.exists() and not checkpoints_dir.is_symlink():
        checkpoints_root = checkpoints_dir.resolve()
        if not _path_is_within_root_impl(checkpoints_root, run_root):
            checkpoints_root = None
    else:
        checkpoints_root = None
    if checkpoints_root is not None:
        for ckpt in sorted(
            checkpoints_dir.iterdir(),
            key=_safe_path_mtime_impl,
            reverse=True,
        ):
            if ckpt.is_symlink():
                continue
            if ckpt.is_file():
                try:
                    if not _path_is_within_root_impl(ckpt.resolve(strict=True), checkpoints_root):
                        continue
                    checkpoints.append(
                        {
                            "file": ckpt.name,
                            "path": str(ckpt),
                            "size_bytes": ckpt.stat().st_size,
                        }
                    )
                except Exception:
                    continue
    return {
        "id": run_dir.name,
        "path": str(run_dir),
        "checkpoints": checkpoints,
        "promoted": marker_path.exists() and not marker_path.is_symlink(),
    }


def _list_sam3_runs_impl(*, job_root: Path, dataset_root: Path) -> List[Dict[str, Any]]:
    """Describe the run folders under ``job_root``; read-only."""
    root = job_root
    if _path_has_symlink_component(root):
        return []
    if not root.exists():
        return []
    try:
        root_resolved = root.resolve()
    except Exception:
        return []
    dataset_root_resolved = dataset_root.resolve(strict=False)
    runs: List[Dict[str, Any]] = []
    for child in sorted(root.iterdir(), key=_safe_path_mtime_impl, reverse=True):
        if child.is_symlink():
            continue
        try:
            run_dir = child.resolve()
        except Exception:
            continue
        if not _path_is_within_root_impl(run_dir, root_resolved):
            continue
        if not run_dir.is_dir():
            continue
        if run_dir == dataset_root_resolved or run_dir.name.lower() == "datasets":
            continue
        try:
            runs.append(_describe_run_dir_impl(run_dir))
        except Exception:
            continue
    return runs
