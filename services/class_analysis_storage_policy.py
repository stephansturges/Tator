"""Persistent generated-data budget."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Mapping


STORAGE_POLICY_SCHEMA = "class-analysis-storage-policy-v1"
DEFAULT_GENERATED_DATA_BUDGET_BYTES = 50 * 1024**3
MIN_GENERATED_DATA_BUDGET_BYTES = 1 * 1024**3
MAX_GENERATED_DATA_BUDGET_BYTES = 4096 * 1024**3


class StoragePolicyError(RuntimeError):
    """Invalid or unsafe generated-data policy state."""


def normalize_generated_data_budget(value: Any) -> int:
    if isinstance(value, bool):
        raise StoragePolicyError("class_analysis_storage_budget_invalid")
    try:
        budget = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StoragePolicyError("class_analysis_storage_budget_invalid") from exc
    if not MIN_GENERATED_DATA_BUDGET_BYTES <= budget <= MAX_GENERATED_DATA_BUDGET_BYTES:
        raise StoragePolicyError("class_analysis_storage_budget_out_of_range")
    return budget


def read_generated_data_budget(path: Path | str, *, default_bytes: int) -> int:
    policy_path = Path(path)
    default = normalize_generated_data_budget(default_bytes)
    if not policy_path.exists():
        return default
    if policy_path.is_symlink() or not policy_path.is_file():
        raise StoragePolicyError("class_analysis_storage_policy_path_unsafe")
    try:
        payload = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoragePolicyError("class_analysis_storage_policy_invalid") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != STORAGE_POLICY_SCHEMA:
        raise StoragePolicyError("class_analysis_storage_policy_invalid")
    return normalize_generated_data_budget(payload.get("max_bytes"))


def write_generated_data_budget(path: Path | str, max_bytes: Any) -> dict[str, Any]:
    policy_path = Path(path)
    budget = normalize_generated_data_budget(max_bytes)
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    if policy_path.parent.is_symlink() or policy_path.is_symlink():
        raise StoragePolicyError("class_analysis_storage_policy_path_unsafe")
    payload = {"schema": STORAGE_POLICY_SCHEMA, "max_bytes": budget}
    temporary = policy_path.with_name(f".{policy_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, policy_path)
        descriptor = os.open(str(policy_path.parent), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return payload
