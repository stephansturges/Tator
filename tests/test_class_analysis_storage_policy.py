from pathlib import Path

import pytest

from services.class_analysis_storage_policy import (
    DEFAULT_GENERATED_DATA_BUDGET_BYTES,
    StoragePolicyError,
    read_generated_data_budget,
    write_generated_data_budget,
)


def test_policy_defaults_and_persists_atomically(tmp_path: Path) -> None:
    path = tmp_path / "storage_policy.json"
    assert read_generated_data_budget(
        path, default_bytes=DEFAULT_GENERATED_DATA_BUDGET_BYTES
    ) == DEFAULT_GENERATED_DATA_BUDGET_BYTES
    write_generated_data_budget(path, 75 * 1024**3)
    assert read_generated_data_budget(
        path, default_bytes=DEFAULT_GENERATED_DATA_BUDGET_BYTES
    ) == 75 * 1024**3
    assert not list(tmp_path.glob("*.tmp"))


def test_policy_rejects_sub_gibibyte_budget(tmp_path: Path) -> None:
    with pytest.raises(StoragePolicyError, match="out_of_range"):
        write_generated_data_budget(tmp_path / "policy.json", 1024)
