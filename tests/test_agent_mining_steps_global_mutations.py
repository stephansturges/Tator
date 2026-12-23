import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from localinferenceapi import (  # noqa: E402
    _stable_sample_ids,
)


def test_stable_sample_ids_deterministic_and_capped():
    ids = list(range(1, 101))
    a = _stable_sample_ids(ids, cap=10, seed=42, salt="x")
    b = _stable_sample_ids(ids, cap=10, seed=42, salt="x")
    c = _stable_sample_ids(ids, cap=10, seed=43, salt="x")
    assert a == b
    assert len(a) == 10
    assert a != c
