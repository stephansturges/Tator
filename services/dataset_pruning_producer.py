"""Small producer manifests for pruning; never deserialize a full DQE result."""
from pathlib import Path
import json


def read_summary(path: Path, *, max_bytes=8 * 1024 * 1024):
    """Read the existing first top-level summary with a strict byte bound.

    Current DQE publications put summary first. Unknown layouts fail closed and
    require a small producer manifest; scanning every object is not a fallback.
    """
    decoder = json.JSONDecoder()
    prefix = b""
    with Path(path).open("rb") as handle:
        while len(prefix) < max_bytes:
            chunk = handle.read(min(64 * 1024, max_bytes - len(prefix)))
            if not chunk:
                break
            prefix += chunk
            try:
                text = prefix.decode("utf-8")
            except UnicodeDecodeError:
                continue
            start = text.find('"summary"')
            if start < 0:
                continue
            if text[:start].strip() != "{":
                raise ValueError("DQE result needs a bounded producer summary")
            colon = text.find(":", start + len('"summary"'))
            if colon < 0:
                continue
            value_start = colon + 1
            while value_start < len(text) and text[value_start].isspace():
                value_start += 1
            try:
                value, _ = decoder.raw_decode(text, value_start)
                if not isinstance(value, dict):
                    raise ValueError("Invalid DQE producer summary")
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("DQE producer summary unavailable within bounded read")
