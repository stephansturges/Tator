"""Which release this process runs.

``VERSION`` holds the number, raised by hand for each release. ``git archive``
writes the commit and its date into ``RELEASE_COMMIT`` (see ``.gitattributes``);
in a plain checkout that file keeps its placeholder and the build is unknown.
Both are read once: a later switch of the release directory changes nothing
for a running process.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_release(root: Path = ROOT) -> dict:
    version = (root / "VERSION").read_text().strip()
    built = re.fullmatch(r"([0-9a-f]{40,64}) (\d{4}-\d{2}-\d{2})", (root / "RELEASE_COMMIT").read_text().strip())
    if not built:
        return {"version": version, "build": None, "label": f"Version {version} · development"}
    released = date.fromisoformat(built[2])
    return {"version": version, "build": built[1],
            "label": f"Version {version} · {built[1][:7]} · released {released.day} {released:%b %Y}"}


def stamp_page(html: str, release: dict) -> str:
    """Tell a page which release served it (see hosted_health.js)."""
    value = json.dumps(release).replace("<", "\\u003c")
    return html.replace("<head>", f"<head><script>window.TatorRelease={value};</script>", 1)
