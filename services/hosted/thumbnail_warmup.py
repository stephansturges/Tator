"""Make the grid thumbnails of images that have none, in the background.

An image added through the browser gets its thumbnail while it uploads. An
image added by a migration import does not, so the first person to scroll a
large imported dataset waited for every card. This walks the images once after
start-up, in the order the grid shows them, one at a time: the other thumbnail
slots stay free for people who are looking at the grid. Thumbnails are a
disposable cache, so nothing here changes an image, an annotation or a version.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time

from .thumbnails import DEFAULT_THUMBNAIL_SIZE

_log = logging.getLogger(__name__)
_PAGE = 2000


def warm_missing_thumbnails(store, thumbnails, *, stop: threading.Event, delay: float = 5.0,
                            pause: float = 0.002, size: int = DEFAULT_THUMBNAIL_SIZE) -> threading.Thread:
    """Start the walk and return its thread. ``stop`` ends it at the next image."""

    def digests(after):
        with store.read_connection() as con:
            return con.execute(
                "SELECT i.created_at,i.id,i.media_hash FROM hosted_images i "
                "WHERE (i.created_at,i.id)>(?,?) AND i.id NOT IN (SELECT image_id FROM hosted_archived_images) "
                "ORDER BY i.created_at,i.id LIMIT ?", (*after, _PAGE)).fetchall()

    def work() -> None:
        # A process that fails to start (a second instance on one state
        # directory) has gone before any work begins.
        if stop.wait(delay):
            return
        started, made, failed, seen, after = time.monotonic(), 0, 0, set(), (-1.0, "")
        try:
            while not stop.is_set():
                rows = digests(after)
                if not rows:
                    break
                after = (rows[-1][0], rows[-1][1])
                for _created, _image, digest in rows:
                    if stop.is_set():
                        break
                    if digest in seen or thumbnails.path(digest, size).is_file():
                        continue
                    seen.add(digest)
                    try:
                        thumbnails.get(digest, size)
                        made += 1
                    except Exception:  # noqa: BLE001 - a cache; the first view retries and reports
                        failed += 1
                    # Leave room for requests between two thumbnails.
                    if stop.wait(pause):
                        break
        except (sqlite3.Error, OSError):
            _log.warning("Thumbnail warm-up stopped early; thumbnails are made on first view instead.", exc_info=True)
        if made or failed:
            _log.info("Thumbnail warm-up: %d made, %d not made, in %.0f s.", made, failed, time.monotonic() - started)

    thread = threading.Thread(target=work, name="hosted-thumbnail-warmup", daemon=True)
    thread.start()
    return thread
