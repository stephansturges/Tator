"""Bounded, automatic upkeep for a hosted server that runs for months.

One daemon thread, started and stopped with the application, wakes every few
minutes and does small, independent chores. Each chore is cheap, logged and
isolated: a failure is recorded and the next chore still runs. Requests never
wait for it; database work uses short transactions and never removes history
(annotation versions, submissions, reviews, receipts, events, snapshots).

What it bounds:

* the SQLite write-ahead log (passive checkpoints; the writers' journal size
  limit then truncates it) and query-planner statistics (``PRAGMA optimize``);
* expired sign-in sessions, old login attempts and expired editor leases;
* leftovers of interrupted work: artifact staging files, half-written
  thumbnails, materialized export downloads, recovery backup downloads after
  their download window, and finished heavy-job workspaces (each holds a copy
  of its images and models);
* free disk space: uploads and new heavy jobs are refused, with a sentence,
  before the database's disk runs out; saves are never refused for space.
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

from .errors import DomainError

log = logging.getLogger("tator.hosted.maintenance")

DAY = 86400.0
GIB = 1024 ** 3


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value >= 0 else default


def _age(path: Path, now: float) -> float:
    try:
        return now - path.lstat().st_mtime
    except OSError:
        return 0.0


def _newest_mtime(path: Path, depth: int = 2) -> float:
    """Newest modification time of a directory and its entries, shallowly."""
    newest = path.lstat().st_mtime
    if depth <= 0:
        return newest
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        newest = max(newest, _newest_mtime(Path(entry.path), depth - 1))
                    else:
                        newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    continue
    except OSError:
        pass
    return newest


def _remove(path: Path) -> int:
    """Remove a file or a directory tree that is not a symlink; return bytes freed."""
    freed = 0
    try:
        if path.is_symlink() or not path.is_dir():
            freed = path.lstat().st_size
            path.unlink()
            return freed
        for parent, _dirs, files in os.walk(path):
            for name in files:
                try:
                    facts = os.lstat(os.path.join(parent, name))
                    # A hard link shared with the artifact store frees nothing.
                    if facts.st_nlink <= 1:
                        freed += facts.st_size
                except OSError:
                    pass
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    return freed


class Maintenance:
    """Periodic upkeep and the free-disk guard for one hosted state directory."""

    def __init__(self, store, root: str | Path, *, interval: float | None = None,
                 clock: Callable[[], float] = time.time,
                 native_roots: Callable[[], Iterable[str | Path]] | None = None,
                 reserve_bytes: int | None = None, artifacts=None) -> None:
        self.store, self.root, self.clock = store, Path(root), clock
        self.artifacts = artifacts
        self.export_days = _env_float("TATOR_HOSTED_EXPORT_DAYS", 14)
        self.interval = interval if interval is not None else _env_float("TATOR_HOSTED_MAINTENANCE_SECONDS", 300)
        reserve = reserve_bytes if reserve_bytes is not None else _env_float("TATOR_HOSTED_DISK_RESERVE_GB", 5) * GIB
        self.reserve_bytes = int(reserve)
        self.native_roots = native_roots or (lambda: ())
        self.recovery_days = _env_float("TATOR_HOSTED_RECOVERY_DOWNLOAD_DAYS", 7)
        self.workspace_days = _env_float("TATOR_HOSTED_WORKSPACE_DAYS", 3)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._disk: dict = {}
        self._disk_at = 0.0
        self._disk_guard = threading.Lock()
        self._optimized_at = 0.0
        self.last_run: dict = {}

    # ----------------------------------------------------------------- disk
    def disk(self, *, fresh: bool = False) -> dict:
        """Free space on the state directory's disk; one statvfs every few seconds."""
        now = time.monotonic()
        with self._disk_guard:
            if fresh or not self._disk or now - self._disk_at > 5:
                usage = shutil.disk_usage(self.root)
                state = ("critical" if usage.free < self.reserve_bytes
                         else "low" if usage.free < 2 * self.reserve_bytes else "ok")
                self._disk = {"free_bytes": usage.free, "total_bytes": usage.total,
                              "reserve_bytes": self.reserve_bytes, "state": state}
                self._disk_at = now
            return dict(self._disk)

    def require_space(self, what: str) -> None:
        """Refuse new bulk data while the state disk is inside its reserve."""
        disk = self.disk()
        if disk["state"] == "critical":
            raise DomainError("disk_space_low", 507,
                f"The server's disk is almost full ({disk['free_bytes'] / GIB:.1f} GB free; "
                f"{self.reserve_bytes / GIB:.0f} GB is kept for saving annotations), so {what} is paused. "
                "Saving annotations still works. An administrator needs to free space on the server.")

    # ----------------------------------------------------------------- loop
    def start(self) -> None:
        if self._thread is not None or self.interval <= 0:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="hosted-maintenance")
        self._thread.start()

    def stop(self, timeout: float = 10) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)

    def _loop(self) -> None:
        # A short first delay lets startup finish before the first sweep.
        delay = min(30.0, self.interval)
        while not self._stop.wait(delay):
            self.run_once()
            delay = self.interval

    def run_once(self) -> dict:
        started = time.monotonic()
        report: dict = {"at": self.clock(), "errors": {}}
        for name, chore in (("database", self._database), ("records", self._records),
                            ("files", self._files), ("exports", self._exports), ("workspaces", self._workspaces),
                            ("disk", self._check_disk)):
            if self._stop.is_set() and name != "disk":
                break
            begun = time.monotonic()
            try:
                report[name] = chore()
            except Exception as error:  # noqa: BLE001 - upkeep must never stop the server
                report["errors"][name] = f"{type(error).__name__}: {error}"
                log.warning("hosted maintenance %s failed: %s", name, error)
            report.setdefault("seconds", {})[name] = round(time.monotonic() - begun, 3)
        report["total_seconds"] = round(time.monotonic() - started, 3)
        self.last_run = report
        removed = (sum(report.get("records", {}).values()) + report.get("files", {}).get("files", 0)
                   + report.get("exports", {}).get("exports", 0) + report.get("workspaces", {}).get("workspaces", 0))
        if removed or report["errors"] or report["total_seconds"] > 5:
            log.info("hosted maintenance: %s", report)
        return report

    # -------------------------------------------------------------- chores
    def _database(self) -> dict:
        result = {}
        con = sqlite3.connect(str(self.store.path), timeout=1, isolation_level=None)
        try:
            # Passive: never waits for readers or blocks writers.
            busy, log_frames, checkpointed = con.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            result.update(wal_frames=log_frames, wal_checkpointed=checkpointed)
            now = time.monotonic()
            if now - self._optimized_at > 6 * 3600 or not self._optimized_at:
                con.execute("PRAGMA busy_timeout=2000")
                con.execute("PRAGMA optimize=0x10002" if not self._optimized_at else "PRAGMA optimize")
                self._optimized_at = now
                result["optimized"] = 1
        finally:
            con.close()
        wal = Path(str(self.store.path) + "-wal")
        result["wal_bytes"] = wal.stat().st_size if wal.exists() else 0
        return result

    def _records(self) -> dict:
        """Remove expired credentials and leases; history tables are never touched."""
        now = self.clock()
        chores = (
            ("sessions", "hosted_sessions", "expires_at<?", (now - DAY,)),
            # Invitation links are not swept: there is at most one per user
            # (a new link replaces the old), and an expired, unused one is
            # how the people list shows a never-accepted invitation.
            ("auth_attempts", "hosted_auth_attempts", "at<?", (now - DAY,)),
            # A lease row is dropped by an ordinary release too; generations
            # live on the image row, so removing an expired lease is safe.
            ("editor_leases", "hosted_editor_leases", "expires_at<?", (now - 3600,)),
        )
        removed = {}
        for name, table, where, parameters in chores:
            total = 0
            while True:
                with self.store.transaction() as con:
                    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                        break
                    count = con.execute(f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {where} LIMIT 2000)",
                                        parameters).rowcount
                total += count
                if count < 2000 or self._stop.is_set():
                    break
            removed[name] = total
        return removed

    def _exports(self) -> dict:
        """Remove the stored archive of a dataset export once it is old.

        Every prepared export is kept in the artifact store so its download
        can be retried; for a large dataset that is tens of gigabytes each,
        for ever. The archive is removed after ``TATOR_HOSTED_EXPORT_DAYS``
        (``0`` keeps every archive). The export record stays as history; its
        download then says to prepare the export again. An archive that
        something else still references is kept.
        """
        removed = {"exports": 0, "bytes": 0}
        if self.artifacts is None or self.export_days <= 0:
            return removed
        cutoff = self.clock() - self.export_days * DAY
        with self.store.read_connection() as con:
            if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_exports'").fetchone():
                return removed
            rows = con.execute(
                "SELECT e.id,e.sha256,e.size_bytes FROM hosted_exports e WHERE e.created_at<? AND EXISTS("
                "SELECT 1 FROM hosted_artifact_references r WHERE r.kind='export' AND r.owner_id=e.id) "
                "ORDER BY e.created_at LIMIT 20", (cutoff,)).fetchall()

        def referenced(digest: str) -> bool:
            with self.store.read_connection() as con:
                return con.execute("SELECT 1 FROM hosted_artifact_references WHERE sha256=? LIMIT 1", (digest,)).fetchone() is not None

        for export_id, digest, size in rows:
            if self._stop.is_set():
                break
            # Lock order: artifact store, then SQLite.
            with self.artifacts.exclusive():
                with self.store.transaction() as con:
                    con.execute("DELETE FROM hosted_artifact_references WHERE kind='export' AND owner_id=?", (export_id,))
                if self.artifacts.delete_unreferenced(digest, is_referenced=referenced):
                    removed["bytes"] += int(size)
            removed["exports"] += 1
        return removed

    def _files(self) -> dict:
        now = self.clock()
        freed = {"files": 0, "bytes": 0}

        def sweep(directory: Path, predicate: Callable[[Path], bool]) -> None:
            if not directory.is_dir() or directory.is_symlink():
                return
            for path in directory.iterdir():
                if predicate(path):
                    freed["bytes"] += _remove(path)
                    freed["files"] += 1

        # Interrupted artifact writes (a completed object is linked into blobs/).
        sweep(self.root / "artifacts" / ".staging", lambda p: _age(p, now) > DAY)
        # Materialized exports are deleted after each response; these are leftovers.
        sweep(self.root / "downloads", lambda p: _age(p, now) > DAY)
        # Recovery backups are prepared for download, not kept on the server.
        sweep(self.root / "recovery", lambda p: _age(p, now) > (self.recovery_days * DAY if p.name.endswith(".tar.age") else DAY))
        thumbnails = self.root / "derived" / "thumbnails"
        if thumbnails.is_dir():
            from .media import MEDIA_VIEW_POLICY
            from .thumbnails import THUMBNAIL_VERSION
            # Thumbnails of a previous rendering or media policy are never served again.
            sweep(thumbnails, lambda p: p.name != THUMBNAIL_VERSION and _age(p, now) > DAY)
            sweep(thumbnails / THUMBNAIL_VERSION, lambda p: p.name != MEDIA_VIEW_POLICY and _age(p, now) > DAY)
            current = thumbnails / THUMBNAIL_VERSION / MEDIA_VIEW_POLICY
            if current.is_dir():
                for shard in current.iterdir():
                    sweep(shard, lambda p: p.name.startswith(".thumb-") and _age(p, now) > 3600)
        return freed

    def _workspaces(self) -> dict:
        """Remove finished heavy-job workspaces (copies of images and models).

        A workspace is kept while any publication from its root is pending and
        for several days after its last write, so a running job (bounded by
        its own timeout) and a just-finished one are never touched. Published
        results live in the artifact store, not here.
        """
        now = self.clock()
        freed = {"workspaces": 0, "bytes": 0}
        roots = {Path(root) for root in self.native_roots()}
        pending: set[str] = set()
        with self.store.read_connection() as con:
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_tool_analysis'").fetchone():
                rows = con.execute("SELECT native_root,state FROM hosted_tool_analysis").fetchall()
                roots.update(Path(row[0]) for row in rows)
                pending = {str(row[0]) for row in rows if row[1] not in {"complete", "failed", "cancelled", "interrupted"}}
        for root in roots:
            if str(root) in pending or not root.is_dir() or root.is_symlink():
                continue
            for path in root.iterdir():
                if not path.name.startswith("native-") or path.is_symlink() or not path.is_dir():
                    continue
                try:
                    idle = now - _newest_mtime(path)
                except OSError:
                    continue
                if idle > self.workspace_days * DAY:
                    freed["bytes"] += _remove(path)
                    freed["workspaces"] += 1
        return freed

    def _check_disk(self) -> dict:
        disk = self.disk(fresh=True)
        if disk["state"] != "ok":
            log.warning("hosted state disk is %s: %.1f GB free, reserve %.1f GB",
                        disk["state"], disk["free_bytes"] / GIB, disk["reserve_bytes"] / GIB)
        return {"free_bytes": disk["free_bytes"], "state": disk["state"]}
