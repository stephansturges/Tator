"""Encrypted recovery archives and frozen canonical dataset exports.

Full recovery archives always use external age. Tests may inject an explicit
transport double; the production default never falls back to plaintext.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Iterable, Mapping

from .artifacts import (
    CHUNK_SIZE, ArtifactError, ArtifactRef, ArtifactStore, fsync_directory,
    hash_stream, open_regular, validate_digest,
)

FORMAT = "tator-hosted-recovery"
FORMAT_VERSION = 1


class BackupError(ValueError):
    pass


class _RecoveryTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive):
        # Reject extension/sparse headers BEFORE tarfile reads their claimed
        # bodies. Otherwise a malicious PAX/longname header can force an
        # unbounded allocation before member-level validation is reached.
        if self.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
            raise BackupError("Recovery archives permit ordinary regular members only; extended headers are forbidden.")
        safe_archive_path(self.name)
        return super()._proc_member(archive)


@dataclass(frozen=True)
class RestoreLimits:
    max_manifest_bytes: int = 32 * 1024 * 1024
    max_files: int = 1_000_000
    max_file_bytes: int = 1024 ** 4
    max_total_bytes: int = 8 * 1024 ** 4


@dataclass(frozen=True)
class BackupResult:
    path: Path
    sha256: str
    size_bytes: int
    artifact_count: int
    database_sha256: str


@dataclass(frozen=True)
class RestoreResult:
    root: Path
    database_path: Path
    artifacts_root: Path
    artifact_count: int
    source_database_sha256: str
    metadata: dict


@dataclass(frozen=True)
class ExportEntry:
    path: str
    artifact: ArtifactRef | None = None
    data: bytes | None = None


def safe_archive_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise BackupError("Invalid archive member path.")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise BackupError("Archive paths must be normalized relative paths.")
    if ":" in path.parts[0] or len(value.encode("utf-8")) > 4096:
        raise BackupError("Invalid archive member path.")
    return value


class AgeTool:
    """Invoke age without shell expansion; keys never enter archive metadata."""

    def __init__(self, executable: str = "age"):
        self.executable = executable

    def check_available(self) -> str:
        resolved = shutil.which(self.executable)
        if not resolved:
            raise BackupError("age is required for encrypted recovery backups; no plaintext fallback is available.")
        try:
            result = subprocess.run([resolved, "--version"], capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise BackupError("age could not be started.") from error
        return result.stdout.strip() or result.stderr.strip()

    def encrypt_stream(self, recipient: str, output: BinaryIO,
                       write_archive: Callable[[BinaryIO], None]) -> None:
        self.check_available()
        if not isinstance(recipient, str) or not recipient.strip() or recipient.startswith("-") or "\n" in recipient or "\r" in recipient:
            raise BackupError("A valid age recipient is required.")
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [self.executable, "--encrypt", "--recipient", recipient],
                stdin=subprocess.PIPE, stdout=output, stderr=errors,
            )
            try:
                assert process.stdin is not None
                write_archive(process.stdin)
                process.stdin.close()
                code = process.wait()
                if code:
                    raise BackupError(self._failure(errors, "age encryption failed"))
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
            finally:
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()

    def decrypt_stream(self, identity: str | Path, archive: Path,
                       read_archive: Callable[[BinaryIO], None]) -> None:
        self.check_available()
        identity = Path(identity).absolute()
        with open_regular(archive) as encrypted, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [self.executable, "--decrypt", "--identity", str(identity)],
                stdin=encrypted, stdout=subprocess.PIPE, stderr=errors,
            )
            try:
                assert process.stdout is not None
                read_archive(process.stdout)
                # Consume to EOF before accepting: age authenticates the final
                # chunk even when tar has already reached its end marker.
                while process.stdout.read(CHUNK_SIZE):
                    pass
                code = process.wait()
                if code:
                    raise BackupError(self._failure(errors, "age decryption failed"))
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.wait()
                raise
            finally:
                if process.stdout:
                    process.stdout.close()

    @staticmethod
    def _failure(errors: BinaryIO, message: str) -> str:
        errors.seek(0)
        detail = errors.read(16 * 1024).decode("utf-8", errors="replace").strip()
        return f"{message}: {detail}" if detail else message


def _reference(value: object) -> ArtifactRef | str:
    if isinstance(value, (ArtifactRef, str)):
        return value
    # sqlite3.Row supports key lookup but is not a Mapping subclass.
    try:
        return ArtifactRef(value["sha256"], value["size_bytes"])  # type: ignore[index]
    except (TypeError, KeyError, IndexError) as error:
        raise BackupError("Artifact enumeration must return references, digests or sha256/size_bytes rows.") from error


def _integrity(connection: sqlite3.Connection) -> None:
    rows = [tuple(row) for row in connection.execute("PRAGMA integrity_check")]
    if rows != [("ok",)]:
        raise BackupError("SQLite integrity check failed.")
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise BackupError("SQLite foreign-key check failed.")


def _file_ref(path: Path) -> ArtifactRef:
    with open_regular(path) as stream:
        digest, size = hash_stream(stream)
    return ArtifactRef(digest, size)


def _publish_file(stage: Path, destination: Path) -> None:
    # Do not replace a prior recovery archive or follow a destination symlink.
    os.link(stage, destination, follow_symlinks=False)
    fsync_directory(destination.parent)


def _output_stage(destination: str | Path) -> tuple[Path, Path, int]:
    destination = Path(destination).absolute()
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise BackupError("Output parent must be an existing real directory.")
    if destination.exists() or destination.is_symlink():
        raise BackupError("Output already exists; choose a new filename.")
    fd, name = tempfile.mkstemp(prefix=".tator-output-", dir=destination.parent)
    return destination, Path(name), fd


class _HashingReader:
    """Read a pinned blob once, hashing what the archive actually receives."""

    def __init__(self, stream: BinaryIO):
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        self.digest.update(chunk)
        self.size += len(chunk)
        return chunk

    def check(self, expected: ArtifactRef) -> None:
        if self.stream.read(1) or self.size != expected.size_bytes or self.digest.hexdigest() != expected.sha256:
            raise BackupError("Artifact hash or size mismatch while writing the archive.")


def _tar_file(archive: tarfile.TarFile, name: str, source: Path, size: int,
              expected: ArtifactRef | None = None) -> None:
    info = tarfile.TarInfo(safe_archive_path(name))
    info.size = size
    info.mode = 0o600
    info.mtime = 0
    with open_regular(source) as stream:
        if expected is None:
            archive.addfile(info, stream)
            return
        reader = _HashingReader(stream)
        archive.addfile(info, reader)
        reader.check(expected)


def _link_pin(artifacts: ArtifactStore, reference: ArtifactRef | str, pins: Path) -> ArtifactRef:
    """Hard-link one stored blob into private pins without reading it.

    Runs under artifacts.exclusive(): O(1) per blob, so writers that need the
    lock wait for the capture only, not for gigabytes of hashing. The bytes
    are verified once, outside the lock, while the archive is written; blobs
    are immutable (0400) and a pin keeps the inode after GC removes the store
    entry.
    """
    digest = reference.sha256 if isinstance(reference, ArtifactRef) else reference
    target = pins / digest
    os.link(artifacts._path(digest), target, follow_symlinks=False)
    size = target.lstat().st_size
    if isinstance(reference, ArtifactRef) and size != reference.size_bytes:
        raise ArtifactError("Artifact hash or size mismatch.")
    return ArtifactRef(digest, size)


def _capture(database_path: str | Path, artifacts: ArtifactStore,
             references: Callable[[sqlite3.Connection], Iterable[object]],
             capture_root: Path) -> tuple[Path, ArtifactRef, dict[str, ArtifactRef]]:
    """Copy one consistent database into capture_root and hard-link its exact
    references into capture_root/pins, under the artifact lock (see
    create_encrypted_backup). Returns the copy, its reference and the pins."""
    pins = capture_root / "pins"
    pins.mkdir(mode=0o700)
    snapshot = capture_root / "database.sqlite3"
    pinned: dict[str, ArtifactRef] = {}
    with artifacts.exclusive():
        source_path = Path(database_path).absolute()
        if source_path.is_symlink() or not source_path.is_file():
            raise BackupError("Backup source must be an existing regular SQLite database.")
        with contextlib.closing(sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)) as source:
            with contextlib.closing(sqlite3.connect(snapshot)) as captured:
                # One step reads one consistent snapshot. A stepped copy
                # restarts whenever another connection commits, which on a
                # busy server can keep it (and this lock) going for ever.
                source.backup(captured, pages=-1)
                captured.commit()
                captured.row_factory = sqlite3.Row
                for value in references(captured):
                    reference = _reference(value)
                    digest = reference.sha256 if isinstance(reference, ArtifactRef) else validate_digest(reference)
                    previous = pinned.get(digest)
                    if previous is not None:
                        if isinstance(reference, ArtifactRef) and reference != previous:
                            raise BackupError("Conflicting artifact reference sizes.")
                        continue
                    pinned[digest] = _link_pin(artifacts, reference, pins)
    with contextlib.closing(sqlite3.connect(snapshot)) as captured:
        _integrity(captured)
    with open_regular(snapshot) as handle:
        os.fsync(handle.fileno())
    fsync_directory(capture_root)
    return snapshot, _file_ref(snapshot), pinned


def _manifest_bytes(database: ArtifactRef, pinned: Mapping[str, ArtifactRef], metadata: Mapping | None) -> bytes:
    manifest = {
        "format": FORMAT, "version": FORMAT_VERSION, "created_at": time.time(),
        "database": database.as_dict(),
        "artifacts": [ref.as_dict() for ref in sorted(pinned.values(), key=lambda ref: ref.sha256)],
        "metadata": dict(metadata or {}),
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _manifest(manifest, RestoreLimits())
    if len(manifest_bytes) > RestoreLimits().max_manifest_bytes:
        raise BackupError("Backup manifest exceeds the supported restore limit.")
    return manifest_bytes


def create_encrypted_backup(
    database_path: str | Path,
    artifacts: ArtifactStore,
    destination: str | Path,
    *,
    recipient: str,
    references: Callable[[sqlite3.Connection], Iterable[object]],
    age: AgeTool | None = None,
    metadata: Mapping | None = None,
) -> BackupResult:
    """Capture one consistent DB plus its immutable references, then encrypt.

    ``references`` MUST enumerate from the supplied captured connection, never
    the live DB. Include registered custom weights/configuration as well as media.
    Writers that introduce/remove references and GC must use artifacts.exclusive.

    The artifact lock covers only the database copy, the reference enumeration
    and O(1) hard-link pins. The integrity check, hashing and archive writing
    run after it is released, so uploads and approvals wait seconds rather than
    the whole backup. SQLite writers never wait: in WAL mode the one-step copy
    is an ordinary reader.
    """
    age = age or AgeTool()
    age.check_available()  # Fail before creating any plaintext capture.
    destination, encrypted_stage, fd = _output_stage(destination)
    capture_root: Path | None = None
    try:
        capture_root = Path(tempfile.mkdtemp(prefix="backup-", dir=artifacts.staging))
        snapshot, database, pinned = _capture(database_path, artifacts, references, capture_root)
        pins = capture_root / "pins"
        manifest_bytes = _manifest_bytes(database, pinned, metadata)

        def write_archive(stream: BinaryIO) -> None:
            # Fixed short member names need no extended headers. GNU's base-256
            # size field also supports custom weights larger than 8 GiB.
            with tarfile.open(fileobj=stream, mode="w|", format=tarfile.GNU_FORMAT) as archive:
                info = tarfile.TarInfo("manifest.json")
                info.size = len(manifest_bytes)
                info.mode = 0o600
                archive.addfile(info, io.BytesIO(manifest_bytes))
                _tar_file(archive, "database.sqlite3", snapshot, database.size_bytes)
                for ref in pinned.values():
                    _tar_file(archive, f"artifacts/{ref.sha256}", pins / ref.sha256, ref.size_bytes, ref)

        with os.fdopen(fd, "wb") as output:
            fd = -1
            age.encrypt_stream(recipient, output, write_archive)
            output.flush()
            os.fsync(output.fileno())
        encrypted = _file_ref(encrypted_stage)
        _publish_file(encrypted_stage, destination)
        return BackupResult(destination, encrypted.sha256, encrypted.size_bytes, len(pinned), database.sha256)
    finally:
        if fd >= 0:
            os.close(fd)
        encrypted_stage.unlink(missing_ok=True)
        fsync_directory(destination.parent)
        if capture_root is not None:
            shutil.rmtree(capture_root)
            fsync_directory(artifacts.staging)


SNAPSHOT_NAME = re.compile(r"^tator-snapshot-\d{8}T\d{6}Z$")


@dataclass(frozen=True)
class SnapshotResult:
    path: Path
    artifact_count: int
    artifact_bytes: int
    database_sha256: str
    database_bytes: int


def create_snapshot(
    database_path: str | Path,
    artifacts: ArtifactStore,
    output_dir: str | Path,
    *,
    references: Callable[[sqlite3.Connection], Iterable[object]],
    metadata: Mapping | None = None,
    keep: int = 1,
) -> SnapshotResult:
    """Capture a plaintext snapshot for pulling over SSH to another machine.

    Writes output_dir/tator-snapshot-<UTC>/ with manifest.json (the recovery
    archive manifest), database.sqlite3 and pins/<sha256>: hard links to the
    referenced blobs, so the snapshot costs one database copy of disk space
    and its blobs stay readable even if GC removes them meanwhile. Nothing is
    encrypted here: the copy travels over SSH, and a machine that pulls it
    keeps each blob once (see tools/hosted_backup_pull.py). After success,
    older snapshots this function named in output_dir are removed, so at most
    ``keep`` remain. output_dir must be on the artifact store's filesystem.
    """
    if type(keep) is not int or keep < 1:
        raise BackupError("keep must be at least 1.")
    root = Path(output_dir).absolute()
    if root.is_symlink() or not root.is_dir():
        raise BackupError("Snapshot directory must be an existing real directory.")
    if root.stat().st_dev != artifacts.blobs.stat().st_dev:
        raise BackupError("Snapshot directory must be on the same filesystem as the artifact store.")
    destination = root / time.strftime("tator-snapshot-%Y%m%dT%H%M%SZ", time.gmtime())
    if destination.exists() or destination.is_symlink():
        raise BackupError("A snapshot with this name already exists; try again in a second.")
    stage = Path(tempfile.mkdtemp(prefix=".tator-snapshot-", dir=root))
    try:
        _, database, pinned = _capture(database_path, artifacts, references, stage)
        manifest = stage / "manifest.json"
        with manifest.open("xb") as output:
            output.write(_manifest_bytes(database, pinned, metadata))
            output.flush()
            os.fsync(output.fileno())
        fsync_directory(stage)
        os.rename(stage, destination)
        fsync_directory(root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    older = sorted(path for path in root.iterdir()
                   if SNAPSHOT_NAME.fullmatch(path.name) and path.is_dir() and not path.is_symlink())
    for path in older[:max(len(older) - keep, 0)]:
        if path != destination:
            shutil.rmtree(path)
    return SnapshotResult(destination, len(pinned), sum(ref.size_bytes for ref in pinned.values()),
                          database.sha256, database.size_bytes)


def _manifest(value: object, limits: RestoreLimits) -> tuple[ArtifactRef, dict[str, ArtifactRef], dict]:
    if not isinstance(value, dict) or value.get("format") != FORMAT or value.get("version") != FORMAT_VERSION:
        raise BackupError("Unsupported recovery archive format.")
    try:
        database = ArtifactRef(**value["database"])
        rows = value["artifacts"]
        if not isinstance(rows, list) or len(rows) + 1 > limits.max_files:
            raise BackupError("Recovery archive file limit exceeded.")
        refs = {}
        for row in rows:
            ref = ArtifactRef(**row)
            if ref.sha256 in refs:
                raise BackupError("Duplicate artifact in recovery manifest.")
            refs[ref.sha256] = ref
        metadata = value.get("metadata", {})
        if not isinstance(metadata, dict):
            raise BackupError("Recovery metadata must be an object.")
    except (KeyError, TypeError, ArtifactError) as error:
        raise BackupError("Malformed recovery manifest.") from error
    values = [database, *refs.values()]
    if any(ref.size_bytes > limits.max_file_bytes for ref in values) or sum(ref.size_bytes for ref in values) > limits.max_total_bytes:
        raise BackupError("Recovery archive size limit exceeded.")
    return database, refs, metadata


def restore_encrypted_backup(
    archive_path: str | Path,
    destination_root: str | Path,
    *,
    identity: str | Path,
    restore_hook: Callable[[sqlite3.Connection, dict], None],
    age: AgeTool | None = None,
    database_name: str = "hosted.sqlite3",
    limits: RestoreLimits | None = None,
    artifact_cache: ArtifactStore | None = None,
) -> RestoreResult:
    """Verify/decrypt in isolation, revoke authority via hook, publish empty root.

    The mandatory hook must revoke sessions, auth links, editor leases; rotate
    installation identity; and reconcile interrupted jobs. Assignments/history
    remain. It runs before the new root becomes visible and inside a transaction.
    An optional immutable artifact cache can supply verified hard links on the
    same filesystem. Every archive member still passes through put_stream;
    cache reuse saves permanent copies, not archive authentication or hashing.
    """
    age = age or AgeTool()
    age.check_available()
    archive = Path(archive_path).absolute()
    return _restore(lambda read_archive: age.decrypt_stream(identity, archive, read_archive),
                    destination_root, restore_hook=restore_hook, database_name=database_name,
                    limits=limits, artifact_cache=artifact_cache)


MIRROR_BLOBS = "blobs"
MIRROR_SNAPSHOTS = "snapshots"
MIRROR_DATABASE = "database.sqlite3.gz"


def restore_mirror_snapshot(
    mirror_root: str | Path,
    snapshot: str,
    destination_root: str | Path,
    *,
    restore_hook: Callable[[sqlite3.Connection, dict], None],
    database_name: str = "hosted.sqlite3",
    limits: RestoreLimits | None = None,
    artifact_cache: ArtifactStore | None = None,
) -> RestoreResult:
    """Restore one snapshot of a pulled mirror (tools/hosted_backup_pull.py).

    The mirror holds blobs/<sha256> once each and snapshots/<name>/ with
    manifest.json and database.sqlite3.gz. Its files are streamed as the same
    tar an archive holds, through the same verification, hook and publication
    as restore_encrypted_backup: every blob and the database are hashed again.
    """
    import gzip
    import threading

    root = Path(mirror_root).absolute()
    if not SNAPSHOT_NAME.fullmatch(snapshot or ""):
        raise BackupError("Name a snapshot such as tator-snapshot-20260101T030000Z.")
    folder = root / MIRROR_SNAPSHOTS / snapshot
    try:
        manifest_bytes = (folder / "manifest.json").read_bytes()
        database, refs, _ = _manifest(json.loads(manifest_bytes), limits or RestoreLimits())
    except (OSError, ValueError) as error:
        raise BackupError(f"Snapshot {snapshot} is missing or unreadable in the mirror.") from error

    def source(read_archive: Callable[[BinaryIO], None]) -> None:
        read_fd, write_fd = os.pipe()
        failure: list[BaseException] = []

        def write() -> None:
            try:
                with os.fdopen(write_fd, "wb") as output, \
                        tarfile.open(fileobj=output, mode="w|", format=tarfile.GNU_FORMAT) as archive:
                    info = tarfile.TarInfo("manifest.json")
                    info.size, info.mode = len(manifest_bytes), 0o600
                    archive.addfile(info, io.BytesIO(manifest_bytes))
                    info = tarfile.TarInfo("database.sqlite3")
                    info.size, info.mode = database.size_bytes, 0o600
                    with gzip.open(folder / MIRROR_DATABASE, "rb") as stream:
                        archive.addfile(info, stream)
                    for digest, ref in refs.items():
                        _tar_file(archive, f"artifacts/{digest}", root / MIRROR_BLOBS / digest, ref.size_bytes)
            except BaseException as error:  # reported after the reader stops
                failure.append(error)

        writer = threading.Thread(target=write, name="mirror-restore-tar", daemon=True)
        writer.start()

        def writer_failure() -> None:
            writer.join()
            # A broken pipe only means the reader stopped first; its own error wins.
            if failure and not isinstance(failure[0], BrokenPipeError):
                raise BackupError(f"Mirror snapshot could not be read: {failure[0]}") from failure[0]

        try:
            with os.fdopen(read_fd, "rb") as stream:
                read_archive(stream)
                while stream.read(CHUNK_SIZE):
                    pass
        except BaseException:
            writer_failure()  # a missing or damaged mirror file explains a truncated stream
            raise
        writer_failure()

    return _restore(source, destination_root, restore_hook=restore_hook, database_name=database_name,
                    limits=limits, artifact_cache=artifact_cache)


def _restore(
    source: Callable[[Callable[[BinaryIO], None]], None],
    destination_root: str | Path,
    *,
    restore_hook: Callable[[sqlite3.Connection, dict], None],
    database_name: str,
    limits: RestoreLimits | None,
    artifact_cache: ArtifactStore | None,
) -> RestoreResult:
    if not callable(restore_hook):
        raise BackupError("A restore authority-revocation hook is required.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", database_name) or database_name == "artifacts":
        raise BackupError("Database name must be a simple filename.")
    limits = limits or RestoreLimits()
    destination = Path(destination_root).absolute()
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise BackupError("Restore parent must be an existing real directory.")
    if destination.is_symlink() or (destination.exists() and (not destination.is_dir() or any(destination.iterdir()))):
        raise BackupError("Restore destination must be absent or empty.")
    stage = Path(tempfile.mkdtemp(prefix=".tator-restore-", dir=destination.parent))
    manifest: dict = {}
    database_ref: ArtifactRef | None = None
    refs: dict[str, ArtifactRef] = {}
    metadata: dict = {}
    published = False
    try:
        restored_store = ArtifactStore(stage / "artifacts")

        def read_archive(stream: BinaryIO) -> None:
            nonlocal manifest, database_ref, refs, metadata
            with tarfile.open(fileobj=stream, mode="r|", tarinfo=_RecoveryTarInfo) as archive:
                first = archive.next()
                if first is None or first.name != "manifest.json" or not first.isreg() or first.size > limits.max_manifest_bytes:
                    raise BackupError("Recovery manifest must be the first bounded regular member.")
                manifest_stream = archive.extractfile(first)
                assert manifest_stream is not None
                try:
                    manifest = json.loads(manifest_stream.read(limits.max_manifest_bytes + 1))
                except (ValueError, UnicodeError) as error:
                    raise BackupError("Recovery manifest is not valid JSON.") from error
                database_ref, refs, metadata = _manifest(manifest, limits)
                expected = {"database.sqlite3": database_ref, **{f"artifacts/{digest}": ref for digest, ref in refs.items()}}
                seen: set[str] = set()
                for member in archive:
                    # TarFile iteration includes its already-returned first member.
                    if member is first:
                        continue
                    name = safe_archive_path(member.name)
                    if not member.isreg() or name not in expected or name in seen:
                        raise BackupError("Unexpected, duplicated or nonregular recovery member.")
                    ref = expected[name]
                    if member.size != ref.size_bytes:
                        raise BackupError("Recovery member size disagrees with its manifest.")
                    source = archive.extractfile(member)
                    if source is None:
                        raise BackupError("Recovery member has no file content.")
                    if name.startswith("artifacts/"):
                        if artifact_cache is not None:
                            try:
                                artifact_cache.pin(ref, restored_store._path(ref.sha256, create=True).parent)
                            except FileNotFoundError:
                                pass  # A missing cached blob is restored from the archive.
                        restored_store.put_stream(source, expected_sha256=ref.sha256, expected_size=ref.size_bytes, max_bytes=limits.max_file_bytes)
                    else:
                        target = stage / database_name
                        digest = hashlib.sha256()
                        copied = 0
                        with target.open("xb") as output:
                            os.chmod(target, 0o600)
                            while chunk := source.read(CHUNK_SIZE):
                                copied += len(chunk)
                                digest.update(chunk)
                                output.write(chunk)
                            output.flush()
                            os.fsync(output.fileno())
                        if copied != ref.size_bytes or digest.hexdigest() != ref.sha256:
                            raise BackupError("Recovery database hash or size mismatch.")
                    seen.add(name)
                if seen != set(expected):
                    raise BackupError("Recovery archive is missing referenced files.")

        source(read_archive)
        database_path = stage / database_name
        with contextlib.closing(sqlite3.connect(database_path)) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
            _integrity(connection)
            # Upgrade verified captured state before the hook opens its ordinary
            # transaction. Startup and restore share the same table rebuild.
            from .tranche_schema import migrate_store
            migrate_store(connection)
            with connection:
                restore_hook(connection, manifest)
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            _integrity(connection)
        with open_regular(database_path) as database_handle:
            os.fsync(database_handle.fileno())
        fsync_directory(stage)
        # POSIX rename replaces an empty directory only, never a populated root.
        os.rename(stage, destination)
        published = True
        fsync_directory(destination.parent)
        assert database_ref is not None
        return RestoreResult(destination, destination / database_name, destination / "artifacts", len(refs), database_ref.sha256, metadata)
    except (tarfile.TarError, EOFError, ArtifactError) as error:
        raise BackupError(f"Recovery verification failed: {error}") from error
    finally:
        if not published:
            shutil.rmtree(stage)


# Image formats whose bytes are already compressed.
_STORED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".jp2", ".gif"})


def create_canonical_zip(destination: str | Path, entries: Iterable[ExportEntry], *,
                         artifacts: ArtifactStore) -> Path:
    """Export an already-frozen canonical snapshot; never enumerate live data.

    The caller supplies version-bound annotation bytes/labelmap and artifact
    references from that snapshot, and enforces administrator authorization.
    """
    destination, stage, fd = _output_stage(destination)
    names: set[str] = set()
    try:
        with os.fdopen(fd, "wb") as output:
            # The artifact lock is taken per member, only to open the blob; an
            # open descriptor keeps its bytes even if GC removes the store
            # entry. Compressing a whole dataset never blocks uploads.
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for entry in entries:
                    name = safe_archive_path(entry.path)
                    if name in names or (entry.artifact is None) == (entry.data is None):
                        raise BackupError("Each export member needs a unique path and exactly one content source.")
                    names.add(name)
                    if entry.data is not None:
                        if not isinstance(entry.data, bytes):
                            raise BackupError("Frozen export content must be bytes.")
                        archive.writestr(name, entry.data)
                    else:
                        assert entry.artifact is not None
                        reference = entry.artifact
                        digest = reference.sha256 if isinstance(reference, ArtifactRef) else validate_digest(reference)
                        with artifacts.exclusive():
                            source = open_regular(artifacts._path(digest))
                        # Photographs are compressed already: deflating them again costs
                        # minutes on a large dataset and saves nothing.
                        member = zipfile.ZipInfo(name, date_time=time.localtime()[:6])
                        member.external_attr = 0o600 << 16
                        member.compress_type = (zipfile.ZIP_STORED if PurePosixPath(name).suffix.lower() in _STORED_SUFFIXES
                                                else zipfile.ZIP_DEFLATED)
                        with source, archive.open(member, "w", force_zip64=True) as target:
                            reader = _HashingReader(source)
                            shutil.copyfileobj(reader, target, length=CHUNK_SIZE)
                            size = reference.size_bytes if isinstance(reference, ArtifactRef) else reader.size
                            if reader.size != size or reader.digest.hexdigest() != digest:
                                raise ArtifactError("Artifact hash or size mismatch.")
            output.flush()
            os.fsync(output.fileno())
        _publish_file(stage, destination)
        return destination
    finally:
        stage.unlink(missing_ok=True)
        fsync_directory(destination.parent)
