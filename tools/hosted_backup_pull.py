#!/usr/bin/env python3
"""Keep an incremental copy of a hosted Tator server on this machine.

Each run asks the server for a consistent snapshot (``tools/hosted_recovery.py
snapshot``), then copies over SSH only the blobs this machine does not have
yet, checking every blob's SHA-256 as it arrives, plus the compressed database.
The copy is a folder:

    blobs/<sha256>                      every stored file, once
    snapshots/tator-snapshot-<UTC>/     manifest.json, database.sqlite3.gz
    status.json                         outcome of the last run

Older snapshots beyond the kept count are removed, then blobs that no kept
snapshot needs. Restore a snapshot with ``tools/hosted_recovery.py
restore-mirror``. The folder is not encrypted: keep it on an encrypted disk.

Settings come from an env file (KEY=VALUE lines) given with --config; see
deployment/hosted/backup-pull.env.example. Standard library only, Python 3.9+,
so the macOS system Python can run it from launchd.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path

DIGEST = re.compile(r"^[0-9a-f]{64}$")
SNAPSHOT = re.compile(r"^tator-snapshot-\d{8}T\d{6}Z$")
FORMAT = "tator-hosted-recovery"
CHUNK = 1024 * 1024
BATCH_FILES = 2000
BATCH_BYTES = 2 * 1024 ** 3
LABEL = "local.tator.backup-pull"


class PullError(RuntimeError):
    pass


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + message, flush=True)


def read_config(path: Path | None) -> dict[str, str]:
    values: dict[str, str] = {}
    if path is not None:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator:
                raise PullError(f"{path}:{number}: expected KEY=VALUE")
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            values[key.strip()] = value
    for key, value in os.environ.items():
        if key.startswith("TATOR_PULL_"):
            values[key] = value
    return values


class Settings:
    def __init__(self, values: dict[str, str]):
        def need(key: str) -> str:
            if not values.get(key):
                raise PullError(f"{key} is not set.")
            return values[key]
        self.host = values.get("TATOR_PULL_HOST", "")  # empty: run the commands locally (tests)
        self.python = need("TATOR_PULL_REMOTE_PYTHON")
        self.release = need("TATOR_PULL_REMOTE_RELEASE")
        self.remote_env = shlex.split(values.get("TATOR_PULL_REMOTE_ENV", ""))
        self.state = need("TATOR_PULL_REMOTE_STATE").rstrip("/")
        self.snapshots = need("TATOR_PULL_REMOTE_SNAPSHOTS").rstrip("/")
        self.mirror = Path(os.path.expanduser(need("TATOR_PULL_DIR"))).absolute()
        self.keep = int(values.get("TATOR_PULL_KEEP", "14"))
        self.margin = int(float(values.get("TATOR_PULL_MIN_FREE_GB", "10")) * 1024 ** 3)
        self.notify = values.get("TATOR_PULL_NOTIFY", "1") not in ("0", "false", "no", "")
        if self.keep < 1:
            raise PullError("TATOR_PULL_KEEP must be at least 1.")
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", item) for item in self.remote_env):
            raise PullError("TATOR_PULL_REMOTE_ENV must hold NAME=value words.")


def remote(settings: Settings, command: str, **kwargs) -> subprocess.Popen:
    """Start one shell command on the server (or locally without a host)."""
    if settings.host:
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", settings.host, command]
    else:
        argv = ["/bin/sh", "-c", command]
    return subprocess.Popen(argv, **kwargs)


def remote_output(settings: Settings, command: str, timeout: float = 3600) -> bytes:
    process = remote(settings, command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise PullError(f"Server command timed out: {command[:120]}")
    if process.returncode:
        detail = err.decode("utf-8", "replace").strip()[-2000:]
        raise PullError(f"Server command failed ({process.returncode}): {detail or command[:120]}")
    return out


def take_snapshot(settings: Settings) -> str:
    command = " ".join([
        "cd", shlex.quote(settings.release), "&&", "env", *map(shlex.quote, settings.remote_env),
        shlex.quote(settings.python), "-m", "tools.hosted_recovery", "snapshot",
        "--database", shlex.quote(settings.state + "/hosted.sqlite3"),
        "--artifacts", shlex.quote(settings.state + "/artifacts"),
        "--output-dir", shlex.quote(settings.snapshots), "--keep", "1",
    ])
    result = json.loads(remote_output(settings, command).decode().strip().splitlines()[-1])
    path = str(result["path"])
    if os.path.dirname(path) != settings.snapshots or not SNAPSHOT.fullmatch(os.path.basename(path)):
        raise PullError(f"Unexpected snapshot path from the server: {path}")
    return path


def check_manifest(data: bytes) -> dict:
    manifest = json.loads(data)
    if manifest.get("format") != FORMAT or manifest.get("version") != 1:
        raise PullError("The server sent a manifest in an unknown format.")
    for ref in [manifest["database"], *manifest["artifacts"]]:
        if not DIGEST.fullmatch(ref["sha256"]) or type(ref["size_bytes"]) is not int or ref["size_bytes"] < 0:
            raise PullError("The server sent a malformed manifest.")
    return manifest


def fetch_blobs(settings: Settings, snapshot: str, wanted: list[dict], blobs: Path) -> tuple[int, int]:
    """Copy the wanted blobs with one tar stream per batch; verify each hash."""
    incoming = blobs / ".incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir(parents=True)
    done_files = done_bytes = 0
    total_bytes = sum(ref["size_bytes"] for ref in wanted)
    batch: list[dict] = []
    started = time.monotonic()

    def copy_batch(batch: list[dict]) -> None:
        nonlocal done_files, done_bytes
        expected = {ref["sha256"]: ref["size_bytes"] for ref in batch}
        command = f"cd {shlex.quote(snapshot + '/pins')} && COPYFILE_DISABLE=1 tar -cf - -T -"
        process = remote(settings, command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert process.stdin and process.stdout
        process.stdin.write("".join(name + "\n" for name in expected).encode())
        process.stdin.close()
        received = set()
        failed = True
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                for member in archive:
                    name = member.name
                    if name not in expected or name in received or not member.isreg() or member.size != expected[name]:
                        raise PullError(f"Unexpected member in the server's stream: {name[:80]}")
                    source = archive.extractfile(member)
                    assert source is not None
                    target = incoming / name
                    digest = hashlib.sha256()
                    with open(target, "xb") as output:
                        while True:
                            chunk = source.read(CHUNK)
                            if not chunk:
                                break
                            digest.update(chunk)
                            output.write(chunk)
                        output.flush()
                        os.fsync(output.fileno())
                    if digest.hexdigest() != name:
                        raise PullError(f"Blob {name[:16]}… arrived damaged (hash mismatch).")
                    os.chmod(target, 0o400)
                    os.replace(target, blobs / name)
                    received.add(name)
                    done_files += 1
                    done_bytes += member.size
            failed = False
        finally:
            if failed:
                process.kill()  # do not wait on a sender blocked on a full pipe
            error = process.stderr.read().decode("utf-8", "replace").strip() if process.stderr else ""
            code = process.wait()
        if code or received != set(expected):
            raise PullError(f"Blob copy stopped after {len(received)} of {len(expected)} files: {error[-500:]}")
        elapsed = max(time.monotonic() - started, 0.001)
        log(f"copied {done_files}/{len(wanted)} blobs, {done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB "
            f"({done_bytes / elapsed / 1e6:.1f} MB/s)")

    size = 0
    for ref in wanted:
        batch.append(ref)
        size += ref["size_bytes"]
        if len(batch) >= BATCH_FILES or size >= BATCH_BYTES:
            copy_batch(batch)
            batch, size = [], 0
    if batch:
        copy_batch(batch)
    shutil.rmtree(incoming, ignore_errors=True)
    return done_files, done_bytes


def fetch_database(settings: Settings, snapshot: str, ref: dict, target: Path) -> int:
    """Store the server's gzip stream as-is while checking the plain bytes."""
    process = remote(settings, f"gzip -1 -c {shlex.quote(snapshot + '/database.sqlite3')}",
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout
    inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
    digest, plain, stored = hashlib.sha256(), 0, 0
    with open(target, "xb") as output:
        while True:
            chunk = process.stdout.read(CHUNK)
            if not chunk:
                break
            output.write(chunk)
            stored += len(chunk)
            data = inflate.decompress(chunk)
            digest.update(data)
            plain += len(data)
        data = inflate.flush()
        digest.update(data)
        plain += len(data)
        output.flush()
        os.fsync(output.fileno())
    error = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
    if process.wait() or not inflate.eof:
        raise PullError(f"Database copy failed: {error.strip()[-500:]}")
    if plain != ref["size_bytes"] or digest.hexdigest() != ref["sha256"]:
        raise PullError("The database copy does not match the snapshot's manifest.")
    return stored


def prune(mirror: Path, keep: int) -> tuple[list[str], int]:
    snapshots = mirror / "snapshots"
    names = sorted(path.name for path in snapshots.iterdir() if SNAPSHOT.fullmatch(path.name) and path.is_dir())
    removed = names[:max(len(names) - keep, 0)]
    for name in removed:
        shutil.rmtree(snapshots / name)
    needed: set[str] = set()
    for name in names[len(removed):]:
        manifest = check_manifest((snapshots / name / "manifest.json").read_bytes())
        needed.update(ref["sha256"] for ref in manifest["artifacts"])
    freed = 0
    for path in (mirror / "blobs").iterdir():
        if DIGEST.fullmatch(path.name) and path.name not in needed and path.is_file():
            freed += path.stat().st_size
            path.unlink()
    for path in snapshots.iterdir():
        if path.name.startswith(".incoming-"):
            shutil.rmtree(path, ignore_errors=True)
    return removed, freed


def mirror_bytes(mirror: Path) -> int:
    return sum(path.stat().st_size for folder in ("blobs", "snapshots") for path in (mirror / folder).rglob("*") if path.is_file())


def notify(message: str) -> None:
    if sys.platform == "darwin" and shutil.which("osascript"):
        script = f"display notification {json.dumps(message)} with title \"Tator backup\""
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True, timeout=20)


def pull(settings: Settings) -> dict:
    mirror = settings.mirror
    for folder in (mirror, mirror / "blobs", mirror / "snapshots"):
        folder.mkdir(mode=0o700, exist_ok=True)
    started = time.time()
    log(f"snapshot on the server ({settings.host or 'local'})")
    snapshot = take_snapshot(settings)
    name = os.path.basename(snapshot)
    manifest_bytes = remote_output(settings, f"cat {shlex.quote(snapshot + '/manifest.json')}")
    manifest = check_manifest(manifest_bytes)
    blobs = mirror / "blobs"
    wanted = []
    for ref in manifest["artifacts"]:
        path = blobs / ref["sha256"]
        if not (path.is_file() and path.stat().st_size == ref["size_bytes"]):
            wanted.append(ref)
    need = sum(ref["size_bytes"] for ref in wanted) + manifest["database"]["size_bytes"] + settings.margin
    free = shutil.disk_usage(mirror).free
    if free < need:
        raise PullError(f"Not enough space here: {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed "
                        f"({len(wanted)} new files plus the database and a {settings.margin / 1e9:.0f} GB margin).")
    log(f"{name}: {len(manifest['artifacts'])} blobs, {len(wanted)} new "
        f"({sum(ref['size_bytes'] for ref in wanted) / 1e9:.2f} GB)")
    new_files, new_bytes = fetch_blobs(settings, snapshot, wanted, blobs)
    stage = mirror / "snapshots" / f".incoming-{name}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(mode=0o700)
    stored = fetch_database(settings, snapshot, manifest["database"], stage / "database.sqlite3.gz")
    with open(stage / "manifest.json", "xb") as output:
        output.write(manifest_bytes)
        output.flush()
        os.fsync(output.fileno())
    final = mirror / "snapshots" / name
    if final.exists():
        shutil.rmtree(final)
    os.rename(stage, final)
    remote_output(settings, f"rm -rf -- {shlex.quote(snapshot)}")
    removed, freed = prune(mirror, settings.keep)
    status = {
        "ok": True, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - started),
        "snapshot": name, "artifacts": len(manifest["artifacts"]), "new_files": new_files, "new_bytes": new_bytes,
        "database_gz_bytes": stored, "snapshots_kept": len([p for p in (mirror / "snapshots").iterdir() if SNAPSHOT.fullmatch(p.name)]),
        "removed_snapshots": removed, "freed_bytes": freed, "mirror_bytes": mirror_bytes(mirror),
    }
    log(f"done: {name}, {new_files} new files ({new_bytes / 1e9:.2f} GB), mirror {status['mirror_bytes'] / 1e9:.1f} GB")
    return status


def write_status(mirror: Path, status: dict) -> None:
    mirror.mkdir(mode=0o700, parents=True, exist_ok=True)
    previous = {}
    try:
        previous = json.loads((mirror / "status.json").read_text())
    except (OSError, ValueError):
        pass
    if not status.get("ok") and previous.get("ok"):
        status["last_success"] = {key: previous.get(key) for key in ("finished_at", "snapshot")}
    elif not status.get("ok") and previous.get("last_success"):
        status["last_success"] = previous["last_success"]
    temporary = mirror / ".status.json.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    os.replace(temporary, mirror / "status.json")


def run(settings: Settings) -> int:
    settings.mirror.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(settings.mirror / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("another pull is still running; nothing to do")
            return 0
        try:
            status = pull(settings)
        except Exception as error:  # report every failure the same way
            message = str(error) or type(error).__name__
            log(f"FAILED: {message}")
            write_status(settings.mirror, {"ok": False, "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "error": message})
            if settings.notify:
                notify(f"Backup failed: {message[:200]}")
            return 1
        write_status(settings.mirror, status)
        return 0


def install_schedule(settings: Settings, config: Path, at: str) -> None:
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", at)
    if not match:
        raise PullError("--at takes a time such as 03:30.")
    tool = settings.mirror / ".tool" / "hosted_backup_pull.py"
    tool.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copyfile(__file__, tool)
    agents = Path.home() / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    plist = agents / f"{LABEL}.plist"
    with open(plist, "wb") as output:
        plistlib.dump({
            "Label": LABEL,
            "ProgramArguments": ["/usr/bin/python3", str(tool), "run", "--config", str(config.absolute())],
            "StartCalendarInterval": {"Hour": int(match.group(1)), "Minute": int(match.group(2))},
            "StandardOutPath": str(settings.mirror / "pull.log"),
            "StandardErrorPath": str(settings.mirror / "pull.log"),
            "LowPriorityIO": True, "Nice": 10,
        }, output)
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True, check=False)
    subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
    log(f"scheduled daily at {at}: {plist} (runs {tool})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "status", "install-schedule", "remove-schedule"], nargs="?", default="run")
    parser.add_argument("--config", type=Path, help="env file with the TATOR_PULL_* settings")
    parser.add_argument("--at", default="03:30", help="install-schedule: daily time (local), default 03:30")
    args = parser.parse_args(argv)
    try:
        if args.command == "remove-schedule":
            subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], check=False)
            (Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist").unlink(missing_ok=True)
            return 0
        settings = Settings(read_config(args.config))
        if args.command == "status":
            print((settings.mirror / "status.json").read_text().strip())
            return 0
        if args.command == "install-schedule":
            if args.config is None:
                raise PullError("install-schedule needs --config.")
            install_schedule(settings, args.config, args.at)
            return 0
        return run(settings)
    except (PullError, OSError, ValueError) as error:
        log(f"error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
