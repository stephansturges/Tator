#!/usr/bin/env python3
"""Operator-only recovery CLI. Does not contact or stop a running server."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.hosted.artifacts import ArtifactStore
from services.hosted.backup import (
    AgeTool, create_encrypted_backup, create_snapshot, restore_encrypted_backup, restore_mirror_snapshot,
)


def callback(value: str):
    module_name, separator, function_name = value.partition(":")
    if not separator or not module_name or not function_name.isidentifier():
        raise ValueError("Callback must be a trusted installed module:function.")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise ValueError("The named callback is not callable.")
    return function


SCHEDULED_NAME = re.compile(r"^tator-hosted-\d{8}T\d{6}Z\.age$")


def scheduled_output(directory: Path) -> Path:
    """A new archive name for --output-dir; the UTC time sorts by age."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("--output-dir must be an existing real directory.")
    return directory / time.strftime("tator-hosted-%Y%m%dT%H%M%SZ.age", time.gmtime())


def prune_scheduled(directory: Path, keep: int, created: Path) -> list[str]:
    """Remove older archives this CLI named in --output-dir, newest `keep` stay.

    Runs only after a new archive was published. Touches nothing else in the
    directory: other names, symlinks and non-files are left alone.
    """
    archives = sorted(path for path in directory.iterdir()
                      if SCHEDULED_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file())
    removed = []
    for path in archives[:max(len(archives) - keep, 0)]:
        if path != created:
            path.unlink()
            removed.append(path.name)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--age", default="age", help="Installed age executable (required for recovery archives)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-age", help="Check the external encryption dependency without reading datasets")
    backup = commands.add_parser("backup", help="Create an encrypted consistent recovery archive")
    backup.add_argument("--database", type=Path, required=True)
    backup.add_argument("--artifacts", type=Path, required=True)
    target = backup.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="New archive file to create")
    target.add_argument("--output-dir", type=Path, help="Existing directory; the archive is named tator-hosted-<UTC time>.age (for scheduled backups)")
    backup.add_argument("--keep", type=int, help="With --output-dir: after a successful backup keep only this many newest tator-hosted-*.age archives there")
    backup.add_argument("--recipient", required=True, help="Public age recipient; keep private identity separately on the Mac")
    backup.add_argument("--references", default="services.hosted.operations:recovery_artifact_references", help="Trusted operator override of the standard hosted artifact enumerator (module:function)")
    snapshot = commands.add_parser("snapshot", help="Capture a plaintext snapshot (database copy plus hard-linked blobs) for another machine to pull over SSH")
    snapshot.add_argument("--database", type=Path, required=True)
    snapshot.add_argument("--artifacts", type=Path, required=True)
    snapshot.add_argument("--output-dir", type=Path, required=True, help="Existing directory on the artifact store's filesystem")
    snapshot.add_argument("--keep", type=int, default=1, help="Snapshots kept in --output-dir after this one succeeds (default 1)")
    snapshot.add_argument("--references", default="services.hosted.operations:recovery_artifact_references", help="Trusted operator override of the standard hosted artifact enumerator (module:function)")
    mirror = commands.add_parser("restore-mirror", help="Restore one snapshot of a pulled mirror into an absent or empty root")
    mirror.add_argument("--mirror", type=Path, required=True, help="Folder kept by tools/hosted_backup_pull.py")
    mirror.add_argument("--snapshot", required=True, help="Snapshot name, such as tator-snapshot-20260101T030000Z")
    mirror.add_argument("--destination", type=Path, required=True)
    mirror.add_argument("--database-name", default="hosted.sqlite3")
    mirror.add_argument("--restore-hook", default="services.hosted.operations:prepare_restored_database", help="Trusted operator override of hosted schema validation and authority reset (module:function)")
    restore = commands.add_parser("restore", help="Restore into an absent or empty root while the destination server is stopped")
    restore.add_argument("--archive", type=Path, required=True)
    restore.add_argument("--destination", type=Path, required=True)
    restore.add_argument("--identity", type=Path, required=True)
    restore.add_argument("--database-name", default="hosted.sqlite3")
    restore.add_argument("--reuse-artifacts", type=Path, help="Optional existing immutable artifact store on the destination filesystem; every archive member is still fully verified")
    restore.add_argument("--restore-hook", default="services.hosted.operations:prepare_restored_database", help="Trusted operator override of hosted schema validation and authority reset (module:function)")
    args = parser.parse_args(argv)
    age = AgeTool(args.age)
    try:
        if args.command == "check-age":
            result = {"age_version": age.check_available()}
        elif args.command == "backup":
            if args.keep is not None and (args.output_dir is None or args.keep < 1):
                raise ValueError("--keep needs --output-dir and a count of at least 1.")
            age.check_available()
            output = args.output if args.output is not None else scheduled_output(args.output_dir)
            result = dataclasses.asdict(create_encrypted_backup(
                args.database, ArtifactStore(args.artifacts), output,
                recipient=args.recipient, references=callback(args.references), age=age,
            ))
            if args.keep is not None:
                result["removed_older_archives"] = prune_scheduled(args.output_dir, args.keep, output.absolute())
        elif args.command == "snapshot":
            result = dataclasses.asdict(create_snapshot(
                args.database, ArtifactStore(args.artifacts), args.output_dir,
                references=callback(args.references), keep=args.keep,
            ))
        elif args.command == "restore-mirror":
            result = dataclasses.asdict(restore_mirror_snapshot(
                args.mirror, args.snapshot, args.destination,
                restore_hook=callback(args.restore_hook), database_name=args.database_name,
            ))
        else:
            artifact_cache = None
            if args.reuse_artifacts is not None:
                root = args.reuse_artifacts
                if root.is_symlink() or not root.is_dir() or not (root / "blobs" / "sha256").is_dir():
                    raise ValueError("Artifact reuse requires an existing real artifact-store root.")
                artifact_cache = ArtifactStore(root)
            result = dataclasses.asdict(restore_encrypted_backup(
                args.archive, args.destination, identity=args.identity,
                restore_hook=callback(args.restore_hook), age=age,
                database_name=args.database_name,
                artifact_cache=artifact_cache,
            ))
        print(json.dumps(result, default=str, sort_keys=True))
        return 0
    except Exception as error:
        print(f"Recovery operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
