#!/usr/bin/env python3
"""Apply an externally computed selection (keep/remove with splits) to a hosted dataset.

Images are matched to the manifest by file name. Without ``--apply`` nothing is
written: the database is opened read-only and a full report is printed. With
``--apply`` every change goes through the hosted store's own operations, so
history events and command receipts are written exactly as for the web
interface: removed images are archived (reversible from Export & recovery or
with ``--undo``), kept images get their split. Running it again changes nothing
that is already in place.

Manifest (JSON)::

    {"format": "tator-selection-v1", "name": "optional label",
     "keep":   [{"name": "a.jpg", "split": "train"}, "b.jpg", ...],
     "remove": [{"name": "c.jpg", "reason": "optional"}, "d.jpg", ...]}

``split`` is one of train, val, test or unsplit; a kept image without a split
keeps the split it has.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FORMAT = "tator-selection-v1"
SPLITS = ("train", "val", "test", "unsplit")
LIST_LIMIT = 20


class SelectionError(Exception):
    pass


# --------------------------------------------------------------------------- manifest

def load_manifest(path: Path) -> dict:
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise SelectionError(f"Manifest is not valid JSON: {error}") from error
    if not isinstance(data, dict) or data.get("format", FORMAT) != FORMAT:
        raise SelectionError(f"Manifest must be a JSON object with format {FORMAT!r}.")

    def entries(key: str, extra: str) -> list[dict]:
        values = data.get(key, [])
        if not isinstance(values, list):
            raise SelectionError(f"Manifest field {key!r} must be a list.")
        result = []
        for index, value in enumerate(values):
            item = {"name": value} if isinstance(value, str) else value
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                raise SelectionError(f"{key}[{index}] needs a file name.")
            if set(item) - {"name", extra}:
                raise SelectionError(f"{key}[{index}] has unknown fields {sorted(set(item) - {'name', extra})}.")
            if extra == "split" and item.get("split") is not None and item["split"] not in SPLITS:
                raise SelectionError(f"{key}[{index}] split must be one of {', '.join(SPLITS)}.")
            if extra == "reason" and item.get("reason") is not None and not isinstance(item["reason"], str):
                raise SelectionError(f"{key}[{index}] reason must be text.")
            result.append({"name": item["name"].strip(), extra: item.get(extra)})
        return result

    keep, remove = entries("keep", "split"), entries("remove", "reason")
    if not keep and not remove:
        raise SelectionError("Manifest lists no images.")
    return {"name": str(data.get("name") or path.stem)[:200], "keep": keep, "remove": remove,
            "sha256": hashlib.sha256(raw).hexdigest()}


def match_key(name: str, mode: str) -> str:
    if mode == "exact":
        return name
    base = PurePosixPath(name.replace("\\", "/")).name
    if mode == "stem":
        return base.rsplit(".", 1)[0] if "." in base else base
    return base


# --------------------------------------------------------------------------- plan

def _dataset(con: sqlite3.Connection, value: str) -> sqlite3.Row:
    rows = con.execute("SELECT * FROM hosted_datasets WHERE id=? OR name=?", (value, value)).fetchall()
    if not rows:
        raise SelectionError(f"No dataset with id or name {value!r}.")
    if len(rows) > 1:
        raise SelectionError(f"Several datasets are named {value!r}; give its id: " + ", ".join(row["id"] for row in rows))
    row = rows[0]
    if con.execute("SELECT 1 FROM hosted_archived_datasets WHERE dataset_id=?", (row["id"],)).fetchone():
        raise SelectionError("That dataset is archived.")
    return row


def build_plan(con: sqlite3.Connection, dataset_ref: str, manifest: dict, *, match: str = "basename",
               ambiguous: str = "refuse", allow_missing: bool = False, now: float | None = None) -> dict:
    """Read-only matching of a manifest against one dataset; returns the full report."""
    from services.hosted.store import HostedStore

    now = time.time() if now is None else now
    dataset = _dataset(con, dataset_ref)
    dataset_id = dataset["id"]
    images = {}
    by_key: dict[str, list[str]] = {}
    query = ("SELECT i.id,i.filename,i.split,i.state,i.current_version,i.generation,"
             "(SELECT archive_id FROM hosted_archived_images a WHERE a.image_id=i.id) AS archive_id,"
             "(SELECT expires_at FROM hosted_editor_leases l WHERE l.image_id=i.id) AS lease_expires "
             "FROM hosted_images i WHERE i.dataset_id=? ORDER BY i.id")
    for row in con.execute(query, (dataset_id,)):
        item = dict(row)
        item["open_in_editor"] = bool(item.pop("lease_expires") or 0) and row["lease_expires"] > now
        images[item["id"]] = item
        by_key.setdefault(match_key(item["filename"], match), []).append(item["id"])

    wanted: dict[str, dict] = {}
    duplicates, conflicts = [], []
    for action, entries in (("keep", manifest["keep"]), ("remove", manifest["remove"])):
        for entry in entries:
            key = match_key(entry["name"], match)
            previous = wanted.get(key)
            if previous is None:
                wanted[key] = {"action": action, **entry}
            elif previous["action"] != action:
                conflicts.append(entry["name"])
            elif previous.get("split") != entry.get("split"):
                conflicts.append(entry["name"])
            else:
                duplicates.append(entry["name"])

    report = {
        "dataset": {"id": dataset_id, "name": dataset["name"], "revision": dataset["revision"]},
        "manifest": {"name": manifest["name"], "sha256": manifest["sha256"], "keep": len(manifest["keep"]),
                     "remove": len(manifest["remove"]), "match": match,
                     "keep_splits": {split: sum(1 for e in manifest["keep"] if e.get("split") == split) for split in SPLITS}},
        "manifest_duplicates": duplicates, "manifest_conflicts": conflicts,
        "missing": {"keep": [], "remove": []}, "ambiguous": {},
        "matched": {"keep": 0, "remove": 0},
        "remove_already_archived": [], "keep_but_archived": [],
        "not_confirmed": [], "open_in_editor": [],
        "archive": [], "split_changes": [], "split_unchanged": 0,
    }
    listed = set()
    for key, entry in wanted.items():
        ids = by_key.get(key, [])
        if not ids:
            report["missing"][entry["action"]].append(entry["name"])
            continue
        if len(ids) > 1:
            report["ambiguous"][entry["name"]] = [{"image_id": i, "filename": images[i]["filename"]} for i in ids]
            if ambiguous != "all":
                listed.update(ids)  # Neither changed nor "unlisted".
                continue
        for image_id in ids:
            listed.add(image_id)
            image = images[image_id]
            report["matched"][entry["action"]] += 1
            brief = {"image_id": image_id, "filename": image["filename"], "state": image["state"]}
            if entry["action"] == "remove":
                if image["archive_id"]:
                    report["remove_already_archived"].append({**brief, "archive_id": image["archive_id"]})
                    continue
                if image["state"] != "confirmed":
                    report["not_confirmed"].append({**brief, "action": "remove"})
                    continue
                if image["open_in_editor"]:
                    report["open_in_editor"].append(brief)
                report["archive"].append({**brief, "reason": entry.get("reason") or ""})
            else:
                if image["archive_id"]:
                    report["keep_but_archived"].append({**brief, "archive_id": image["archive_id"]})
                    continue
                if image["state"] != "confirmed":
                    report["not_confirmed"].append({**brief, "action": "keep"})
                    continue
                target = entry.get("split")
                if target is None or target == image["split"]:
                    report["split_unchanged"] += 1
                    continue
                if image["open_in_editor"]:
                    report["open_in_editor"].append(brief)
                report["split_changes"].append({**brief, "from": image["split"], "to": target})
    active = [i for i, image in images.items() if not image["archive_id"]]
    report["unlisted"] = [{"image_id": i, "filename": images[i]["filename"], "state": images[i]["state"]}
                          for i in active if i not in listed]
    report["dataset"].update(images=len(images), active=len(active),
                             confirmed=sum(1 for i in active if images[i]["state"] == "confirmed"),
                             archived=len(images) - len(active))

    # Capture groups: the store refuses a split change that separates a group.
    removing = {item["image_id"] for item in report["archive"]}
    rows, cohorts, _labels = HostedStore._split_population(con, dataset_id)
    final = {i: row["split"] for i, row in rows.items() if i not in removing}
    final.update({item["image_id"]: item["to"] for item in report["split_changes"]})
    group_conflicts = []
    for members in cohorts.values():
        present = [i for i in members if i in final]
        if len({final[i] for i in present}) > 1:
            group_conflicts.append([images[i]["filename"] for i in present])
    report["capture_group_conflicts"] = group_conflicts

    counts_before = {split: sum(1 for i in rows if rows[i]["split"] == split) for split in SPLITS}
    counts_after = {split: sum(1 for value in final.values() if value == split) for split in SPLITS}
    report["confirmed_splits_before"], report["confirmed_splits_after"] = counts_before, counts_after

    blockers = []
    if conflicts:
        blockers.append(f"{len(conflicts)} name(s) are listed with different actions or splits")
    if report["ambiguous"] and ambiguous == "refuse":
        blockers.append(f"{len(report['ambiguous'])} name(s) match several images (use --ambiguous skip or all)")
    missing = len(report["missing"]["keep"]) + len(report["missing"]["remove"])
    if missing and not allow_missing:
        blockers.append(f"{missing} name(s) are not in the dataset (use --allow-missing to proceed)")
    if report["open_in_editor"]:
        blockers.append(f"{len(report['open_in_editor'])} image(s) are open in an editor; retry when they are closed")
    if group_conflicts:
        blockers.append(f"{len(group_conflicts)} capture group(s) would be split across splits")
    report["blockers"] = blockers
    return report


def print_report(report: dict, stream=sys.stdout) -> None:
    def show(title, items):
        if not items:
            return
        print(f"  {title}: {len(items):,}", file=stream)
        for item in list(items)[:LIST_LIMIT]:
            print(f"      {item if isinstance(item, str) else item.get('filename', item)}", file=stream)
        if len(items) > LIST_LIMIT:
            print(f"      ... {len(items) - LIST_LIMIT:,} more in the JSON report", file=stream)

    d, m = report["dataset"], report["manifest"]
    print(f"Dataset {d['name']} ({d['id']}), revision {d['revision']}: {d['images']:,} images, "
          f"{d['active']:,} active ({d['confirmed']:,} confirmed), {d['archived']:,} archived", file=stream)
    print(f"Manifest {m['name']} sha256 {m['sha256'][:16]}: keep {m['keep']:,}, remove {m['remove']:,}, "
          f"match by {m['match']}; keep splits {m['keep_splits']}", file=stream)
    print(f"  matched: keep {report['matched']['keep']:,}, remove {report['matched']['remove']:,}", file=stream)
    show("missing from the dataset (keep)", report["missing"]["keep"])
    show("missing from the dataset (remove)", report["missing"]["remove"])
    show("ambiguous names", list(report["ambiguous"]))
    show("duplicate names in the manifest", report["manifest_duplicates"])
    show("names listed with different actions", report["manifest_conflicts"])
    show("already archived (remove: nothing to do)", report["remove_already_archived"])
    show("archived but listed to keep (left archived)", report["keep_but_archived"])
    show("not confirmed (left unchanged)", report["not_confirmed"])
    show("open in an editor", report["open_in_editor"])
    show("active images not in the manifest (left unchanged)", report["unlisted"])
    show("capture groups that would be split", [", ".join(group[:4]) for group in report["capture_group_conflicts"]])
    print(f"  to archive: {len(report['archive']):,}", file=stream)
    print(f"  split changes: {len(report['split_changes']):,} (already right: {report['split_unchanged']:,})", file=stream)
    print(f"  confirmed splits before: {report['confirmed_splits_before']}", file=stream)
    print(f"  confirmed splits after:  {report['confirmed_splits_after']}", file=stream)
    if report["blockers"]:
        print("Blocked: " + "; ".join(report["blockers"]) + ".", file=stream)


# --------------------------------------------------------------------------- backup

def backup_database(database: Path, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"hosted-before-selection-{stamp}.sqlite3"
    number = 1
    while target.exists():  # Never overwrite an earlier backup.
        number += 1
        target = directory / f"hosted-before-selection-{stamp}-{number}.sqlite3"
    source = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    destination = sqlite3.connect(target)
    try:
        source.backup(destination)
        if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise SelectionError("Backup failed its integrity check.")
    except BaseException as error:
        destination.close()
        target.unlink(missing_ok=True)  # Never leave a partial file that looks like a backup.
        if isinstance(error, sqlite3.Error):
            raise SelectionError(f"Backup failed ({error}); nothing was changed.") from error
        raise
    finally:
        destination.close()
        source.close()
    os.chmod(target, 0o600)
    return {"path": str(target), "sha256": _sha256(target), "size_bytes": target.stat().st_size}


def check_backup(path: Path) -> dict:
    if not path.is_file():
        raise SelectionError(f"Backup {path} does not exist.")
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='hosted_images'").fetchone():
            raise SelectionError(f"{path} is not a hosted database.")
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SelectionError(f"{path} failed its integrity check.")
    finally:
        con.close()
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size, "provided": True}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- apply / undo

def _actor(store, username: str):
    from services.hosted.types import Actor
    with store.read_connection() as con:
        row = con.execute("SELECT id,role,disabled,username FROM hosted_users WHERE username=?", (username,)).fetchone()
    if not row or row["disabled"] or row["role"] != "admin":
        raise SelectionError(f"{username!r} is not an enabled administrator.")
    # Trusted local operator identity: no browser session (see services/hosted/types.py).
    return Actor(row["id"], "admin", row["username"])


def _open(state_dir: Path):
    from services.hosted.artifacts import ArtifactStore
    from services.hosted.operations import HostedOperations
    from services.hosted.store import HostedStore
    store = HostedStore(state_dir / "hosted.sqlite3")
    return store, HostedOperations(store, ArtifactStore(state_dir / "artifacts"), state_dir)


def apply_selection(state_dir: Path, dataset_ref: str, manifest: dict, *, admin: str, options: dict,
                    backup: dict, log=print, expect_revision: int | None = None) -> dict:
    from services.hosted.errors import DomainError
    from services.hosted.types import MutationContext

    store, operations = _open(state_dir)
    actor = _actor(store, admin)
    with store.read_connection() as con:
        plan = build_plan(con, dataset_ref, manifest, **options)
    if plan["blockers"]:
        raise SelectionError("Refusing to apply: " + "; ".join(plan["blockers"]) + ".")
    if expect_revision is not None and plan["dataset"]["revision"] != expect_revision:
        raise SelectionError(f"Refusing to apply: the dataset is at revision {plan['dataset']['revision']}, not the "
                             f"revision {expect_revision} that was reviewed. Make a new dry run.")
    tag = manifest["sha256"][:16]
    dataset_id = plan["dataset"]["id"]
    editor = f"selection-cli-{tag}"
    archived = []
    for number, item in enumerate(plan["archive"], 1):
        image_id = item["image_id"]
        reason = f"Selection {manifest['name']} ({tag}): removed." + (f" {item['reason']}" if item["reason"] else "")
        lease = None
        try:
            lease = store.acquire_editor(actor, image_id, editor)
            # The generation makes the receipt identity new after an undo, so a
            # later apply archives again instead of replaying the old receipt.
            context = MutationContext(image_id, lease["current_version"], lease["generation"], editor,
                                      f"selection-{tag}-archive-{image_id}-g{lease['generation']}")
            result = operations.archive_image(actor, context, reason[:10000])
        except BaseException as error:  # Also an interruption (Ctrl-C, a locked database).
            if lease is not None:
                # Do not leave this tool's own reservation behind: it would make
                # the next run report the image as open in an editor.
                try:
                    store.release_editor(actor, MutationContext(image_id, lease["current_version"], lease["generation"], editor,
                                                                f"selection-{tag}-release-{image_id}-g{lease['generation']}"))
                except Exception:
                    pass
            if not isinstance(error, DomainError):
                raise
            raise SelectionError(f"Archiving {item['filename']} failed ({error.code}) after {len(archived)} of "
                                 f"{len(plan['archive'])}; run the same command again to continue. Images archived so far "
                                 "carry this selection's tag, so --undo with this run's report (or the completed run's) restores them.") from error
        archived.append({"image_id": image_id, "filename": item["filename"], "archive_id": result["archive_id"]})
        if number % 100 == 0:
            log(f"  archived {number:,} of {len(plan['archive']):,}")
    split_result = None
    with store.read_connection() as con:
        after_archive = build_plan(con, dataset_ref, manifest, **options)
        rows, _cohorts, _labels = store._split_population(con, dataset_id)
    changes = after_archive["split_changes"]
    if changes:
        assignments = {item["image_id"]: item["to"] for item in changes}
        expected = {i: {"expected_version": rows[i]["current_version"], "generation": rows[i]["generation"]} for i in assignments}
        revision = after_archive["dataset"]["revision"]
        try:
            split_result = store.set_splits(actor, dataset_id, assignments, revision, expected,
                                            f"selection-{tag}-splits-r{revision}")
        except DomainError as error:
            raise SelectionError(f"Setting splits failed ({error.code}); archives already made are kept. "
                                 "Run the same command again once the cause is fixed.") from error
    return {
        "format": "tator-selection-apply-v1", "applied_at": datetime.now(timezone.utc).isoformat(),
        "state_dir": str(state_dir), "dataset_id": dataset_id, "dataset_name": plan["dataset"]["name"],
        "manifest": plan["manifest"], "admin": admin, "backup": backup,
        "archived": archived, "already_archived": plan["remove_already_archived"],
        "split_changes": [{"image_id": c["image_id"], "filename": c["filename"], "from": c["from"], "to": c["to"]} for c in changes],
        "split_counts": split_result["counts"] if split_result else after_archive["confirmed_splits_after"],
        "skipped": {"not_confirmed": plan["not_confirmed"], "keep_but_archived": plan["keep_but_archived"],
                    "missing": plan["missing"], "ambiguous": sorted(plan["ambiguous"])},
    }


def undo_selection(state_dir: Path, report: dict, *, admin: str, log=print) -> dict:
    from services.hosted.errors import DomainError

    store, operations = _open(state_dir)
    actor = _actor(store, admin)
    dataset_id = report["dataset_id"]
    restored, already = [], []
    # An apply that stopped partway and was run again lists the first run's
    # archives only as "already archived". They carry this selection's tag in
    # their reason, so they are found in the database and restored as well.
    tag = report["manifest"]["sha256"][:16]
    listed = {item["archive_id"]: item for item in report.get("archived", [])}
    with store.read_connection() as con:
        for row in con.execute(
                "SELECT a.id,i.filename FROM hosted_archives a JOIN hosted_images i ON i.id=a.target_id "
                "WHERE a.dataset_id=? AND a.kind='image' AND a.state='archived' AND instr(a.reason, ?)>0",
                (dataset_id, f"({tag}): removed.")):
            listed.setdefault(row[0], {"archive_id": row[0], "filename": row[1]})
    for item in listed.values():
        try:
            operations.restore_archive(actor, item["archive_id"], f"undo-{item['archive_id']}")
            restored.append(item["archive_id"])
        except DomainError as error:
            if error.code != "archive_already_restored":
                raise SelectionError(f"Restoring {item['filename']} failed ({error.code}).") from error
            already.append(item["archive_id"])
    reverted, changed_since = {}, []
    with store.read_connection() as con:
        rows, _cohorts, _labels = store._split_population(con, dataset_id)
        revision = con.execute("SELECT revision FROM hosted_datasets WHERE id=?", (dataset_id,)).fetchone()[0]
    for change in report.get("split_changes", []):
        row = rows.get(change["image_id"])
        if row is None or row["split"] != change["to"]:
            changed_since.append(change["filename"])
            continue
        reverted[change["image_id"]] = change["from"]
    if reverted:
        expected = {i: {"expected_version": rows[i]["current_version"], "generation": rows[i]["generation"]} for i in reverted}
        try:
            store.set_splits(actor, dataset_id, reverted, revision, expected,
                             f"undo-selection-{report['manifest']['sha256'][:16]}-splits-r{revision}")
        except DomainError as error:
            raise SelectionError(f"Restoring splits failed ({error.code}); restored archives are kept.") from error
    return {"restored_archives": len(restored), "already_restored": len(already),
            "splits_reverted": len(reverted), "splits_changed_since": changed_since}


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, default=os.environ.get("TATOR_HOSTED_STATE_DIR"),
                        help="Hosted state directory (contains hosted.sqlite3); default TATOR_HOSTED_STATE_DIR")
    parser.add_argument("--dataset", help="Dataset id or exact name")
    parser.add_argument("--manifest", type=Path, help="Selection manifest JSON")
    parser.add_argument("--match", choices=("basename", "exact", "stem"), default="basename",
                        help="How names are compared: file name without folders (default), the stored name, or without extension")
    parser.add_argument("--ambiguous", choices=("refuse", "skip", "all"), default="refuse",
                        help="A name that matches several images: refuse (default), leave those images alone, or apply to all of them")
    parser.add_argument("--allow-missing", action="store_true", help="Proceed although some names are not in the dataset")
    parser.add_argument("--report", type=Path, help="Write the JSON report here")
    parser.add_argument("--apply", action="store_true", help="Make the changes (default: dry run, nothing written)")
    parser.add_argument("--undo", type=Path, metavar="APPLY_REPORT", help="Undo an earlier --apply using its report")
    parser.add_argument("--admin", help="Enabled administrator username recorded as the actor (--apply/--undo)")
    parser.add_argument("--backup-dir", type=Path, help="Take an online database backup here first (--apply/--undo)")
    parser.add_argument("--backup-file", type=Path, help="Use an existing backup taken just before instead of --backup-dir")
    parser.add_argument("--expect-revision", type=int, metavar="N",
                        help="With --apply: refuse unless the dataset is still at this revision (printed by the dry run)")
    args = parser.parse_args(argv)
    if not args.state_dir:
        parser.error("--state-dir (or TATOR_HOSTED_STATE_DIR) is required.")
    database = args.state_dir / "hosted.sqlite3"
    if not database.is_file():
        parser.error(f"{database} does not exist.")
    try:
        if args.undo or args.apply:
            if not args.admin:
                parser.error("--admin is required to change the dataset.")
            if bool(args.backup_dir) == bool(args.backup_file):
                parser.error("Give exactly one of --backup-dir (take a backup now) or --backup-file (existing backup).")
            backup = check_backup(args.backup_file) if args.backup_file else backup_database(database, args.backup_dir)
            print(f"Backup {backup['path']} sha256 {backup['sha256']}")
        if args.undo:
            report = json.loads(args.undo.read_text())
            # An unfinished run's marker names the dataset and the tag, so its archives can be restored too.
            if report.get("format") not in ("tator-selection-apply-v1", "tator-selection-apply-incomplete") or "dataset_id" not in report:
                parser.error("--undo needs the JSON report written by --apply.")
            result = undo_selection(args.state_dir, report, admin=args.admin)
            print(json.dumps(result, indent=1))
            return 0
        if not args.dataset or not args.manifest:
            parser.error("--dataset and --manifest are required.")
        manifest = load_manifest(args.manifest)
        options = {"match": args.match, "ambiguous": args.ambiguous, "allow_missing": args.allow_missing}
        if not args.apply:
            con = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
            con.row_factory = sqlite3.Row
            try:
                con.execute("BEGIN")
                report = build_plan(con, args.dataset, manifest, **options)
            finally:
                con.close()
            print("DRY RUN: nothing was changed.")
            print_report(report)
            if args.report:
                args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False))
                print(f"Report written to {args.report}")
            return 1 if report["blockers"] else 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = args.report or Path(f"selection-apply-{manifest['sha256'][:12]}-{stamp}.json")
        # Reserve the report before anything changes: finding out afterwards
        # that it cannot be written would lose the record the undo reads.
        con = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            dataset_id = _dataset(con, args.dataset)["id"]
        finally:
            con.close()
        try:
            with out.open("x") as stream:
                json.dump({"format": "tator-selection-apply-incomplete", "started_at": stamp, "dataset_id": dataset_id,
                           "manifest": {"name": manifest["name"], "sha256": manifest["sha256"]}}, stream)
        except FileExistsError:
            # The marker of an apply that stopped partway may be replaced by the run that finishes it.
            try:
                unfinished = json.loads(out.read_text()).get("format") == "tator-selection-apply-incomplete"
            except (OSError, ValueError, AttributeError):
                unfinished = False
            if not unfinished:
                raise SelectionError(f"{out} already exists; give another --report path. Nothing was changed.") from None
        result = apply_selection(args.state_dir, args.dataset, manifest, admin=args.admin, options=options, backup=backup,
                                 expect_revision=args.expect_revision)
        with out.open("w") as stream:
            json.dump(result, stream, indent=1, ensure_ascii=False)
        print(f"Archived {len(result['archived']):,} image(s) ({len(result['already_archived']):,} were already archived); "
              f"changed {len(result['split_changes']):,} split(s). Confirmed splits now: {result['split_counts']}")
        print(f"Apply report: {out}")
        print("Undo: python -m tools.hosted_apply_selection --state-dir " + str(args.state_dir)
              + f" --undo {out} --admin {args.admin} --backup-dir {args.backup_dir or args.backup_file.parent}")
        return 0
    except SelectionError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
