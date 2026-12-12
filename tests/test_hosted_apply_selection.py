"""Operator selection tool: dry run writes nothing; apply archives and splits through the store; undo restores."""
import json
import sqlite3

from tools import hosted_apply_selection as tool
from test_hosted_store import ADMIN, dataset, imported, store  # noqa: F401  (fixture)
from test_hosted_splits import confirmed


def _splits(store, ds):
    with store.read_connection() as con:
        return {row["filename"]: row["split"] for row in con.execute(
            "SELECT filename,split FROM hosted_images WHERE dataset_id=? AND id NOT IN (SELECT image_id FROM hosted_archived_images)", (ds["id"],))}


def test_apply_reapply_and_undo_go_through_the_store(store, tmp_path, capsys):
    ds = dataset(store)
    images = {name: confirmed(store, ds, name) for name in ("a", "b", "c", "d")}
    imported(store, ds, "incoming")
    manifest = tmp_path / "selection.json"
    manifest.write_text(json.dumps({"format": tool.FORMAT, "keep": [{"name": "a.png", "split": "test"}, {"name": "b.png", "split": "val"}, "c.png", "incoming.png"],
                                    "remove": [{"name": "d.png", "reason": "near duplicate of a.png"}, "missing.png"]}))
    base = ["--state-dir", str(tmp_path), "--dataset", ds["id"], "--manifest", str(manifest)]
    before = (tmp_path / "hosted.sqlite3").read_bytes()
    assert tool.main(base) == 1  # A name is missing: blocked until allowed.
    assert tool.main(base + ["--allow-missing", "--report", str(tmp_path / "plan.json")]) == 0
    assert (tmp_path / "hosted.sqlite3").read_bytes() == before
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert [item["filename"] for item in plan["archive"]] == ["d.png"] and plan["missing"]["remove"] == ["missing.png"]
    assert [item["filename"] for item in plan["not_confirmed"]] == ["incoming.png"]

    apply = base + ["--allow-missing", "--apply", "--admin", ADMIN.username, "--backup-dir", str(tmp_path / "backups")]
    assert tool.main(apply + ["--report", str(tmp_path / "applied.json")]) == 0
    assert _splits(store, ds) == {"a.png": "test", "b.png": "val", "c.png": "train", "incoming.png": "train"}
    with store.read_connection() as con:
        assert con.execute("SELECT COUNT(*) FROM hosted_events WHERE image_id=? AND kind='image_archived'", (images["d"]["id"],)).fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM hosted_receipts WHERE operation='archive_image'").fetchone()[0] == 1
    assert any(event["kind"] == "split_changed" for event in store.history(ADMIN, images["a"]["id"])["events"])
    backup = sorted((tmp_path / "backups").glob("hosted-before-selection-*.sqlite3"))
    assert len(backup) == 1 and sqlite3.connect(backup[0]).execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    assert tool.main(apply + ["--report", str(tmp_path / "again.json")]) == 0  # Idempotent.
    again = json.loads((tmp_path / "again.json").read_text())
    assert again["archived"] == [] and again["split_changes"] == [] and len(again["already_archived"]) == 1

    undo = ["--state-dir", str(tmp_path), "--undo", str(tmp_path / "applied.json"), "--admin", ADMIN.username,
            "--backup-file", str(backup[0])]
    assert tool.main(undo) == 0
    assert _splits(store, ds) == {name + ".png": "train" for name in ("a", "b", "c", "d", "incoming")}
    # Applying again after an undo archives again (no stale receipt replay).
    assert tool.main(apply + ["--report", str(tmp_path / "reapplied.json")]) == 0
    assert "d.png" not in _splits(store, ds) and _splits(store, ds)["a.png"] == "test"
    capsys.readouterr()


def test_ambiguous_names_are_refused_unless_resolved(store, tmp_path):
    ds = dataset(store)
    confirmed(store, ds, "a")
    confirmed(store, ds, "folder/a")
    manifest = tool.load_manifest(_write(tmp_path, {"remove": ["a.png"]}))
    with store.read_connection() as con:
        refused = tool.build_plan(con, ds["id"], manifest)
        skipped = tool.build_plan(con, ds["id"], manifest, ambiguous="skip")
        exact = tool.build_plan(con, ds["id"], manifest, match="exact")
    assert refused["blockers"] and list(refused["ambiguous"]) == ["a.png"]
    assert not skipped["blockers"] and skipped["archive"] == []
    assert not exact["blockers"] and [item["filename"] for item in exact["archive"]] == ["a.png"]


def test_interrupted_apply_releases_its_lease_and_its_report_undoes_it(store, tmp_path, monkeypatch, capsys):
    ds = dataset(store)
    for name in ("a", "b", "c"):
        confirmed(store, ds, name)
    manifest = _write(tmp_path, {"remove": ["a.png", "b.png", "c.png"]})
    report = tmp_path / "applied.json"
    apply = ["--state-dir", str(tmp_path), "--dataset", ds["id"], "--manifest", str(manifest), "--apply",
             "--admin", ADMIN.username, "--backup-dir", str(tmp_path / "backups"), "--report", str(report)]
    real_open = tool._open

    def interrupted(state_dir):
        store_, operations = real_open(state_dir)
        archive, calls = operations.archive_image, []

        def archive_image(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return archive(*args, **kwargs)
        operations.archive_image = archive_image
        return store_, operations
    monkeypatch.setattr(tool, "_open", interrupted)
    try:
        tool.main(apply)
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(tool, "_open", real_open)
    assert len(_splits(store, ds)) == 2
    with store.read_connection() as con:
        assert con.execute("SELECT COUNT(*) FROM hosted_editor_leases").fetchone()[0] == 0
    undo = ["--state-dir", str(tmp_path), "--undo", str(report), "--admin", ADMIN.username, "--backup-dir", str(tmp_path / "backups")]
    assert tool.main(undo) == 0
    assert set(_splits(store, ds)) == {"a.png", "b.png", "c.png"}
    capsys.readouterr()


def _write(tmp_path, data):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path
