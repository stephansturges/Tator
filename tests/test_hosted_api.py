from __future__ import annotations

import io
import uuid

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from hosted_app import create_app


PASSWORD = "fixture password sufficiently long"


def op():
    return str(uuid.uuid4())


def login(app, username="administrator"):
    client = TestClient(app)
    response = client.post("/api/hosted/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200, response.text
    body = response.json()
    client.headers.update({"x-tator-csrf": body["csrf"], "x-tator-instance": body["instance_id"]})
    return client


@pytest.fixture
def application(tmp_path):
    app = create_app(tmp_path / "state", testing=True)
    app.state.auth.bootstrap("administrator", PASSWORD)
    return app


def provision(client, username):
    response = client.post("/api/hosted/users", json={"username": username})
    assert response.status_code == 200, response.text
    user = response.json()
    assert client.post("/api/hosted/redeem", json={"token": user["invite_token"], "password": PASSWORD}).status_code == 200
    return user


def dataset(client):
    response = client.post("/api/hosted/datasets", json={"name": "Hosted test", "classes": ["Vehicle"], "operation_id": op()})
    assert response.status_code == 200, response.text
    return response.json()


def upload(client, dataset_id, *, color="orange"):
    content = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(content, format="PNG")
    response = client.post(f"/api/hosted/datasets/{dataset_id}/incoming", files={"file": ("image.png", content.getvalue(), "image/png")}, data={"operation_id": op()})
    assert response.status_code == 200, response.text
    return response.json()


def context(record, editor="fixture-editor-one"):
    return {"expected_version": record["current_version"], "generation": record["generation"], "editor_id": editor, "operation_id": op()}


def acquire(client, image, editor="fixture-editor-one", **extra):
    response = client.post(f"/api/hosted/images/{image['id']}/editor", json={"editor_id": editor, "expected_version": image["current_version"], "generation": image["generation"], **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_real_auth_csrf_revocation_and_last_admin(application):
    anon = TestClient(application)
    assert anon.get("/api/hosted/datasets").status_code == 401
    admin = login(application)
    auth = admin.get("/api/hosted/session").json()
    assert auth["csrf"] == admin.headers["x-tator-csrf"]  # another tab does not invalidate saves
    assert admin.post("/api/hosted/datasets", headers={"x-tator-csrf": "wrong"}, json={"name": "x", "operation_id": op()}).status_code == 403
    assert admin.post("/api/hosted/datasets", headers={"x-tator-instance": "restored-other-server"}, json={"name": "x", "operation_id": op()}).status_code == 409
    assert admin.post("/api/hosted/login", headers={"origin": "https://elsewhere.invalid"}, json={"username": "administrator", "password": PASSWORD}).status_code == 403
    user_id = auth["user"]["user_id"]
    assert admin.patch(f"/api/hosted/users/{user_id}", json={"role": "annotator", "disabled": False, "expected_role": "admin", "expected_disabled": False}).status_code == 409
    user = provision(admin, "alice")
    alice = login(application, "alice")
    assert alice.get("/api/hosted/users").status_code == 403
    # Another tab can replace the shared cookie; the old tab's read proof must
    # not silently turn its existing workspace into a different user's view.
    assert alice.get('/api/hosted/datasets', headers={'x-tator-csrf': auth['csrf']}).status_code == 403
    assert alice.get('/api/hosted/datasets', headers={'x-tator-instance': 'restored-other-server'}).status_code == 409
    assert admin.patch(f"/api/hosted/users/{user['id']}", json={"role": "annotator", "disabled": True, "expected_role": "annotator", "expected_disabled": False}).status_code == 200
    assert alice.get("/api/hosted/session").status_code == 401


def test_full_incoming_review_admission_and_receipt_recovery(application):
    admin = login(application)
    alice_user = provision(admin, "alice")
    provision(admin, "bob")
    alice, bob = login(application, "alice"), login(application, "bob")
    ds = dataset(admin)
    image = upload(admin, ds["id"])
    expected = {image["id"]: {"expected_version": image["current_version"], "generation": image["generation"]}}
    response = admin.post(f"/api/hosted/datasets/{ds['id']}/assignments", json={"image_ids": [image["id"]], "annotator_id": alice_user["id"], "expected": expected, "operation_id": op()})
    assert response.status_code == 200, response.text
    image = response.json()["images"][0]
    assert bob.get(f"/api/hosted/images/{image['id']}/media").status_code == 404
    assert admin.post(f"/api/hosted/images/{image['id']}/editor", json={"editor_id": "administrator-tab"}).status_code == 409
    assert alice.get(f"/api/hosted/images/{image['id']}/media").status_code == 200
    image = acquire(alice, image)
    saved = alice.post(f"/api/hosted/images/{image['id']}/save", json={**context(image), "annotations": {"objects": [], "caption": "A reviewed empty frame", "alternate_captions": ["Nothing to label"]}, "negative": True})
    assert saved.status_code == 200, saved.text
    image = saved.json()
    def confirmed(client):
        created = client.post(f"/api/hosted/datasets/{ds['id']}/snapshots", json={"operation_id": op()}).json()
        return client.get(f"/api/hosted/snapshots/{created['snapshot_id']}").json()["manifest"]
    assert confirmed(admin)["images"] == []
    submission = context(image)
    response = alice.post(f"/api/hosted/images/{image['id']}/submit", json=submission)
    assert response.status_code == 200, response.text
    submitted = response.json()
    replay = alice.post(f"/api/hosted/images/{image['id']}/submit", json=submission)
    assert replay.status_code == 403 and replay.json()["commit_outcome"] == "committed"
    assert replay.json()["operation_id"] == submission["operation_id"] and replay.json()["result_restricted"] is True
    assert alice.get(f"/api/hosted/images/{image['id']}/media").status_code == 404
    image = acquire(admin, submitted, "administrator-tab")
    returned = admin.post(f"/api/hosted/images/{image['id']}/return", json={**context(image, "administrator-tab"), "feedback": "Please check the upper edge."})
    assert returned.status_code == 200, returned.text
    # Returned work arrives unchecked (here: no longer marked empty); the annotator confirms it again.
    assert returned.json()["complete"] is False and returned.json()["negative"] is False
    image = acquire(alice, returned.json())
    rechecked = alice.post(f"/api/hosted/images/{image['id']}/save", json={**context(image), "annotations": alice.get(f"/api/hosted/images/{image['id']}").json()["annotations"], "negative": True})
    assert rechecked.status_code == 200, rechecked.text
    image = {**image, **rechecked.json()}
    resubmitted = alice.post(f"/api/hosted/images/{image['id']}/submit", json=context(image))
    assert resubmitted.status_code == 200, resubmitted.text
    image = acquire(admin, resubmitted.json(), "administrator-tab")
    approval = context(image, "administrator-tab")
    accepted = admin.post(f"/api/hosted/images/{image['id']}/approve", json=approval)
    assert accepted.status_code == 200, accepted.text
    # Lost reply recovery, including a completely new app using the same database.
    restarted = create_app(application.state.root, testing=True)
    again = login(restarted)
    assert again.post(f"/api/hosted/images/{image['id']}/approve", json=approval).json() == accepted.json()
    snapshot = confirmed(again)
    assert len(snapshot["images"]) == 1
    assert snapshot["images"][0]["annotations"]["alternate_captions"] == ["Nothing to label"]
    assert snapshot["images"][0]["version_id"] == image["current_version"]
    assert again.get(f"/api/hosted/receipts/{approval['operation_id']}").json()["result"] == accepted.json()


def test_save_rejection_certifies_only_rolled_back_validation(application):
    admin = login(application)
    ds = dataset(admin)
    image = acquire(admin, upload(admin, ds["id"]))
    base = f"/api/hosted/images/{image['id']}"
    command = {**context(image), "annotations": {"objects": [], "alternate_captions": [{
        "caption": "A scene", "generated_qa_pairs": [{"question": "Color?", "answer": "Orange", "metadata": {"validated_against": 17}}]}]}}
    rejected = admin.post(base + "/save", json=command)
    assert rejected.status_code == 422
    assert rejected.json()["commit_outcome"] == "rejected"
    assert rejected.json()["operation_id"] == command["operation_id"]
    assert admin.get(f"/api/hosted/receipts/{command['operation_id']}").json() is None
    assert admin.get(base).json()["current_version"] == image["current_version"]
    corrected = {**command, "operation_id": op(), "annotations": {"objects": [], "caption": "Corrected"}}
    saved = admin.post(base + "/save", json=corrected)
    assert saved.status_code == 200
    assert admin.post(base + "/save", json=corrected).json() == saved.json()
    conflict = admin.post(base + "/save", json={**corrected, "operation_id": op()})
    assert conflict.status_code == 409 and "commit_outcome" not in conflict.json()
    reused = admin.post(base + "/save", json={**corrected, "annotations": {"objects": []}})
    assert reused.status_code == 409 and "commit_outcome" not in reused.json()


def test_nested_assignment_archive_requests_and_legacy_retry(application):
    admin = login(application)
    user = provision(admin, "alice")
    ds = dataset(admin)
    image = upload(admin, ds["id"])
    base = f"/api/hosted/datasets/{ds['id']}"
    for outer in (None, [], "oops", 17):
        command = {"operation_id": op(), "image_ids": [image["id"]], "annotator_id": user["id"], "expected": outer}
        assert admin.post(base + "/assignments", json=command).status_code == 422
        assert admin.post(base + "/archive", json={"operation_id": op(), "expected_images": outer, "expected_revision": ds["revision"]}).status_code == 422
    for bad in (None, 17, [], "oops", {}, {"version_id": image["current_version"], "generation": True}):
        command = {"operation_id": op(), "image_ids": [image["id"]], "annotator_id": user["id"], "expected": {image["id"]: bad}}
        assert admin.post(base + "/assignments", json=command).status_code == 422
        archive = {"operation_id": op(), "expected_images": {image["id"]: bad}, "expected_revision": ds["revision"]}
        assert admin.post(base + "/archive", json=archive).status_code == 422
        assert admin.get(f"/api/hosted/receipts/{command['operation_id']}").json() is None
    legacy = {"version_id": image["current_version"], "generation": image["generation"], "legacy_extra": "preserved"}
    command = {"operation_id": op(), "image_ids": [image["id"]], "annotator_id": user["id"], "expected": {image["id"]: legacy}}
    result = admin.post(base + "/assignments", json=command)
    assert result.status_code == 200, result.text
    assert admin.post(base + "/assignments", json=command).json() == result.json()
    import hashlib
    import json
    payload = dict(dataset_id=ds["id"], image_ids=[image["id"]], annotator_id=user["id"], expected=command["expected"])
    digest = hashlib.sha256(json.dumps({"operation": "assign", "payload": payload}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    with application.state.store.read_connection() as con:
        assert con.execute("SELECT request_hash FROM hosted_receipts WHERE operation_id=?", (command["operation_id"],)).fetchone()[0] == digest


@pytest.mark.parametrize('old_extra', [{'editor_id': None}, {'editor_id': 17}, {'editor_id': []}, {'editor_id': ''}, {'version_id': 17}])
def test_old_assignment_receipt_preserves_ignored_extra(application, monkeypatch, old_extra):
    admin = login(application)
    user = provision(admin, 'alice')
    ds = dataset(admin)
    image = upload(admin, ds['id'])
    body = {'operation_id': op(), 'image_ids': [image['id']], 'annotator_id': user['id'],
            'expected': {image['id']: {'expected_version': image['current_version'],
                                     'generation': image['generation'], **old_extra}}}
    route = f"/api/hosted/datasets/{ds['id']}/assignments"
    if 'editor_id' in old_extra:
        assert admin.post(route, json=body).status_code == 422
    actor = application.state.auth.authenticate(admin.cookies.get('tator_session'))
    # Only recreate the historical admission rule: old assignment did not
    # consume editor_id. All authority, transaction and receipt code stays real.
    with monkeypatch.context() as old:
        old.setattr('services.hosted.store.validate_precondition', lambda value, **kwargs: value)
        original = application.state.store.assign(actor, ds['id'], body['image_ids'], user['id'], body['operation_id'], body['expected'])
    replay = admin.post(route, json=body)
    assert replay.status_code == 200 and replay.json() == original
    # A different command is not a replay: the already-assigned image now
    # conflicts. Invalid editor fields on a new eligible image failed above.
    assert admin.post(route, json={**body, 'operation_id': op()}).status_code == 409


def test_login_link_is_single_use_and_passwords_are_argon2(application):
    admin = login(application)
    created = admin.post("/api/hosted/users", json={"username": "new-person"}).json()
    token = created["invite_token"]
    assert admin.post("/api/hosted/redeem", json={"token": token, "password": PASSWORD}).status_code == 200
    assert admin.post("/api/hosted/redeem", json={"token": token, "password": PASSWORD}).status_code == 400
    with application.state.store.read_connection() as db:
        rows = db.execute("SELECT password_hash FROM hosted_users").fetchall()
        assert all(row[0].startswith("$argon2id$") for row in rows)
        assert not db.execute("SELECT 1 FROM hosted_auth_links WHERE token_hash=?", (token,)).fetchone()


def test_streamed_body_limit_and_preparse_authentication(application):
    anon = TestClient(application)
    def chunks():
        for _ in range(18):
            yield b' ' * (1024 * 1024)
    response = anon.post('/api/hosted/login', content=chunks(), headers={'content-type': 'application/json'})
    assert response.status_code == 413
    # Protected endpoints reject before parsing even a deliberately invalid body.
    response = anon.post('/api/hosted/datasets', content=b'{invalid json', headers={'content-type': 'application/json'})
    assert response.status_code == 401


def test_bulk_review_exact_replay_and_plain_reimport_preserves_labels(application):
    admin = login(application)
    user = provision(admin, "alice")
    alice = login(application, "alice")
    ds = dataset(admin)
    images = []
    for color in ("red", "blue"):
        image = upload(admin, ds["id"], color=color)
        assigned = admin.post(f"/api/hosted/datasets/{ds['id']}/assignments", json={"image_ids": [image["id"]], "annotator_id": user["id"], "operation_id": op(), "expected": {image["id"]: context(image)}}).json()["images"][0]
        image = acquire(alice, assigned)
        image = alice.post(f"/api/hosted/images/{image['id']}/save", json={**context(image), "annotations": {"objects": [], "caption": "Reviewed"}, "complete": True, "negative": True}).json()
        image = alice.post(f"/api/hosted/images/{image['id']}/submit", json=context(image)).json()
        images.append(image)
    images[1] = acquire(admin, images[1], "other-review-tab")
    body = {"operation_id": op(), "editor_id": "bulk-review-tab", "images": [{"image_id": image["id"], "expected_version": image["current_version"], "generation": image["generation"], "operation_id": op()} for image in images]}
    response = admin.post(f"/api/hosted/datasets/{ds['id']}/approve-images", json=body)
    assert response.status_code == 200, response.text
    assert [row["status"] for row in response.json()["images"]] == ["approved", "rejected"]
    assert response.json()["images"][1]["error"] == "editor_lease_conflict"
    assert admin.post(f"/api/hosted/datasets/{ds['id']}/approve-images", json=body).json() == response.json()
    repeated = upload(admin, ds["id"], color="red")
    assert repeated["duplicate"] and repeated["conflict_id"] is None
    actual = admin.get(f"/api/hosted/images/{repeated['id']}").json()
    assert actual["annotations"]["caption"] == "Reviewed" and actual["state"] == "confirmed"


def test_incoming_filters_and_bulk_confirmation_keep_single_approval_admission(application):
    import json
    admin = login(application)
    ds = dataset(admin)
    vehicle = ds["classes"][0]["id"]

    def add(color, annotations=None):
        content = io.BytesIO(); Image.new("RGB", (64, 48), color).save(content, format="PNG")
        data = {"operation_id": op(), **({"annotations": json.dumps(annotations)} if annotations is not None else {})}
        response = admin.post(f"/api/hosted/datasets/{ds['id']}/incoming", files={"file": (f"{color}.png", content.getvalue(), "image/png")}, data=data)
        assert response.status_code == 200, response.text
        return response.json()

    box = {"objects": [{"id": "o1", "class_id": vehicle, "bbox": [4, 4, 20, 20]}]}
    labelled, open_tab, empty, flagged, changed = (add("red", box), add("green", box), add("blue"),
                                                   add("white", {**box, "migration": {"review_required": "duplicate_labels_differ"}}), add("black"))

    def queue(name, **extra):
        query = {"dataset_id": ds["id"], "queue": name, "include_total": "true", **extra}
        response = admin.get("/api/hosted/queue", params=query)
        assert response.status_code == 200, response.text
        return response.json()

    with_labels, without_labels, decisions = queue("with_labels"), queue("without_labels"), queue("needs_decision")
    assert {row["id"] for row in with_labels["images"]} == {labelled["id"], open_tab["id"], flagged["id"]} and with_labels["total"] == 3
    assert {row["id"] for row in without_labels["images"]} == {empty["id"], changed["id"]}
    assert [row["id"] for row in decisions["images"]] == [flagged["id"]] and decisions["images"][0]["review_required"] == "duplicate_labels_differ"
    assert {row["id"]: row["object_count"] for row in with_labels["images"]}[labelled["id"]] == 1
    open_tab = {**open_tab, **acquire(admin, open_tab, "canvas-tab-editor")}  # an open canvas keeps its lock
    stale = {**changed, "current_version": "version_from_an_older_page"}

    def confirm(mode, rows):
        body = {"operation_id": op(), "editor_id": "bulk-incoming-tab", "mode": mode,
                "images": [{"image_id": row["id"], "expected_version": row["current_version"], "generation": row["generation"], "operation_id": op()} for row in rows]}
        response = admin.post(f"/api/hosted/datasets/{ds['id']}/confirm-incoming", json=body)
        assert response.status_code == 200, response.text
        return body, {row["image_id"]: row for row in response.json()["images"]}

    body, result = confirm("labelled", [labelled, open_tab, flagged, empty])
    assert result[labelled["id"]]["status"] == "approved" and result[labelled["id"]]["result"]["state"] == "confirmed"
    assert {key: result[key].get("error") for key in (open_tab["id"], flagged["id"], empty["id"])} == {
        open_tab["id"]: "editor_lease_conflict", flagged["id"]: "image_needs_decision", empty["id"]: "image_has_no_labels"}
    replay = admin.post(f"/api/hosted/datasets/{ds['id']}/confirm-incoming", json=body).json()["images"]
    assert replay[0]["status"] == "approved" and replay[0]["result"]["confirmed_version"] == result[labelled["id"]]["result"]["confirmed_version"]
    approved = admin.get(f"/api/hosted/images/{labelled['id']}").json()
    assert approved["state"] == "confirmed" and approved["complete"] and approved["annotations"]["objects"] == box["objects"]
    _, background = confirm("background", [empty, stale, flagged])
    assert background[empty["id"]]["status"] == "approved"
    assert background[changed["id"]]["error"] == "annotation_version_changed" and background[flagged["id"]]["error"] == "image_needs_decision"
    record = admin.get(f"/api/hosted/images/{empty['id']}").json()
    assert record["state"] == "confirmed" and record["negative"] and record["annotations"]["objects"] == []
    free = queue("without_labels", not_assigned="true")
    assert [row["id"] for row in free["images"]] == [changed["id"]] and free["total"] == 1
    assert queue("confirmed")["total"] == 2


def test_control_directory_rejects_second_live_process(application):
    # Separate application lifespans share a kernel flock, not an in-memory flag.
    second = create_app(application.state.root, testing=True)
    with TestClient(application):
        with pytest.raises(RuntimeError, match='Another hosted control process'):
            with TestClient(second):
                pass
    with TestClient(second) as client:
        assert client.get('/health').status_code == 200


def test_dataset_guidance_is_admin_only_versioned_and_cannot_replace_models(application):
    admin = login(application)
    ds = dataset(admin)
    provision(admin, 'annotator')
    member = login(application, 'annotator')
    body = {'context': 'Overhead urban scenes', 'labelmap_glossary': 'Vehicle: car, bus', 'expected_revision': ds['revision'], 'operation_id': op()}
    route = f"/api/hosted/datasets/{ds['id']}/guidance"
    assert member.post(route, json=body).status_code == 403
    saved = admin.post(route, json=body)
    assert saved.status_code == 200, saved.text
    assert saved.json()['settings']['context'] == body['context']
    assert admin.post(route, json=body).json() == saved.json()
    assert admin.post(route, json={**body, 'operation_id': op()}).status_code == 409
    assert admin.post(route, json={**body, 'operation_id': op(), 'detector': 'arbitrary'}).status_code == 422


def test_class_retirement_routes_preview_retire_and_restore(application):
    admin = login(application)
    provision(admin, "annotator")
    ds = dataset(admin)
    vehicle = ds["classes"][0]["id"]
    base = f"/api/hosted/datasets/{ds['id']}/classes"
    image = acquire(admin, upload(admin, ds["id"]))
    box = {"objects": [{"id": "one", "class_id": vehicle, "bbox": [1, 2, 10, 12]}]}
    assert admin.post(f"/api/hosted/images/{image['id']}/save", json={**context(image), "annotations": box}).status_code == 200
    # The only class cannot be retired, and the refusal is a sentence.
    only = admin.post(f"{base}/{vehicle}/retire", json={"mode": "delete", "operation_id": op(), "expected_class_version": 0})
    assert only.status_code == 409 and only.json() == {"error": "class_last_active", "detail": "A dataset needs at least one class. Add another class before retiring this one."}
    bus = admin.post(base, json={"name": "Bus", "operation_id": op(), "expected_class_version": 0}).json()["class"]["id"]
    assert login(application, "annotator").get(f"{base}/{vehicle}/retirement").status_code == 403
    preview = admin.get(f"{base}/{vehicle}/retirement").json()
    assert (preview["images"], preview["boxes"], preview["open_now"], preview["class_version"]) == (1, 1, 1, 1)
    assert preview["in_progress"] == {"images": 1, "boxes": 1} and preview["targets"] == [{"id": bus, "name": "Bus"}]
    body = {"mode": "merge", "target_class_id": bus, "operation_id": op(), "expected_class_version": 1}
    retired = admin.post(f"{base}/{vehicle}/retire", json=body)
    assert retired.status_code == 200, retired.text
    assert admin.post(f"{base}/{vehicle}/retire", json=body).json() == retired.json()
    assert (retired.json()["boxes"], retired.json()["target"], retired.json()["class_version"]) == (1, {"id": bus, "name": "Bus"}, 2)
    classes = admin.get(f"/api/hosted/datasets/{ds['id']}").json()["classes"]
    assert [(row["name"], row["position"], row["retired"], row.get("merged_into")) for row in classes] == [("Bus", 0, 0, None), ("Vehicle", 1, 1, bus)]
    assert admin.get(f"/api/hosted/images/{image['id']}").json()["annotations"]["objects"][0]["class_id"] == bus
    # A request for a class of that name says to restore it.
    request = admin.post(f"/api/hosted/datasets/{ds['id']}/class-requests", json={"name": "vehicle", "reason": "Needed again", "operation_id": op()}).json()
    approve = {"approved": True, "operation_id": op(), "expected_class_version": 2}
    refused = admin.post(f"/api/hosted/class-requests/{request['id']}/resolve", json=approve)
    assert refused.status_code == 409 and refused.json()["error"] == "class_name_retired" and "Restore it under Retired classes" in refused.json()["detail"]
    restored = admin.post(f"{base}/{vehicle}/restore", json={"operation_id": op(), "expected_class_version": 2})
    assert restored.status_code == 200 and restored.json()["class_version"] == 3
    approved = admin.post(f"/api/hosted/class-requests/{request['id']}/resolve", json={**approve, "operation_id": op(), "expected_class_version": 3})
    assert approved.status_code == 200 and approved.json()["class_id"] == vehicle
