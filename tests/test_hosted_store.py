from concurrent.futures import ThreadPoolExecutor
import copy
from hashlib import sha256
import sqlite3

import pytest

from services.hosted.errors import DomainError
from services.hosted.store import HostedStore
from services.hosted.types import Actor, MutationContext


ADMIN = Actor("admin", "admin", "administrator")
ADMIN2 = Actor("admin2", "admin", "other administrator")
ALICE = Actor("alice", "annotator", "alice")
BOB = Actor("bob", "annotator", "bob")


@pytest.fixture
def store(tmp_path):
    # AuthService owns this schema. These rows exercise the store component's
    # actual transaction-time user checks without importing a password service.
    now = [1000.0]
    value = HostedStore(tmp_path / "hosted.sqlite3", clock=lambda: now[0], lease_seconds=30)
    value.test_clock = now
    with value.transaction() as con:
        con.execute("CREATE TABLE hosted_users(id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','annotator')), disabled INTEGER NOT NULL DEFAULT 0,created_at REAL NOT NULL,password_changed_at REAL NOT NULL, display_name TEXT)")
        for actor in (ADMIN, ADMIN2, ALICE, BOB):
            con.execute("INSERT INTO hosted_users(id,username,password_hash,role,disabled,created_at,password_changed_at) VALUES (?,?,? ,?,0,0,0)",
                        (actor.user_id, actor.username, "unused by store tests", actor.role))
    return value


def dataset(store, name="test"):
    return store.create_dataset(ADMIN, name, ["car"], "create-" + name)


def imported(store, ds, name="one", annotations=None):
    return store.import_image(ADMIN, ds["id"], sha256(name.encode()).hexdigest(), name + ".png",
                              annotations, "import-" + ds["id"] + name,
                              width=100, height=80, size_bytes=100)


def objects(ds, object_id="object-1"):
    return {"objects": [{"id": object_id, "class_id": ds["classes"][0]["id"],
                         "bbox": [1, 2, 10, 15]}], "caption": "A car"}


def ctx(image, operation_id, editor="tab"):
    return MutationContext(image["id"], image["current_version"], image["generation"], editor, operation_id)


def expected(images):
    return {image["id"]: {"expected_version": image["current_version"], "generation": image["generation"]}
            for image in images}


def assigned(store, ds, image, user=ALICE):
    return store.assign(ADMIN, ds["id"], [image["id"]], user.user_id,
                        "assign-" + image["id"], expected([image]))["images"][0]


def error(code, callback):
    with pytest.raises(DomainError) as exc:
        callback()
    assert exc.value.code == code


@pytest.mark.parametrize("separator", list("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"))
def test_class_line_delimiters_reject_at_every_mutation(store, separator):
    ds = dataset(store)
    invalid = "Road" + separator + "Vehicle"
    error("invalid_class_name", lambda: store.create_dataset(ADMIN, "bad", [invalid], "bad-create"))
    error("invalid_class_name", lambda: store.add_class(ADMIN, ds["id"], invalid, "bad-add", ds["class_version"]))
    error("invalid_class_name", lambda: store.rename_class(ADMIN, ds["id"], ds["classes"][0]["id"], invalid, "bad-rename", ds["class_version"]))
    error("invalid_class_name", lambda: store.request_class(ADMIN, ds["id"], invalid, "Requested class", "bad-request"))
    error("invalid_class_name", lambda: store.import_yolo_image(ADMIN, ds["id"], sha256(b"new").hexdigest(), "new.png", "0 .5 .5 .2 .2", [invalid], ds["class_version"], "bad-import", width=100, height=80, size_bytes=100))
    assert store.get_dataset(ADMIN, ds["id"])["classes"] == ds["classes"]
    assert store.receipt(ADMIN, "bad-create") is None


def test_old_class_command_replay_precedes_new_delimiter_validation(store):
    ds = dataset(store)
    payload = {"dataset_id": ds["id"], "name": "Old\u2028Name", "expected_class_version": ds["class_version"]}
    historical = {"class": {"id": "historic", "name": payload["name"], "position": 1}, "class_version": 1}
    store._command(ADMIN, "old-add", "add_class", payload, lambda con: historical, admin=True)
    assert store.add_class(ADMIN, ds["id"], payload["name"], "old-add", ds["class_version"]) == historical
    changed = store.add_class(ADMIN, ds["id"], "Véhicule", "unicode-add", ds["class_version"])
    assert changed["class"]["name"] == "Véhicule"


def test_direct_approval_negative_and_canonical_snapshot_survive_lost_reply(store):
    ds = dataset(store)
    image = imported(store, ds)
    assert store.snapshot(ADMIN, ds["id"])["images"] == []
    lease = store.acquire_editor(ADMIN, image["id"], "tab")
    draft = store.save(ADMIN, ctx(lease, "empty-review"), {"objects": []}, complete=True)
    error("empty_annotation_requires_negative_review", lambda: store.approve(ADMIN, ctx(draft, "approve-empty")))
    assert store.snapshot(ADMIN, ds["id"])["images"] == []
    negative = store.save(ADMIN, ctx(draft, "negative-review"), {"objects": []}, negative=True)
    approval = ctx(negative, "approve-negative")
    approved = store.approve(ADMIN, approval)
    assert approved["state"] == "confirmed" and approved["dataset_revision"] == 1
    reopened = HostedStore(store.path, clock=store.clock)
    assert reopened.approve(ADMIN, approval) == approved
    assert reopened.receipt(ADMIN, "approve-negative")["result"] == approved
    assert reopened.receipt(ALICE, "approve-negative") is None
    error("operation_id_reused", lambda: reopened.approve(ADMIN, approval, "different request"))
    frozen = reopened.create_snapshot(ADMIN, ds["id"], "freeze", "before edit")
    canonical = reopened.acquire_editor(ADMIN, image["id"], "new-tab")
    changed = reopened.save(ADMIN, ctx(canonical, "canonical-edit", "new-tab"), objects(ds), complete=True)
    assert changed["dataset_revision"] == 2
    assert reopened.snapshot(ADMIN, ds["id"])["images"][0]["annotations"] == objects(ds)
    assert reopened.get_snapshot(ADMIN, frozen["snapshot_id"])["manifest"]["images"][0]["negative"] == 1
    error("image_not_found", lambda: reopened.image(ALICE, image["id"]))
    error("admin_required", lambda: reopened.snapshot(ALICE, ds["id"]))
    with reopened.transaction() as con:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            con.execute("UPDATE hosted_annotation_versions SET complete=0 WHERE id=?", (negative["current_version"],))


def test_dataset_settings_patch_receipt_survives_unrelated_changes(store):
    ds = dataset(store)
    selected = store.patch_dataset_settings(ADMIN, ds["id"], {"detector_model_id": "detector-a"}, ds["revision"], "choose-detector")
    unrelated = store.patch_dataset_settings(ADMIN, ds["id"], {"recipe": {"weight": 0.8}}, selected["revision"], "change-recipe")
    assert unrelated["settings"] == {"detector_model_id": "detector-a", "recipe": {"weight": 0.8}}
    assert store.patch_dataset_settings(ADMIN, ds["id"], {"detector_model_id": "detector-a"}, ds["revision"], "choose-detector") == selected
    assert store.get_dataset(ADMIN, ds["id"])["settings"] == unrelated["settings"]
    error("dataset_revision_changed", lambda: store.patch_dataset_settings(ADMIN, ds["id"], {"detector_model_id": "detector-b"}, ds["revision"], "stale-choice"))
    error("operation_id_reused", lambda: store.patch_dataset_settings(ADMIN, ds["id"], {"detector_model_id": "detector-b"}, ds["revision"], "choose-detector"))
    frozen = store.create_snapshot(ADMIN, ds["id"], "settings-snapshot")
    assert frozen["manifest"]["settings"] == unrelated["settings"]


def test_assignment_submission_return_correction_preserves_exact_versions_and_receipts(store):
    ds = dataset(store)
    one, two = imported(store, ds, "one"), imported(store, ds, "two")
    assignment = store.assign(ADMIN, ds["id"], [one["id"], two["id"]], ALICE.user_id, "batch", expected([one, two]))
    assert len(store.list_images(ALICE)) == 2 and not store.list_images(BOB)
    assert len(store.list_datasets(ALICE)) == 1 and not store.list_datasets(BOB)
    error("image_owned_by_annotator", lambda: store.acquire_editor(ADMIN, one["id"], "admin-tab"))
    error("image_not_found", lambda: store.image(BOB, one["id"]))
    lease = store.acquire_editor(ALICE, one["id"], "tab")
    draft = store.save(ALICE, ctx(lease, "alice-save"), objects(ds), complete=True)
    submission_context = ctx(draft, "alice-submit")
    submitted = store.submit(ALICE, submission_context)
    error("committed_result_restricted", lambda: store.submit(ALICE, submission_context))
    assert len(store.list_images(ALICE)) == 1 and not store.snapshot(ADMIN, ds["id"])["images"]
    assert store.image(ALICE, two["id"])["assignment_id"] == assignment["assignment_id"]
    error("image_not_found", lambda: store.save(ALICE, ctx(submitted, "late-save"), objects(ds)))
    review = store.acquire_editor(ADMIN, one["id"], "tab")
    returned = store.return_image(ADMIN, ctx(review, "return"), "Please include the second car.")
    assert returned["state"] == "returned" and returned["generation"] > submitted["generation"]
    lease = store.acquire_editor(ALICE, one["id"], "tab")
    second = objects(ds)
    second["objects"].append({"id": "object-2", "class_id": ds["classes"][0]["id"], "bbox": [30, 30, 10, 10]})
    saved = store.save(ALICE, ctx(lease, "second-save"), second, complete=True)
    store.submit(ALICE, ctx(saved, "second-submit"))
    review = store.acquire_editor(ADMIN2, one["id"], "tab")
    corrected = store.save(ADMIN2, ctx(review, "admin-correction"), {**second, "caption": "Two cars"}, complete=True)
    approved = store.approve(ADMIN2, ctx(corrected, "admin-approval"))
    assert approved["state"] == "confirmed"
    history = store.history(ADMIN, one["id"])
    assert [row["version_id"] for row in history["submissions"]] == [draft["current_version"], saved["current_version"]]
    assert {row["action"] for row in history["reviews"]} == {"returned", "approved"}
    assert history["reviews"][0]["feedback"] == "Please include the second car."
    error("committed_result_restricted", lambda: store.submit(ALICE, submission_context))  # committed without disclosure or another handoff
    assert store.snapshot(ADMIN, ds["id"])["images"][0]["version_id"] == corrected["current_version"]
    statuses = store.own_submission_status(ALICE)
    assert [row["status"] for row in statuses] == ["approved", "returned"]
    assert all("annotations" not in row and "media_hash" not in row for row in statuses)
    assert not store.own_submission_status(BOB)


def test_return_keeps_numbered_review_marks_for_the_annotator(store):
    ds = dataset(store)
    one = imported(store, ds, "one")
    store.assign(ADMIN, ds["id"], [one["id"]], ALICE.user_id, "batch", expected([one]))
    lease = store.acquire_editor(ALICE, one["id"], "tab")
    store.submit(ALICE, ctx(store.save(ALICE, ctx(lease, "save"), objects(ds), complete=True), "submit"))
    review = store.acquire_editor(ADMIN, one["id"], "tab")
    error("invalid_review_marks", lambda: store.return_image(ADMIN, ctx(review, "bad"), "1. car", [{"x": 1, "y": 1, "w": 0, "h": 5}]))
    store.return_image(ADMIN, ctx(review, "return"), "1. Missed car\n2. Wrong class",
                       [{"x": 10, "y": 12, "w": 20, "h": 8}, {"x": -5, "y": 0, "w": 15, "h": 10}])
    marks = [{"n": 1, "x": 10.0, "y": 12.0, "w": 20.0, "h": 8.0}, {"n": 2, "x": 0.0, "y": 0.0, "w": 10.0, "h": 10.0}]
    assert store.image(ALICE, one["id"], include_review=True)["review_feedback"]["marks"] == marks
    assert store.history(ALICE, one["id"])["reviews"][0]["marks"] == marks
    assert store.image(ALICE, one["id"])["state"] == "returned"


def test_annotator_preserves_human_review_evidence_but_cannot_forge_acceptance(store):
    from services.hosted.instruction_review import InstructionReviewApply, InstructionReviews
    from services.hosted.caption_export import _effective_review

    ds = dataset(store)
    annotations = {**objects(ds), 'captions': [{'caption': 'Old accepted wording', 'created_at': '2026-10-01',
        'review_decision': 'accepted', 'reviewer': 'historic-admin'}], 'alternate_captions': [
        {'id': 'generated', 'caption': 'A generated caption', 'raw_model_reply': 'retain',
         'generated_qa_pairs': [{'question': 'What is visible?', 'answer': 'A car.', 'raw_model_reply': 'qa'}],
         'metadata': {'generated_qa_pairs': [{'question': 'Hidden list?', 'answer': 'Still protected.'}]}}]}
    image = imported(store, ds, annotations=annotations)
    lease = store.acquire_editor(ADMIN, image['id'], 'review-tab')
    reviews = InstructionReviews(store)
    inspected = reviews.inspect(ADMIN, image['id'])
    reviewed = reviews.apply(ADMIN, image['id'], InstructionReviewApply(
        expected_version=lease['current_version'], generation=lease['generation'], editor_id='review-tab',
        operation_id='review-generated', source_sha256=inspected['source_sha256'], decisions=[
            {'target_id': 'caption:0', 'decision': 'accepted'}, {'target_id': 'qa:0:top:0', 'decision': 'accepted'}]))
    released = store.release_editor(ADMIN, ctx(reviewed, 'release-review', 'review-tab'))
    assigned(store, ds, released)
    lease = store.acquire_editor(ALICE, image['id'], 'tab')
    before = store.image(ALICE, image['id'])['annotations']
    attempts = []
    changed = copy.deepcopy(before); changed['alternate_captions'][0]['metadata']['reviewer'] = 'alice'; attempts.append(changed)
    changed = copy.deepcopy(before); changed['captions'].append({'caption': 'Forged native', 'review_decision': 'accepted'}); attempts.append(changed)
    changed = copy.deepcopy(before); changed['alternate_captions'].append(copy.deepcopy(changed['alternate_captions'][0])); attempts.append(changed)
    changed = copy.deepcopy(before); changed['captions'][0]['caption'] = 'New wording inheriting old approval'; attempts.append(changed)
    changed = copy.deepcopy(before); changed['alternate_captions'][0]['metadata']['generated_qa_pairs'][0]['review_status'] = 'accepted'; attempts.append(changed)
    changed = copy.deepcopy(before); changed['alternate_captions'][0].pop('metadata'); changed['alternate_captions'][0].pop('review_status'); attempts.append(changed)
    for number, changed in enumerate(attempts):
        error('instruction_review_requires_admin', lambda: store.save(ALICE, ctx(lease, 'forge-' + str(number)), changed, complete=True))
        assert store.image(ALICE, image['id'])['current_version'] == lease['current_version']

    edited = copy.deepcopy(before)
    edited['alternate_captions'][0]['caption'] = 'Corrected wording'
    edited['alternate_captions'][0]['updated_at'] = '2026-10-15T18:00:00Z'
    edited['alternate_captions'][0]['generated_qa_pairs'][0]['answer'] = 'Two cars.'
    edited['objects'][0]['bbox'] = [2, 3, 10, 15]
    # Existing normalizeCaptionRecord adds these display fields and supplies
    # updated_at from created_at. Imported captions may acquire their first ID.
    for number, record in enumerate(edited['captions'] + edited['alternate_captions']):
        record.update(id=record.get('id', 'native-ui-' + str(number)), image_name='one.png',
            image='one.png', image_key='one.png', split=None, caption_index=number,
            title='', source=record.get('source', 'manual'), is_primary=False,
            created_at=record.get('created_at', ''), updated_at=record.get('updated_at', record.get('created_at', '')))
        record.setdefault('metadata', {})
    edited['alternate_captions'].append({'caption': 'New model output', 'review_status': 'unreviewed',
        'metadata': {'review_status': 'unreviewed'}, 'generated_qa_pairs': [
            {'question': 'What color?', 'answer': 'Blue', 'review_status': 'unreviewed',
             'validation_status': 'accepted', 'metadata': {'review_decision': 'unreviewed'}}]})
    saved = store.save(ALICE, ctx(lease, 'legitimate-edit'), edited, complete=True)
    carried = store.image(ALICE, image['id'])['annotations']
    assert carried['alternate_captions'][0]['metadata'] == before['alternate_captions'][0]['metadata']
    assert _effective_review(carried['alternate_captions'][0], 'caption0')['review_status'] == 'unreviewed'
    assert _effective_review(carried['alternate_captions'][0]['generated_qa_pairs'][0], 'generated_qa')['review_status'] == 'unreviewed'
    assert carried['captions'][0]['review_decision'] == before['captions'][0]['review_decision']
    assert carried['captions'][0]['id'] == 'native-ui-0'
    assert carried['alternate_captions'][1] == edited['alternate_captions'][1]
    deleted = {**carried, 'captions': []}
    store.save(ALICE, ctx(saved, 'remove-whole-record'), deleted, complete=True)
    # Deleting a complete record never erases its prior immutable version.
    with store.read_connection() as con:
        import json
        prior = json.loads(con.execute('SELECT annotations_json FROM hosted_annotation_versions WHERE id=?', (saved['current_version'],)).fetchone()[0])
        assert prior['captions'] == carried['captions']


def test_machine_validation_requires_matching_server_result_and_preserves_content_binding(store):
    from dataclasses import asdict
    import json
    from types import SimpleNamespace
    from services.hosted.caption_jobs import CaptionJobs
    from services.hosted.instruction_review import bind_machine_validated_pairs
    from services.hosted.caption_export import _effective_review

    ds = dataset(store)
    image = assigned(store, ds, imported(store, ds))
    lease = store.acquire_editor(ALICE, image['id'], 'caption-tab')
    CaptionJobs(SimpleNamespace(store=store))  # Create the actual durable job schema.
    pair = bind_machine_validated_pairs([{'question': 'What is visible?', 'answer': 'A car.',
        'validation_status': 'machine_validated', 'review_status': 'unreviewed',
        'qa_verifier': {'grounded': True, 'score': 0.9},
        'validation': {'status': 'machine_validated', 'warnings': ['retained']},
        'metadata': {'verifier_model': 'actual-fixture-model'}}])[0]
    quality = {'passed': True, 'score': 0.9}
    evidence = {'sha256': 'e' * 64, 'size_bytes': 100}
    caption = {'caption': 'A car.', 'backend_job_id': 'verified-caption-job', 'caption_quality': quality,
               'evidence': evidence, 'generated_qa_pairs': [pair]}
    body = {**objects(ds), 'alternate_captions': [caption]}
    request = {'dataset_id': ds['id'], 'image_id': image['id'], 'expected_version': lease['current_version'],
               'generation': lease['generation'], 'editor_id': 'caption-tab'}
    result = {'captions': [{'caption': 'A car.', 'caption_quality': quality, 'generated_qa_pairs': [pair]}],
              'latest_caption': {'caption': 'A car.', 'generated_qa_pairs': [pair]}, 'evidence': evidence}

    def register(identifier, request_value, *, actor_id=ALICE.user_id, state='completed'):
        with store.transaction() as con:
            con.execute('INSERT INTO hosted_caption_jobs(id,actor_id,actor_json,request_json,runtime_identity,state,attempts_json,result_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)',
                (identifier, actor_id, json.dumps(asdict(ALICE)), json.dumps(request_value), 'fixture-model', state, '[]', json.dumps(result), store.clock(), store.clock()))

    error('machine_validation_requires_server_evidence', lambda: store.save(ALICE, ctx(lease, 'missing-result', 'caption-tab'), body))
    register('verified-caption-job', request)
    for name, changed_request, actor_id, state in (
            ('wrong-image', {**request, 'image_id': 'different'}, ALICE.user_id, 'completed'),
            ('wrong-version', {**request, 'expected_version': 'different'}, ALICE.user_id, 'completed'),
            ('wrong-owner', request, BOB.user_id, 'completed'),
            ('failed-result', request, ALICE.user_id, 'failed')):
        register(name, changed_request, actor_id=actor_id, state=state)
        changed = copy.deepcopy(body); changed['alternate_captions'][0]['backend_job_id'] = name
        code = 'machine_validation_source_changed' if name in {'wrong-image', 'wrong-version'} else 'machine_validation_requires_server_evidence'
        error(code, lambda: store.save(ALICE, ctx(lease, name, 'caption-tab'), changed))
    attempts = []
    changed = copy.deepcopy(body); changed['alternate_captions'][0]['generated_qa_pairs'][0]['qa_verifier']['grounded'] = False; attempts.append(changed)
    changed = copy.deepcopy(body); changed['alternate_captions'][0]['caption_quality']['passed'] = False; attempts.append(changed)
    changed = copy.deepcopy(body); changed['alternate_captions'][0]['generated_qa_pairs'][0]['answer'] = 'An invented building.'; attempts.append(changed)
    changed = copy.deepcopy(body); changed['alternate_captions'][0]['generated_qa_pairs'] *= 2; attempts.append(changed)
    for number, changed in enumerate(attempts):
        error('machine_validation_requires_server_evidence', lambda: store.save(ALICE, ctx(lease, 'tampered-' + str(number), 'caption-tab'), changed))
    for namespace in ('top', 'metadata', 'validation'):
        fake = {'question': 'Unverified?', 'answer': 'Yes'}
        if namespace == 'top': fake['validation_status'] = ' Machine-Validated '
        else: fake[namespace] = {'status' if namespace == 'validation' else 'validation_status': 'machine_validated'}
        changed = {**objects(ds), 'captions': [{'caption': 'Fake', 'generated_qa_pairs': [fake]}]}
        error('machine_validation_requires_server_evidence', lambda: store.save(ALICE, ctx(lease, 'alias-' + namespace, 'caption-tab'), changed))
    for namespace in ('top', 'metadata'):
        fake = {'caption': 'Fake accepted caption'}
        if namespace == 'top': fake['review_decision'] = 'machine_validated'
        else: fake['metadata'] = {'review_status': 'machine_validated'}
        error('instruction_review_requires_admin', lambda: store.save(ALICE, ctx(lease, 'caption-alias-' + namespace, 'caption-tab'), {**objects(ds), 'captions': [fake]}))

    saved = store.save(ALICE, ctx(lease, 'genuine-result', 'caption-tab'), body, complete=True)
    without_origin = copy.deepcopy(body)
    without_origin['alternate_captions'][0].pop('backend_job_id')
    error('machine_validation_requires_server_evidence', lambda: store.save(ALICE, ctx(saved, 'erase-origin', 'caption-tab'), without_origin))
    normalized = copy.deepcopy(body)
    normalized['alternate_captions'][0].update(id='native-ui-id', image='one.png', caption_index=0, metadata={})
    normalized['alternate_captions'][0]['generated_qa_pairs'][0].update(id='native-qa-id', image_key='one.png', created_at='', updated_at='')
    later = store.save(ALICE, ctx(saved, 'normalized-carry', 'caption-tab'), normalized, complete=True)
    edited = copy.deepcopy(normalized)
    edited['alternate_captions'][0]['generated_qa_pairs'][0]['answer'] = 'Two cars.'
    store.save(ALICE, ctx(later, 'edit-machine-wording', 'caption-tab'), edited, complete=True)
    retained = store.image(ALICE, image['id'])['annotations']['alternate_captions'][0]['generated_qa_pairs'][0]
    assert retained['metadata'] == pair['metadata']
    effective = _effective_review(retained, 'generated_qa')
    assert effective['validation_status'] == 'unknown' and effective['validation']['status'] == 'unknown'
    assert effective['qa_verifier'] == pair['qa_verifier']


def test_same_user_tabs_expiry_override_and_disabled_actor_cannot_apply_late_work(store):
    ds = dataset(store)
    image = assigned(store, ds, imported(store, ds))
    lease = store.acquire_editor(ALICE, image["id"], "tab-a")
    error("editor_lease_conflict", lambda: store.acquire_editor(ALICE, image["id"], "tab-b"))
    renewal = store.acquire_editor(ALICE, image["id"], "tab-a")
    assert renewal["generation"] == lease["generation"]
    store.test_clock[0] += 31
    replacement = store.acquire_editor(ALICE, image["id"], "tab-b")
    error("ownership_changed", lambda: store.save(ALICE, ctx(lease, "late-a", "tab-a"), objects(ds)))
    override = store.override(ADMIN, ctx(replacement, "override", "admin-tab"), "Reassign this image")
    error("image_not_found", lambda: store.save(ALICE, ctx(replacement, "late-b", "tab-b"), objects(ds)))
    assert override["current_version"] == image["current_version"]
    admin_lease = store.acquire_editor(ADMIN, image["id"], "admin-tab")
    reassigned = store.reassign(ADMIN, ctx(admin_lease, "reassign", "admin-tab"), BOB.user_id)
    assert reassigned["assignee_id"] == BOB.user_id
    error("image_not_found", lambda: store.image(ALICE, image["id"]))
    bob_lease = store.acquire_editor(BOB, image["id"], "tab")
    with store.transaction() as con:
        con.execute("UPDATE hosted_users SET disabled=1 WHERE id=?", (BOB.user_id,))
    error("actor_inactive", lambda: store.save(BOB, ctx(bob_lease, "disabled-save"), objects(ds)))
    error("actor_inactive", lambda: store.image(BOB, image["id"]))


def test_import_identity_conflicts_cross_dataset_visibility_and_atomic_assignment(store):
    first, second = dataset(store, "first"), dataset(store, "second")
    one = imported(store, first, "same", objects(first))
    other = imported(store, second, "same", objects(second))
    assert one["media_hash"] == other["media_hash"] and one["id"] != other["id"]
    assigned(store, first, one, ALICE)
    assigned(store, second, other, BOB)
    assert len(store.media_references()) == 1
    assert store.image(ALICE, one["id"])["annotations"] == objects(first)
    error("image_not_found", lambda: store.image(ALICE, other["id"]))
    duplicate = store.import_image(ADMIN, first["id"], one["media_hash"], "new-name.png", {"objects": []}, "conflict")
    assert duplicate["duplicate"] and duplicate["conflict_id"]
    assert store.image(ADMIN, one["id"])["annotations"] == objects(first)
    assert store.history(ADMIN, one["id"])["import_conflicts"][0]["annotations"] == {"objects": []}
    third, fourth = imported(store, first, "third"), imported(store, first, "fourth")
    stale = expected([third, fourth])
    live = store.acquire_editor(ADMIN, fourth["id"], "tab")
    released = store.release_editor(ADMIN, ctx(live, "release"))
    error("ownership_changed", lambda: store.assign(ADMIN, first["id"], [third["id"], fourth["id"]], BOB.user_id, "failed-batch", stale))
    assert store.image(ADMIN, third["id"])["state"] == "unassigned"
    store.assign(ADMIN, first["id"], [third["id"], fourth["id"]], BOB.user_id, "good-batch", expected([third, released]))
    error("invalid_class", lambda: store.import_image(ADMIN, first["id"], sha256(b"x").hexdigest(), "x.png", objects(second), "wrong-class"))


def test_class_addition_preserves_open_drafts_class_mapping_and_snapshot(store):
    ds = dataset(store)
    image = assigned(store, ds, imported(store, ds))
    lease = store.acquire_editor(ALICE, image["id"], "tab")
    error("invalid_class_name", lambda: store.request_class(ALICE, ds["id"], "Car\nBus", "Invalid class list", "request-invalid-name"))
    error("invalid_class_name", lambda: store.add_class(ADMIN, ds["id"], "Car\rBus", "add-invalid-name", 0))
    error("invalid_class_name", lambda: store.create_dataset(ADMIN, "bad names", ["Car\nBus"], "create-invalid-name"))
    request = store.request_class(ALICE, ds["id"], "bus", "A bus is present", "request-bus")
    error("admin_required", lambda: store.add_class(ALICE, ds["id"], "bus", "illegal-add", 0))
    resolved = store.resolve_class_request(ADMIN, request["id"], True, "allow-bus", 0)
    assert resolved["class_id"] and store.list_class_requests(ALICE)[0]["state"] == "approved"
    # An additive map change does not invalidate an unchanged image draft.
    saved = store.save(ALICE, ctx(lease, "after-class-added"), objects(ds), complete=True)
    store.submit(ALICE, ctx(saved, "submit"))
    review = store.acquire_editor(ADMIN, image["id"], "tab")
    store.approve(ADMIN, ctx(review, "approve"))
    snapshot = store.create_snapshot(ADMIN, ds["id"], "snapshot")
    store.rename_class(ADMIN, ds["id"], ds["classes"][0]["id"], "Car", "rename", 1)
    assert store.get_snapshot(ADMIN, snapshot["snapshot_id"])["manifest"]["classes"][0]["name"] == "car"
    assert store.snapshot(ADMIN, ds["id"])["classes"][0]["name"] == "Car"
    assert store.snapshot(ADMIN, ds["id"])["images"][0]["annotations"]["objects"][0]["class_id"] == ds["classes"][0]["id"]


def test_concurrent_retries_competing_writes_and_snapshot_capture(store):
    ds = dataset(store)
    image = imported(store, ds)
    lease = store.acquire_editor(ADMIN, image["id"], "tab")
    command = ctx(lease, "same-save")
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.save, ADMIN, command, objects(ds), complete=True) for _ in range(2)]
        results = [future.result() for future in futures]
    assert results[0] == results[1]
    assert len(store.history(ADMIN, image["id"])["versions"]) == 2
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.save, ADMIN, ctx(results[0], "different-" + str(i)), objects(ds), complete=True) for i in range(2)]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result())
            except DomainError as exc:
                assert exc.code == "annotation_version_changed"
                outcomes.append(None)
    assert sum(outcome is not None for outcome in outcomes) == 1
    current = next(outcome for outcome in outcomes if outcome)
    with store.read_connection() as read:
        assert store._snapshot(read, ds["id"])["images"] == []
        store.approve(ADMIN, ctx(current, "approve"))
        assert store._snapshot(read, ds["id"])["images"] == []  # coherent read transaction
    assert len(store.snapshot(ADMIN, ds["id"])["images"]) == 1


def test_geometry_takeover_and_transaction_failure_leave_current_version_intact(store):
    ds = dataset(store)
    image = imported(store, ds)
    lease = store.acquire_editor(ADMIN, image["id"], "old")
    error("expected_version_required", lambda: store.acquire_editor(ADMIN, image["id"], "new", takeover=True))
    switched = store.acquire_editor(ADMIN, image["id"], "new", lease["current_version"], lease["generation"], takeover=True)
    assert switched["generation"] == lease["generation"] + 1
    error("ownership_changed", lambda: store.authorize_context(ADMIN, ctx(lease, "old-request", "old")))
    error("editor_lease_conflict", lambda: store.acquire_editor(ADMIN2, image["id"], "other", switched["current_version"], switched["generation"], takeover=True))
    assert store.authorize_context(ADMIN, ctx(switched, "read", "new"))["annotations"] == {"objects": []}
    # Boxes crossing the edge are clipped on save; only an empty box, or one
    # entirely outside the image, is refused.
    for bbox, code in (([1, 2, 0, 5], "bbox_out_of_bounds"), ([500, 2, 10, 5], "bbox_out_of_bounds"),
                       ([True, 2, 10, 5], "invalid_bbox"), ([1, 2, 3], "invalid_bbox")):
        body = objects(ds)
        body["objects"][0]["bbox"] = bbox
        error(code, lambda: store.save(ADMIN, ctx(switched, "invalid", "new"), body))
    # Inject an actual SQLite commit-path failure after version insertion.
    with store.transaction() as con:
        con.execute("CREATE TRIGGER fail_save BEFORE UPDATE OF current_version ON hosted_images BEGIN SELECT RAISE(ABORT,'injected write failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        store.save(ADMIN, ctx(switched, "retryable", "new"), objects(ds), complete=True)
    assert store.image(ADMIN, image["id"])["current_version"] == image["current_version"]
    assert len(store.history(ADMIN, image["id"])["versions"]) == 1
    assert store.receipt(ADMIN, "retryable") is None
    with store.transaction() as con:
        con.execute("DROP TRIGGER fail_save")
    assert store.save(ADMIN, ctx(switched, "retryable", "new"), objects(ds), complete=True)["complete"]


def test_assignment_override_preserves_submitted_members_and_bulk_reports_each_version(store):
    ds = dataset(store)
    one, two = imported(store, ds, "one"), imported(store, ds, "two")
    group = store.assign(ADMIN, ds["id"], [one["id"], two["id"]], ALICE.user_id, "group", expected([one, two]))
    captured = expected(group["images"])
    lease = store.acquire_editor(ALICE, one["id"], "tab")
    draft = store.save(ALICE, ctx(lease, "save"), objects(ds), complete=True)
    store.submit(ALICE, ctx(draft, "submit"))
    error("assignment_member_changed", lambda: store.override_assignment(ADMIN, group["assignment_id"], "recover-group", captured))
    assert store.image(ADMIN, two["id"])["state"] == "assigned"
    recovered = store.override_assignment(ADMIN, group["assignment_id"], "recover-exact", {two["id"]: captured[two["id"]]})
    assert [row["id"] for row in recovered["images"]] == [two["id"]]
    assert recovered["skipped"] == []
    assert store.image(ADMIN, one["id"])["state"] == "submitted"
    assert not store.list_images(ALICE)
    review = store.acquire_editor(ADMIN, one["id"], "tab")
    other = store.acquire_editor(ADMIN, two["id"], "tab")
    other = store.save(ADMIN, ctx(other, "negative"), {"objects": []}, negative=True)
    commands = [ctx(review, "approve-one"), ctx(other, "approve-two")]
    newer = store.save(ADMIN, ctx(other, "newer-negative"), {"objects": []}, negative=True)
    result = store.bulk_approve(ADMIN, commands)
    assert [item["status"] for item in result] == ["committed", "rejected"]
    assert result[1]["error"]["code"] == "annotation_version_changed"
    assert len(store.snapshot(ADMIN, ds["id"])["images"]) == 1
    assert store.image(ADMIN, two["id"])["current_version"] == newer["current_version"]
    assert store.bulk_approve(ADMIN, commands) == result


def test_whole_selection_recall_is_atomic_preserves_drafts_and_replays_after_reassignment(store):
    ds = dataset(store)
    one = assigned(store, ds, imported(store, ds, "one"), ALICE)
    two = assigned(store, ds, imported(store, ds, "two"), BOB)
    one = store.acquire_editor(ALICE, one["id"], "tab")
    one = store.save(ALICE, ctx(one, "alice-draft"), objects(ds))
    two = store.acquire_editor(BOB, two["id"], "tab")
    captured = expected([one, two])
    two = store.save(BOB, ctx(two, "bob-later-draft"), objects(ds, "bob-object"))
    error("annotation_version_changed", lambda: store.recall_images(ADMIN, ds["id"], [one["id"], two["id"]], captured, "Recover unfinished work", "recall-batch"))
    assert store.receipt(ADMIN, "recall-batch") is None
    assert store.image(ALICE, one["id"])["generation"] == one["generation"]
    assert store.image(BOB, two["id"])["editor_lease"]
    captured = expected([one, two])
    error("invalid_field", lambda: store.recall_images(ADMIN, ds["id"], [one["id"], two["id"]], captured, "  ", "empty-reason"))
    error("admin_required", lambda: store.recall_images(ALICE, ds["id"], [one["id"], two["id"]], captured, "Recover work", "not-admin"))
    result = store.recall_images(ADMIN, ds["id"], [one["id"], two["id"]], captured, "Recover unfinished work", "recall-batch")
    for before, after in zip([one, two], result["images"]):
        assert after["state"] == "unassigned" and after["assignee_id"] is None
        assert after["current_version"] == before["current_version"]
        assert after["generation"] == before["generation"] + 1 and after["editor_lease"] is None
    assert store.image(ADMIN, one["id"])["annotations"] == objects(ds)
    assert store.image(ADMIN, two["id"])["annotations"] == objects(ds, "bob-object")
    error("image_not_found", lambda: store.authorize_context(ALICE, ctx(one, "late-result")))
    error("image_not_found", lambda: store.save(BOB, ctx(two, "late-save"), objects(ds)))
    with store.read_connection() as con:
        assert not con.execute("SELECT 1 FROM hosted_editor_leases").fetchone()
        assert {row[0] for row in con.execute("SELECT state FROM hosted_assignment_members")} == {"overridden"}
    reassigned = store.assign(ADMIN, ds["id"], [one["id"], two["id"]], BOB.user_id, "assign-again", expected(result["images"]))
    reopened = HostedStore(store.path, clock=store.clock)
    assert reopened.recall_images(ADMIN, ds["id"], [one["id"], two["id"]], captured, "Recover unfinished work", "recall-batch") == result
    assert reopened.image(ADMIN, one["id"])["assignment_id"] == reassigned["assignment_id"]
    error("operation_id_reused", lambda: reopened.recall_images(ADMIN, ds["id"], [one["id"], two["id"]], captured, "Changed reason", "recall-batch"))


def test_recall_accepts_returned_work_but_rejects_submission_or_other_dataset_atomically(store):
    ds = dataset(store)
    one = assigned(store, ds, imported(store, ds, "one"))
    two = assigned(store, ds, imported(store, ds, "two"))
    drafts = []
    for image in [one, two]:
        leased = store.acquire_editor(ALICE, image["id"], "tab")
        saved = store.save(ALICE, ctx(leased, "save-" + image["id"]), objects(ds), complete=True)
        drafts.append(store.submit(ALICE, ctx(saved, "submit-" + image["id"])))
    review = store.acquire_editor(ADMIN, one["id"], "tab")
    returned = store.return_image(ADMIN, ctx(review, "return-one"), "Please check this car")
    submitted = drafts[1]
    error("image_not_overridable", lambda: store.recall_images(ADMIN, ds["id"], [returned["id"], submitted["id"]], expected([returned, submitted]), "Recover work", "cannot-recall-submission"))
    other_ds = dataset(store, "other")
    other = assigned(store, other_ds, imported(store, other_ds))
    error("image_not_overridable", lambda: store.recall_images(ADMIN, ds["id"], [returned["id"], other["id"]], expected([returned, other]), "Recover work", "cannot-cross-dataset"))
    assert store.image(ALICE, one["id"])["state"] == "returned"
    result = store.recall_images(ADMIN, ds["id"], [returned["id"]], expected([returned]), "Administrator will finish it", "recall-returned")
    assert result["images"][0]["current_version"] == returned["current_version"]
    assert store.image(ADMIN, two["id"])["state"] == "submitted"
    with store.read_connection() as con:
        assert con.execute("SELECT count(*) FROM hosted_submissions").fetchone()[0] == 2
        assert con.execute("SELECT feedback FROM hosted_reviews WHERE action='returned'").fetchone()[0] == "Please check this car"


def test_yolo_import_freezes_class_mapping_and_conflict_choice_preserves_other_content(store):
    ds = store.create_dataset(ADMIN, "import-map", ["Car", "Bus"], "import-map-dataset")
    image = imported(store, ds)
    leased = store.acquire_editor(ADMIN, image['id'], 'tab')
    current = store.save(ADMIN, ctx(leased, 'caption-before-import'), {'objects': [], 'caption': 'Human caption', 'alternate_captions': [{'caption': 'Earlier caption'}]})
    payload = dict(actor=ADMIN, dataset_id=ds['id'], media_hash=image['media_hash'], filename=image['filename'],
                   label_text='0 0.5 0.5 0.2 0.25\n0 0.5 0.5 0.2 0.25\n', class_names=['Bus', 'Car'], expected_class_version=ds['class_version'],
                   operation_id='label-import', width=100, height=80, size_bytes=100)
    imported_labels = store.import_yolo_image(**payload)
    assert imported_labels['duplicate'] and imported_labels['conflict_id']
    # The repeated row (same class and box) is dropped and reported.
    assert (imported_labels['dropped_rows'], imported_labels['duplicate_rows'], imported_labels['clipped_rows']) == (1, 1, 0)
    assert store.image(ADMIN, image['id'])['current_version'] == current['current_version']
    conflict = store.history(ADMIN, image['id'])['import_conflicts'][0]
    assert conflict['annotations']['objects'][0]['class_id'] == ds['classes'][1]['id']
    assert conflict['annotations']['objects'][0]['bbox'] == pytest.approx([40, 30, 20, 20])
    assert conflict['annotations']['import_provenance']['label_text'] == payload['label_text']
    store.rename_class(ADMIN, ds['id'], ds['classes'][1]['id'], 'Coach', expected_class_version=ds['class_version'], operation_id='rename-bus')
    assert store.import_yolo_image(**payload) == imported_labels
    error('operation_id_reused', lambda: store.import_yolo_image(**{**payload, 'label_text': ''}))
    error('class_version_changed', lambda: store.import_yolo_image(**{**payload, 'operation_id': 'stale-labelmap'}))
    apply_context = ctx(current, 'use-import')
    result = store.resolve_import_conflict(ADMIN, apply_context, conflict['id'], 'use_imported_objects')
    annotations = store.image(ADMIN, image['id'])['annotations']
    assert annotations['caption'] == 'Human caption' and annotations['alternate_captions'] == [{'caption': 'Earlier caption'}]
    assert annotations['objects'] == conflict['annotations']['objects']
    assert store.resolve_import_conflict(ADMIN, apply_context, conflict['id'], 'use_imported_objects') == result
    error('import_conflict_already_reviewed', lambda: store.resolve_import_conflict(ADMIN, ctx(result, 'other-choice'), conflict['id'], 'keep_current'))
    empty = store.import_yolo_image(**{**payload, 'label_text': '', 'class_names': ['Car', 'Coach'], 'expected_class_version': ds['class_version'] + 1, 'operation_id': 'empty-import'})
    error('empty_annotation_requires_negative_review', lambda: store.resolve_import_conflict(ADMIN, ctx(result, 'empty-choice'), empty['conflict_id'], 'use_imported_objects'))
    kept = store.resolve_import_conflict(ADMIN, ctx(result, 'keep-labels'), empty['conflict_id'], 'keep_current')
    assert kept['current_version'] == result['current_version']
    assert len(store.history(ADMIN, image['id'])['import_conflict_decisions']) == 2


def test_authenticated_session_revocation_is_rechecked_inside_store_commit(tmp_path):
    from services.hosted.auth import AuthService

    now = [1000.0]
    store = HostedStore(tmp_path / "auth.sqlite3", clock=lambda: now[0])
    auth = AuthService(store, clock=lambda: now[0], session_seconds=100)
    auth.bootstrap("administrator", "a-long-test-password")
    login = auth.login("administrator", "a-long-test-password", address="127.0.0.1")
    actor = auth.authenticate(login.token)
    ds = store.create_dataset(actor, "test", ["car"], "create")
    image = store.import_image(actor, ds["id"], sha256(b"pixel").hexdigest(), "one.png", {}, "import", width=100,height=80)
    lease = store.acquire_editor(actor, image["id"], "tab")
    auth.logout(login.token)
    error("login_required", lambda: store.save(actor, ctx(lease, "late-save"), objects(ds)))
    error("login_required", lambda: store.receipt(actor, "import"))
    login = auth.login("administrator", "a-long-test-password", address="127.0.0.1")
    actor = auth.authenticate(login.token)
    now[0] += 101
    error("login_required", lambda: store.authorize_context(actor, ctx(lease, "expired")))
    assert store.image(Actor(actor.user_id, "admin"), image["id"])["current_version"] == image["current_version"]


def test_queue_approval_is_atomic_idempotent_and_never_bypasses_an_editor(store):
    ds = dataset(store)
    image = assigned(store, ds, imported(store, ds))
    image = store.acquire_editor(ALICE, image["id"], "tab")
    image = store.save(ALICE, ctx(image, "complete"), objects(ds), complete=True)
    image = store.submit(ALICE, ctx(image, "submit"))
    original = ctx(image, "queue-approval", "queue")
    edit = store.acquire_editor(ADMIN2, image["id"], "other-admin")
    current_request = ctx(edit, "queue-blocked", "queue")
    error("editor_lease_conflict", lambda: store.approve_from_review_queue(ADMIN, current_request))
    error("ownership_changed", lambda: store.approve_from_review_queue(ADMIN, original))
    store.release_editor(ADMIN2, ctx(edit, "release", "other-admin"))
    current = store.image(ADMIN, image["id"])
    request = ctx(current, "queue-current", "queue")
    error("admin_required", lambda: store.approve_from_review_queue(ALICE, request))
    approved = store.approve_from_review_queue(ADMIN, request)
    assert approved["state"] == "confirmed"
    assert HostedStore(store.path, clock=store.clock).approve_from_review_queue(ADMIN, request) == approved
    assert len(store.snapshot(ADMIN, ds["id"])["images"]) == 1


def test_receipts_recheck_read_authority_without_mutating_history(store):
    ds = dataset(store)
    image = assigned(store, ds, imported(store, ds))
    image = store.acquire_editor(ALICE, image["id"], "tab")
    command = ctx(image, "saved-before-handoff")
    saved = store.save(ALICE, command, objects(ds), complete=True)
    assert store.receipt(ALICE, command.operation_id)["result"] == saved
    raw = store.raw_receipt(ALICE, command.operation_id)
    store.submit(ALICE, ctx(saved, "handoff"))
    restricted = store.receipt(ALICE, command.operation_id)
    assert restricted == {**raw, "result": None, "commit_outcome": "committed", "result_restricted": True}
    with pytest.raises(DomainError) as caught:
        store.save(ALICE, command, objects(ds), complete=True)
    assert (caught.value.code, caught.value.commit_outcome, caught.value.operation_id) == (
        "committed_result_restricted", "committed", command.operation_id)
    assert store.raw_receipt(ALICE, command.operation_id) == raw
    error("operation_id_reused", lambda: store.save(ALICE, command, {"objects": []}, complete=True))
    assert store.receipt(BOB, command.operation_id) is None
    with store.transaction() as con:
        con.execute("UPDATE hosted_users SET disabled=1 WHERE id=?", (ALICE.user_id,))
    error("actor_inactive", lambda: store.raw_receipt(ALICE, command.operation_id))


def test_admin_and_unknown_receipts_restrict_after_role_change(store):
    ds = dataset(store)
    result = store.create_snapshot(ADMIN, ds["id"], "private-snapshot")
    with store.transaction() as con:
        con.execute("UPDATE hosted_users SET role='annotator' WHERE id=?", (ADMIN.user_id,))
    changed = Actor(ADMIN.user_id, "annotator", ADMIN.username)
    assert store.receipt(changed, "private-snapshot")["result"] is None
    error("committed_result_restricted", lambda: store.create_snapshot(changed, ds["id"], "private-snapshot"))
    error("admin_required", lambda: store.create_snapshot(changed, ds["id"], "new-snapshot"))
    assert store.raw_receipt(changed, "private-snapshot")["result"] == {"snapshot_id": result["snapshot_id"]}
    store._command(ADMIN2, "unknown-operation", "legacy_unknown", {}, lambda con: {"secret": "opaque"})
    assert store.receipt(ADMIN2, "unknown-operation")["result_restricted"] is True
    error("committed_result_restricted", lambda: store._command(ADMIN2, "unknown-operation", "legacy_unknown", {}, lambda con: {}))


def test_nested_precondition_validation_and_legacy_fingerprints(store):
    from services.hosted.preconditions import ImagePrecondition, precondition_payload
    ds = dataset(store)
    image = imported(store, ds)
    for number, malformed in enumerate((None, 17, [], "version", {}, {"expected_version": image["current_version"], "generation": True})):
        error("invalid_precondition", lambda: store.assign(ADMIN, ds["id"], [image["id"]], ALICE.user_id,
            f"invalid-{number}", {image["id"]: malformed}))
        assert store.receipt(ADMIN, f"invalid-{number}") is None
    legacy = {"version_id": image["current_version"], "generation": image["generation"], "old_extra": {"kept": True}}
    payload = precondition_payload({image["id"]: ImagePrecondition(**legacy)})
    assert payload == {image["id"]: legacy} and "expected_version" not in payload[image["id"]]
    result = store.assign(ADMIN, ds["id"], [image["id"]], ALICE.user_id, "legacy-assignment", payload)
    assert store.assign(ADMIN, ds["id"], [image["id"]], ALICE.user_id, "legacy-assignment", payload) == result
    error("invalid_precondition", lambda: store.override_assignment(ADMIN, result["assignment_id"], "bad-override", {image["id"]: None}))
    assert store.image(ALICE, image["id"])["assignment_id"] == result["assignment_id"]


def test_historical_invalid_language_cannot_submit_or_approve(store, monkeypatch):
    ds = dataset(store)
    invalid = {"objects": [], "alternate_captions": [{"caption": "Legacy", "generated_qa_pairs": [
        {"question": "Color?", "answer": "Orange", "metadata": {"validation": {"source_fields": 17}}}]}]}
    error("invalid_annotation_language", lambda: imported(store, ds, "new-invalid", invalid))
    # Represent versions written by the older validator, retaining their bytes.
    with monkeypatch.context() as previous_release:
        previous_release.setattr(store, "_validate_language_annotations", lambda value: None)
        image = imported(store, ds, annotations=invalid)
        lease = store.acquire_editor(ADMIN, image["id"], "tab")
        saved = store.save(ADMIN, ctx(lease, "legacy-save"), invalid, negative=True)
    error("invalid_annotation_language", lambda: store.approve(ADMIN, ctx(saved, "blocked-approval")))
    store.release_editor(ADMIN, ctx(saved, "release"))
    image = assigned(store, ds, store.image(ADMIN, image["id"]))
    lease = store.acquire_editor(ALICE, image["id"], "tab")
    error("invalid_annotation_language", lambda: store.submit(ALICE, ctx(lease, "blocked-submission")))
    assert store.image(ALICE, image["id"])["annotations"] == invalid
    assert not store.snapshot(ADMIN, ds["id"])["images"]


def test_oriented_import_replays_legacy_receipt_before_new_coordinate_rules(store):
    from services.hosted.media import MediaInfo
    ds = dataset(store)
    digest = sha256(b"historical oriented source").hexdigest()
    annotations = objects(ds)
    payload = dict(actor=ADMIN, dataset_id=ds["id"], media_hash=digest, filename="oriented.jpg",
                   annotations=annotations, operation_id="legacy-oriented-import", width=100, height=80, size_bytes=100)
    original = store.import_image(**payload)
    info = MediaInfo(digest, 100, 100, 80, "JPEG", 6, True)
    assert store.import_image(**payload, media_info=info) == original
    error("label_coordinate_space_required", lambda: store.import_image(**{**payload, "operation_id": "new-unframed"}, media_info=info))
    assert store.receipt(ADMIN, "new-unframed") is None
    assert store.image(ADMIN, original["id"])["annotations"] == annotations
    yolo = dict(actor=ADMIN, dataset_id=ds["id"], media_hash=digest, filename="oriented.jpg", label_text="0 0.5 0.5 0.2 0.2\n",
                class_names=["car"], expected_class_version=ds["class_version"], operation_id="legacy-yolo", width=100, height=80, size_bytes=100)
    outcome = store.import_yolo_image(**yolo)
    assert store.import_yolo_image(**yolo, media_info=info) == outcome
    error("label_coordinate_space_required", lambda: store.import_yolo_image(**{**yolo, "operation_id": "new-yolo-unframed"}, media_info=info))


# ---- Class retirement ----

def retirement_dataset(store):
    """car + truck; two confirmed images, an Incoming draft, one waiting for review and one assigned, each with car boxes."""
    ds = store.create_dataset(ADMIN, "retire", ["car", "truck"], "create-retire")
    car, truck = (row["id"] for row in ds["classes"])
    def boxes(*class_ids):
        return {"objects": [{"id": f"object-{index}", "class_id": class_id, "bbox": [1, 2, 10, 15]}
                            for index, class_id in enumerate(class_ids)]}
    confirmed = imported(store, ds, "confirmed", boxes(car, truck))
    lease = store.acquire_editor(ADMIN, confirmed["id"], "tab")
    saved = store.save(ADMIN, ctx(lease, "check-confirmed"), boxes(car, truck), complete=True)
    store.approve(ADMIN, ctx(saved, "approve-confirmed"))
    only = imported(store, ds, "only", boxes(car))
    lease = store.acquire_editor(ADMIN, only["id"], "tab")
    saved = store.save(ADMIN, ctx(lease, "check-only"), boxes(car), complete=True)
    store.approve(ADMIN, ctx(saved, "approve-only"))
    draft = imported(store, ds, "draft", boxes(car))
    waiting = assigned(store, ds, imported(store, ds, "waiting", boxes(car, car)))
    lease = store.acquire_editor(ALICE, waiting["id"], "alice-tab")
    saved = store.save(ALICE, ctx(lease, "check-waiting", "alice-tab"), boxes(car, car), complete=True)
    store.submit(ALICE, ctx(saved, "submit-waiting", "alice-tab"))
    working = assigned(store, ds, imported(store, ds, "working", boxes(car)), BOB)
    store.test_clock[0] += 100  # every editing tab above has gone
    ids = {"confirmed": confirmed["id"], "only": only["id"], "draft": draft["id"], "waiting": waiting["id"], "working": working["id"]}
    return ds, car, truck, ids, boxes


def test_class_retirement_merge_keeps_states_object_ids_and_history(store):
    ds, car, truck, ids, _ = retirement_dataset(store)
    before = {name: store.image(ADMIN, image_id) for name, image_id in ids.items()}
    preview = store.class_retirement_preview(ADMIN, ds["id"], car)
    assert (preview["images"], preview["boxes"], preview["open_now"]) == (5, 6, 0)
    assert preview["confirmed"] == {"images": 2, "boxes": 2} and preview["waiting_for_review"] == {"images": 1, "boxes": 2}
    assert preview["in_progress"] == {"images": 2, "boxes": 2} and preview["targets"] == [{"id": truck, "name": "truck"}]
    assert [row["filename"] for row in preview["empty_after_delete"]["confirmed_images"]] == ["only.png"]
    error("admin_required", lambda: store.class_retirement_preview(ALICE, ds["id"], car))
    error("retire_target_same", lambda: store.retire_class(ADMIN, ds["id"], car, "merge", "self", 0, target_class_id=car))
    error("retire_target_required", lambda: store.retire_class(ADMIN, ds["id"], car, "merge", "none", 0))
    error("class_version_changed", lambda: store.retire_class(ADMIN, ds["id"], car, "merge", "stale", 7, target_class_id=truck))
    result = store.retire_class(ADMIN, ds["id"], car, "merge", "retire-car", 0, target_class_id=truck)
    assert store.retire_class(ADMIN, ds["id"], car, "merge", "retire-car", 0, target_class_id=truck) == result
    assert (result["images"], result["boxes"], result["class_version"], result["target"]["name"]) == (5, 6, 1, "truck")
    kept = ("state", "assignee_id", "assignment_id", "generation", "complete", "negative")
    for name, image_id in ids.items():
        after = store.image(ADMIN, image_id)
        # Same state, assignee and editing generation; only the annotation version is new.
        assert [after[key] for key in kept] == [before[name][key] for key in kept]
        assert after["current_version"] != before[name]["current_version"]
        assert [(obj["id"], obj["bbox"]) for obj in after["annotations"]["objects"]] == \
               [(obj["id"], obj["bbox"]) for obj in before[name]["annotations"]["objects"]]
        assert {obj["class_id"] for obj in after["annotations"]["objects"]} == {truck}
        history = store.history(ADMIN, image_id)
        newest = history["versions"][-1]
        assert (newest["kind"], newest["parent_version"], newest["actor_id"]) == ("class_retired", before[name]["current_version"], "admin")
        # The earlier version is still there, unchanged.
        assert any(version["id"] == before[name]["current_version"] and car in {obj["class_id"] for obj in version["annotations"]["objects"]}
                   for version in history["versions"])
        event = [row for row in history["events"] if row["kind"] == "class_retired"][-1]["data"]
        assert event["summary"].startswith("Class “car” retired: ") and event["summary"].endswith("merged into “truck”.")
    confirmed = store.image(ADMIN, ids["confirmed"])
    assert confirmed["confirmed_version"] == confirmed["current_version"]
    # The waiting image can still be approved exactly as before.
    waiting = store.image(ADMIN, ids["waiting"])
    assert store.approve_from_review_queue(ADMIN, ctx(waiting, "approve-waiting"))["state"] == "confirmed"
    # New boxes cannot use the retired class; the last active class cannot be retired, nor a retired one merged into.
    error("invalid_class", lambda: imported(store, ds, "new", {"objects": [{"id": "x", "class_id": car, "bbox": [1, 2, 3, 4]}]}))
    error("class_last_active", lambda: store.retire_class(ADMIN, ds["id"], truck, "delete", "last", 1))
    error("class_already_retired", lambda: store.retire_class(ADMIN, ds["id"], car, "delete", "again", 1))
    bus = store.add_class(ADMIN, ds["id"], "bus", "add-bus", 1)["class"]
    # Active classes stay numbered 0..n-1 ahead of the retired one.
    assert bus["position"] == 1
    assert [(row["name"], row["position"]) for row in store.get_dataset(ADMIN, ds["id"])["classes"]] == [("truck", 0), ("bus", 1), ("car", 2)]
    bus = bus["id"]
    error("retire_target_retired", lambda: store.retire_class(ADMIN, ds["id"], bus, "merge", "into-retired", 2, target_class_id=car))
    error("class_name_retired", lambda: store.add_class(ADMIN, ds["id"], "Car", "add-car-again", 2))


def test_class_retirement_delete_needs_the_background_tick_for_emptied_confirmed_images(store):
    ds, car, truck, ids, _ = retirement_dataset(store)
    versions = {name: store.image(ADMIN, image_id)["current_version"] for name, image_id in ids.items()}
    with pytest.raises(DomainError) as refused:
        store.retire_class(ADMIN, ds["id"], car, "delete", "delete-car", 0)
    assert refused.value.code == "retire_leaves_empty_images" and refused.value.detail.startswith("1 confirmed image would be left with no boxes.")
    # Refused means nothing changed.
    assert {name: store.image(ADMIN, image_id)["current_version"] for name, image_id in ids.items()} == versions
    assert not store.get_dataset(ADMIN, ds["id"])["classes"][0]["retired"]
    result = store.retire_class(ADMIN, ds["id"], car, "delete", "delete-car-background", 0, background_empty=True)
    assert (result["images"], result["boxes"], result["background_images"], result["target"]) == (5, 6, 1, None)
    confirmed, only = store.image(ADMIN, ids["confirmed"]), store.image(ADMIN, ids["only"])
    assert [obj["class_id"] for obj in confirmed["annotations"]["objects"]] == [truck] and not confirmed["negative"]
    assert (only["state"], only["annotations"]["objects"], only["negative"], only["complete"]) == ("confirmed", [], True, True)
    summary = [row for row in store.history(ADMIN, ids["only"])["events"] if row["kind"] == "class_retired"][0]["data"]["summary"]
    assert summary == "Class “car” retired: 1 box deleted. The image has no boxes left and was saved as a background image."
    # In-progress images keep their state; an emptied one waits for its reviewer's decision.
    waiting = store.image(ADMIN, ids["waiting"])
    assert (waiting["state"], waiting["assignee_id"], waiting["annotations"]["objects"], waiting["negative"]) == ("submitted", "alice", [], False)
    error("empty_annotation_requires_negative_review", lambda: store.approve_from_review_queue(ADMIN, ctx(waiting, "approve-empty")))
    # A new snapshot leaves the retired class out and numbers the rest from zero.
    manifest = store.create_snapshot(ADMIN, ds["id"], "snapshot-after")["manifest"]
    assert manifest["classes"] == [{"id": truck, "name": "truck", "position": 0, "retired": 0}]
    assert {obj["class_id"] for image in manifest["images"] for obj in image["annotations"]["objects"]} == {truck}


def test_class_retirement_reaches_an_open_editor_and_restore_does_not_undo(store):
    ds, car, truck, ids, boxes = retirement_dataset(store)
    snapshot = store.create_snapshot(ADMIN, ds["id"], "snapshot-before")
    store.patch_dataset_settings(ADMIN, ds["id"], {"detector": {"model_id": "d", "class_mapping": {"car": car, "lorry": truck}}},
                                 store.get_dataset(ADMIN, ds["id"])["revision"], "detector")
    # Bob has his image open.
    working = store.image(ADMIN, ids["working"])
    lease = store.acquire_editor(BOB, working["id"], "bob-tab", working["current_version"], working["generation"])
    preview = store.class_retirement_preview(ADMIN, ds["id"], car)
    assert preview["open_now"] == 1 and preview["model_settings"] == [{"kind": "detector", "model_id": "d", "labels": ["car"]}]
    result = store.retire_class(ADMIN, ds["id"], car, "merge", "retire-car", 0, target_class_id=truck)
    assert result["open_now"] == 1 and result["model_settings"][0]["labels"] == ["car"]
    assert store.get_dataset(ADMIN, ds["id"])["settings"]["detector"]["class_mapping"] == {"car": truck, "lorry": truck}
    converted = store.image(ADMIN, working["id"])
    assert converted["current_version"] != lease["current_version"] and converted["generation"] == lease["generation"]
    # His tab keeps its lease, and its renewal says in words what changed.
    message = "Class “car” retired: 1 box merged into “truck”."
    renewed = store.acquire_editor(BOB, working["id"], "bob-tab", lease["current_version"], lease["generation"])
    assert renewed["class_retirement"]["message"] == message
    # His save still carries the old class: it lands on the converted version, converted.
    saved = store.save(BOB, ctx(lease, "bob-save", "bob-tab"), boxes(car, car))
    assert saved["class_retirement"]["message"] == message
    after = store.image(ADMIN, working["id"])
    assert [obj["class_id"] for obj in after["annotations"]["objects"]] == [truck, truck]
    assert store.history(ADMIN, working["id"])["versions"][-1]["parent_version"] == converted["current_version"]
    # A stale tab drawing a new box of the retired class is converted and told, too.
    again = store.save(BOB, ctx(saved, "bob-save-2", "bob-tab"), boxes(truck, car))
    assert again["class_retirement"]["message"] == message
    # A save from before an ordinary edit is still a conflict.
    error("annotation_version_changed", lambda: store.save(BOB, ctx(lease, "bob-old", "bob-tab"), boxes(truck)))
    # The earlier snapshot is untouched; a new one has only the active class.
    assert [row["name"] for row in store.get_snapshot(ADMIN, snapshot["snapshot_id"])["manifest"]["classes"]] == ["car", "truck"]
    assert [row["name"] for row in store.snapshot(ADMIN, ds["id"])["classes"]] == ["truck"]
    # Restore puts the class back in the list and leaves the merged boxes as they are.
    assert store.restore_class(ADMIN, ds["id"], car, "restore-car", 1)["class_version"] == 2
    error("class_not_retired", lambda: store.restore_class(ADMIN, ds["id"], car, "restore-again", 2))
    classes = store.get_dataset(ADMIN, ds["id"])["classes"]
    # Active classes are always numbered without gaps; a restored class comes last.
    assert [(row["name"], row["position"], row["retired"], "merged_into" in row) for row in classes] == [("truck", 0, 0, False), ("car", 1, 0, False)]
    assert [row["position"] for row in store.snapshot(ADMIN, ds["id"])["classes"]] == [0, 1]
    assert {obj["class_id"] for obj in store.image(ADMIN, ids["confirmed"])["annotations"]["objects"]} == {truck}
    assert store.save(BOB, ctx(again, "bob-save-3", "bob-tab"), boxes(car)).get("class_retirement") is None
