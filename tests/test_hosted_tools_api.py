"""Real auth/store/media/runtime API composition; model calls are fixture-only."""
from __future__ import annotations

import io
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from services.hosted.artifacts import ArtifactStore
from services.hosted.auth import AuthService
from services.hosted.errors import DomainError
from services.hosted.job_notices import install_job_notices
from services.hosted.runtime import AdapterSpec
from services.hosted.store import HostedStore
from services.hosted.tool_api import install_tool_api
from services.hosted.types import MutationContext

PASSWORD = "this is a long fixture password"


class FixtureTools:
    def __init__(self, *, config, device):
        self.config = config

    def execute(self, operation, payload, context):
        tag = str(payload.get("uuid", "") or payload.get("caption_request", {}).get("user_prompt", "") or "")
        if tag.startswith("hold"):
            root = Path(self.config["fixture_gate_root"])
            (root / (tag + ".started")).touch()
            while not (root / (tag + ".release")).exists():
                time.sleep(0.01)
        if "canonical_snapshot" in payload:
            from services.hosted.analysis import read_canonical_snapshot
            manifest = read_canonical_snapshot(payload["canonical_snapshot"], allowed_root=self.config["canonical_root"])
            return {"images": [image["id"] for image in manifest["images"]]}
        assert Path(payload["media_path"]).is_file()
        if operation == "qwen_caption_case":
            from tools.run_qwen_caption_flow_benchmark import summarize_caption, _qa_machine_validated_pair
            marker = Path(self.config["fixture_gate_root"]) / ("caption-attempt-" + context["image_id"])
            text = "A bounding box is visible." if not marker.exists() and tag == "retry-fixture" else "A red image."
            marker.touch()
            # This fixture doubles model output, including the verifier's
            # qualified row, while exercising real job retention/save binding.
            pairs = [_qa_machine_validated_pair({"question": "Which color is visible?", "answer": "Red."}, verifier_decision="accept")] if payload.get("settings", {}).get("instruction_dataset") else []
            return {"status": "ok", "response": {"caption": text, "used_counts": {}, "generated_qa_pairs": pairs, "recovery_events": [{"type": "fixture_recovery"}] if tag == "recovery-fixture" else [],
                "hosted_evidence": {"model_io": [{"raw_output": text}]}}, "caption_quality": summarize_caption(text, {})}
        return {"bbox": [0.5, 0.5, 0.25, 0.25], "image_id": context["image_id"]}


class PreviewUserTools:
    """Actual production adapter/Qwen preview without unused SAM weight loading."""
    def __new__(cls, *, config, device):
        from collections import OrderedDict
        from services.hosted.adapters import UserToolAdapter
        from services.hosted.qwen_adapters import QwenRuntime
        adapter = object.__new__(UserToolAdapter)
        adapter.config, adapter.device, adapter.capacity = config, device, config['capacity']
        adapter.slots = OrderedDict()
        adapter.classifier = adapter.sam3_prompts = adapter.sam3_chain = None
        adapter.qwen = QwenRuntime(config['qwen'], config['qwen']['device'])
        return adapter


from services.hosted.caption_batch import CaptionBatchAdapter


class FixtureCaptionBatch(CaptionBatchAdapter):
    """Exercise the real batch/case/health path with only generation doubled."""
    def _runtime(self):
        gate, held = self.config.get("fixture_gate"), self.config.get("fixture_hold_image")
        class Qwen:
            default_model = "qwen"
            io = [{"event": "prompt_budget", "prompt_tokens": 5, "input_tokens": 5,
                   "requested_max_new_tokens": 20, "effective_max_new_tokens": 20}]
            events, events_dropped, loaded = [], 0, {"qwen": True}
            def execute(self, operation, image, payload, context):
                if operation == "qwen_caption_preview":
                    return {"full_text": "Describe the actual image."}
                if gate:
                    marker = Path(gate) / (context["image_id"] + ".calls")
                    with marker.open("a") as stream:
                        stream.write("called\n")
                    if context["image_id"] == held:
                        (Path(gate) / "batch-held").touch()
                        while not (Path(gate) / "batch-release").exists():
                            time.sleep(.01)
                return {"caption": "A red square on a plain surface.", "used_counts": {}}
            def close(self):
                pass
        self.qwen = Qwen()
        return self.qwen


def op():
    return uuid.uuid4().hex


def eventually(check):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(Path(__file__).parent), os.environ.get("PYTHONPATH")))))
    source = tmp_path / "source-models"
    source.mkdir()
    (source / "model.pt").write_bytes(b"fixture model - never loaded as a neural network")
    (source / "head.meta.pkl").write_bytes(b"fixture recipe - never unpickled")
    qwen = source / "qwen"
    qwen.mkdir()
    (qwen / "config.json").write_text('{"model_type":"qwen3_vl"}')
    (qwen / "weights.safetensors").write_bytes(b"fixture weights - never loaded")
    gate = tmp_path / "gate"
    gate.mkdir()
    configuration = {
        "allowed_model_roots": [str(source)],
        "models": {
            "sam": {"kind": "sam1", "checkpoint": str(source / "model.pt"), "model_type": "vit_b"},
            "detector": {"kind": "yolo", "checkpoint": str(source / "model.pt"), "labels": ["vehicle"]},
            "classifier": {"kind": "classifier", "checkpoint": str(source / "model.pt"), "metadata_path": str(source / "head.meta.pkl"), "labels": ["vehicle"]},
            "qwen": {"kind": "qwen", "model_path": str(qwen), "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in qwen.iterdir()}},
        },
        "user_sam": {"default_model_id": "sam", "allowed_model_ids": ["sam"], "device": "cpu", "capacity": 1},
        "detector_device": "cpu",
        "user_qwen": {"default_model_id": "qwen", "allowed_model_ids": ["qwen"], "device": "cpu"},
        "heavy_jobs": {"fixture": {"factory": "test_hosted_tools_api:FixtureTools", "config": {"fixture_gate_root": str(gate)},
            "device": "cpu", "operation": "fixture_heavy", "allowed_parameters": ["uuid"], "timeout": 10}},
    }
    config_file = tmp_path / "models.json"
    config_file.write_text(json.dumps(configuration))
    monkeypatch.setenv("TATOR_HOSTED_MODEL_CONFIG", str(config_file))
    root = tmp_path / "state"
    store = HostedStore(root / "hosted.sqlite3")
    auth = AuthService(store)
    auth.bootstrap("admin", PASSWORD)
    admin_login = auth.login("admin", PASSWORD, "fixture")
    admin = auth.authenticate(admin_login.token)
    user = auth.create_user(admin, "alice")
    auth.redeem(user["invite_token"], PASSWORD)
    alice_login = auth.login("alice", PASSWORD, "fixture")
    alice = auth.authenticate(alice_login.token)
    artifacts = ArtifactStore(root / "artifacts")
    app = FastAPI()
    @app.exception_handler(DomainError)
    async def domain_error(request, error):
        payload = {"error": error.code, "detail": error.detail}
        for name in ("commit_outcome", "operation_id", "result_restricted"):
            value = getattr(error, name, None)
            if value is not None:
                payload[name] = value
        return JSONResponse(payload, status_code=error.status)
    def identity(request: Request):
        return auth.authenticate(request.headers.get("authorization", ""),
            csrf=request.headers.get("x-tator-csrf", "") if request.method != "GET" else None)
    def administrator(actor=Depends(identity)):
        auth.require_admin(actor)
        return actor
    controller = install_tool_api(app, store, auth, artifacts, identity, administrator, root)
    install_job_notices(app, store, administrator)
    original_spec = controller._spec
    def fixture_spec(actor, dataset_id, operation):
        selected, owner = original_spec(actor, dataset_id, operation)
        config = json.loads(json.dumps(dict(selected.config), default=lambda value: dict(value) if hasattr(value, "items") else list(value)))
        config["fixture_gate_root"] = str(gate)
        return AdapterSpec("test_hosted_tools_api:FixtureTools", config, "cpu"), owner
    monkeypatch.setattr(controller, "_spec", fixture_spec)
    admin_client = TestClient(app, headers={"authorization": admin_login.token, "x-tator-csrf": admin_login.csrf})
    client = TestClient(app, headers={"authorization": alice_login.token, "x-tator-csrf": alice_login.csrf})
    dataset = store.create_dataset(admin, "Runtime fixture", ["vehicle"], op())
    images = []
    for color in ("red", "green"):
        content = io.BytesIO()
        Image.new("RGB", (64, 48), color).save(content, format="PNG")
        ref = artifacts.put_bytes(content.getvalue())
        images.append(store.import_image(admin, dataset["id"], ref.sha256, color + ".png", {}, op(), width=64, height=48, size_bytes=ref.size_bytes))
    expected = {image["id"]: {"expected_version": image["current_version"], "generation": image["generation"]} for image in images}
    assignment = store.assign(admin, dataset["id"], [image["id"] for image in images], alice.user_id, op(), expected=expected)
    images = assignment["images"]
    yield {"app": app, "store": store, "auth": auth, "artifacts": artifacts, "controller": controller,
           "admin": admin, "alice": alice, "admin_client": admin_client, "client": client, "images": images,
           "dataset": dataset, "gate": gate, "root": root, "configuration": configuration}
    controller.close()


def request(image, operation="sam_point", **parameters):
    return {"dataset_id": image["dataset_id"], "image_id": image["id"], "expected_version": image["current_version"],
        "generation": image["generation"], "editor_id": "alice-editor", "operation": operation,
        "parameters": {"point_x": 20, "point_y": 15, **parameters}}


def install(system, model="sam"):
    response = system["admin_client"].post(f"/api/hosted/tools/models/{model}/install", json={"operation_id": op()})
    assert response.status_code == 200, response.text


def acquire(system, image):
    return system["store"].acquire_editor(system["alice"], image["id"], "alice-editor", expected_version=image["current_version"], generation=image["generation"])


def test_restored_mlx_preference_is_preserved_but_unavailable_on_cuda(system):
    controller = system['controller']
    source = Path(controller.configuration['models']['sam']['checkpoint']).parent / 'mlx-sam3'
    source.mkdir()
    files = {'config.json': json.dumps({'model_type':'sam3_video','detector_config':{'model_type':'sam3'},'tracker_config':{'model_type':'sam3_tracker_video'}}),
             'model.safetensors':'fixture', 'processor_config.json':'{}', 'tokenizer.json':'{}', 'tokenizer_config.json':'{}'}
    for name, content in files.items():
        (source/name).write_text(content)
    controller.configuration['models']['mlx-sam3'] = {'kind':'sam3','backend':'mlx','model_path':str(source),
        'files':{name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in files}}
    install(system, 'sam')
    install(system, 'mlx-sam3')
    controller.configuration['user_sam']['device'] = 'mps'
    selected = system['client'].post('/api/hosted/tools/sam',json={'model_id':'mlx-sam3','expected_revision':0,'operation_id':op()})
    assert selected.status_code == 200, selected.text
    controller.configuration['user_sam']['device'] = 'cuda:0'
    catalog = system['client'].get('/api/hosted/tools/catalog').json()
    assert catalog['sam']['model_id'] == 'mlx-sam3'
    assert catalog['sam']['revision'] == 1 and not catalog['sam']['available']
    assert catalog['sam_allowed_model_ids'] == ['sam']
    assert next(row for row in catalog['models'] if row['model_id']=='mlx-sam3')['available'] is False
    failed = system['client'].post('/api/hosted/tools/request',json=request(system['images'][0], 'sam_preload'))
    assert failed.status_code == 503 and failed.json()['error'] == 'tool_not_configured'
    replaced = system['client'].post('/api/hosted/tools/sam',json={'model_id':'sam','expected_revision':1,'operation_id':op()})
    assert replaced.status_code == 200
    assert system['client'].get('/api/hosted/tools/catalog').json()['sam']['available'] is True


def test_saved_sam_recipe_metadata_private_cascades_and_admission(system):
    """Installed identity and private preset ownership compose with real auth/store."""
    controller, client, admin = system["controller"], system["client"], system["admin_client"]
    source = Path(controller.configuration["models"]["sam"]["checkpoint"]).parent
    (source / "vocab.gz").write_bytes(b"fixture vocabulary")
    recipe = source / "vehicle-recipe"
    recipe.mkdir()
    content = json.dumps({"class_name": "vehicle", "recipe": {"mode": "sam3_steps", "steps": [{"type": "text", "text_prompt": "vehicle"}], "clip_head": {"path": "head.npz"}}})
    (recipe / "recipe.json").write_text(content)
    controller.configuration["models"].update({
        "sam3": {"kind": "sam3", "checkpoint": str(source / "model.pt"), "bpe_path": str(source / "vocab.gz")},
        "vehicle-recipe": {"kind": "sam3_recipe", "model_path": str(recipe), "files": {"recipe.json": hashlib.sha256(content.encode()).hexdigest()},
            "recipe_file": "recipe.json", "components": {"sam3": "sam3", "extra_classifier": "classifier"}},
    })
    for model in ("sam", "sam3", "classifier", "vehicle-recipe"):
        install(system, model)
    dataset_id = system["dataset"]["id"]
    path = f"/api/hosted/tools/datasets/{dataset_id}"
    selection = {"model_ids": ["vehicle-recipe"], "expected_revision": system["store"].get_dataset(system["admin"], dataset_id)["revision"], "operation_id": op()}
    assert client.post(path + "/sam3-recipes", json=selection).status_code == 403
    response = admin.post(path + "/sam3-recipes", json=selection)
    assert response.status_code == 200, response.text
    assert admin.post(path + "/sam3-recipes", json=selection).json() == response.json()
    metadata = client.get(f"/api/hosted/tools/metadata?dataset_id={dataset_id}").json()
    assert metadata["sam3_recipes"][0]["class_id"] == 0
    assert metadata["sam3_recipes"][0]["clip_head"] == {"registered": True}
    assert metadata["classifiers"][0]["path"] == "classifier"
    assert [model["id"] for model in metadata["sam_models"]] == ["sam", "sam3"]  # Every installed compatible SAM is a personal tool.
    saved = {"label": "Vehicle pass", "steps": [{"recipe_id": "vehicle-recipe"}], "operation_id": op()}
    result = client.post(path + "/cascades", json=saved)
    assert result.status_code == 200, result.text
    cascade = result.json()
    assert client.post(path + "/cascades", json=saved).json() == cascade
    assert admin.get(path + "/cascades").json() == []
    assert admin.get(path + "/cascades/" + cascade["id"]).status_code == 404
    assert client.post(path + "/cascades", json={**saved, "operation_id": op(), "steps": [{"recipe_id": "../outside"}]}).status_code == 403
    image = acquire(system, system["images"][0])
    body = request(image, "sam3_recipe_chain")
    body["parameters"] = {"steps": [{"recipe_id": "vehicle-recipe"}]}
    accepted = client.post("/api/hosted/tools/request", json=body)
    assert accepted.status_code == 202, accepted.text
    assert finish(client, accepted.json()["id"])[0]["state"] == "completed"
    body["parameters"]["steps"][0]["override_class_id"] = 8
    assert client.post("/api/hosted/tools/request", json=body).status_code == 422
    removal = {"expected_revision": cascade["revision"], "operation_id": op()}
    assert client.post(path + "/cascades/" + cascade["id"] + "/delete", json=removal).status_code == 200
    assert client.get(path + "/cascades").json() == []


def test_caption_guidance_is_frozen_and_explicit_empty_override_wins(system):
    install(system)
    install(system, "qwen")
    store, admin, client = system["store"], system["admin"], system["client"]
    dataset_id = system["dataset"]["id"]
    dataset = store.get_dataset(admin, dataset_id)
    dataset = store.patch_dataset_settings(admin, dataset_id, {"context": "Original scene context", "labelmap_glossary": "vehicle: road transport"}, dataset["revision"], op())
    image = acquire(system, system["images"][0])
    body = {key: value for key, value in request(image).items() if key not in {"operation", "parameters"}}
    body.update(operation_id=op(), caption_request={}, settings={"attempts": 1})
    first = client.post("/api/hosted/tools/caption-jobs", json=body)
    assert first.status_code == 202, first.text
    job_id = first.json()["job_id"]
    finished = eventually(lambda: (row if (row := client.get("/api/hosted/tools/caption-jobs/" + job_id).json())["status"] == "completed" else None))
    assert finished["request"]["caption_request"] == {"user_prompt": "Original scene context", "labelmap_glossary": "vehicle: road transport"}
    store.patch_dataset_settings(admin, dataset_id, {"context": "New scene context"}, dataset["revision"], op())
    replay = client.post("/api/hosted/tools/caption-jobs", json=body)
    assert replay.status_code == 202 and replay.json()["job_id"] == job_id
    assert replay.json()["request"]["caption_request"] == finished["request"]["caption_request"]
    body.update(operation_id=op(), caption_request={"user_prompt": "", "labelmap_glossary": ""})
    explicit = client.post("/api/hosted/tools/caption-jobs", json=body)
    assert explicit.status_code == 202, explicit.text
    assert explicit.json()["request"]["caption_request"] == body["caption_request"]


def finish(client, request_id):
    url = "/api/hosted/tools/requests/" + request_id
    status = eventually(lambda: (value if (value := client.get(url).json()).get("state") in {"completed", "stale", "failed", "cancelled"} else None))
    return status, client.get(url + "/result")


def test_real_api_media_authority_preload_and_server_only_model_setup(system):
    client, admin = system["client"], system["admin_client"]
    image = system["images"][0]
    assert client.post("/api/hosted/tools/models/sam/install", json={"operation_id": op()}).status_code == 403
    assert client.post("/api/hosted/tools/request", json=request(image, "sam_preload")).status_code == 503
    install(system)
    preload = client.post("/api/hosted/tools/request", json=request(image, "sam_preload", slot="next"))
    assert preload.status_code == 202, preload.text
    assert finish(client, preload.json()["id"])[0]["state"] == "completed"
    assert client.post("/api/hosted/tools/request", json=request(image)).status_code == 409
    image = acquire(system, image)
    accepted = client.post("/api/hosted/tools/request", json=request(image))
    assert accepted.status_code == 202, accepted.text
    status, result = finish(client, accepted.json()["id"])
    assert status["state"] == "completed", status
    assert result.status_code == 200 and result.json()["result"]["image_id"] == image["id"]
    assert "session_id" not in result.text and "media_path" not in result.text and "checkpoint" not in result.text
    assert admin.get(f"/api/hosted/tools/requests/{accepted.json()['id']}").status_code == 404
    for internal in ({"media_path": "/etc/passwd"}, {"source_media_hash": "a" * 64}):
        bad = request(image, **internal)
        assert client.post("/api/hosted/tools/request", json=bad).status_code == 422
    bad = request(image)
    bad["dataset_id"] = "different-dataset"
    assert client.post("/api/hosted/tools/request", json=bad).status_code == 409
    assert client.post("/api/hosted/tools/request", json=request(image, "sam_point_auto")).status_code == 503
    eventually(lambda: not list(system["controller"].media_root.iterdir()))


def test_queued_authority_is_bound_to_original_login_session(system):
    install(system)
    image = acquire(system, system["images"][0])
    client = system["client"]
    active = client.post("/api/hosted/tools/request", json=request(image, uuid="hold-session")).json()["id"]
    eventually(lambda: (system["gate"] / "hold-session.started").exists())
    queued = client.post("/api/hosted/tools/request", json=request(image)).json()["id"]
    system["auth"].logout(client.headers["authorization"])
    (system["gate"] / "hold-session.release").touch()
    runtime = system["controller"]._runtime
    assert runtime.wait(active, actor_id=system["alice"].user_id, timeout=12)["state"] == "stale"
    assert runtime.wait(queued, actor_id=system["alice"].user_id, timeout=12)["state"] == "stale"
    new_login = system["auth"].login("alice", PASSWORD, "fixture")
    fresh = TestClient(system["app"], headers={"authorization": new_login.token, "x-tator-csrf": new_login.csrf})
    assert fresh.get(f"/api/hosted/tools/requests/{active}/result").status_code == 409
    assert client.get(f"/api/hosted/tools/requests/{active}").status_code == 401


def test_detector_selection_cas_preserves_settings_and_recovers_receipt(system):
    install(system, "detector")
    store, admin, dataset_id = system["store"], system["admin"], system["dataset"]["id"]
    current = store.get_dataset(admin, dataset_id)
    current = store.patch_dataset_settings(admin, dataset_id, {"salad": {"id": "keep-recipe"}}, current["revision"], op())
    selection = {"model_id": "detector", "expected_revision": current["revision"], "operation_id": op()}
    url = f"/api/hosted/tools/datasets/{dataset_id}/detector"
    assert system["client"].post(url, json=selection).status_code == 403
    response = system["admin_client"].post(url, json=selection)
    assert response.status_code == 200, response.text
    assert response.json()["settings"]["salad"] == {"id": "keep-recipe"}
    latest = store.patch_dataset_settings(admin, dataset_id, {"other": True}, response.json()["revision"], op())
    assert system["admin_client"].post(url, json=selection).json() == response.json()
    stale = {**selection, "operation_id": op()}
    assert system["admin_client"].post(url, json=stale).status_code == 409
    image = acquire(system, system["images"][0])
    queued = system["client"].post("/api/hosted/tools/request", json=request(image, "detect_full"))
    assert queued.status_code == 202, queued.text
    assert finish(system["client"], queued.json()["id"])[0]["state"] == "completed"
    with store.read_connection() as con:
        refs = con.execute("SELECT sha256 FROM hosted_artifact_references WHERE kind='tool_model'").fetchall()
        assert len(refs) == 1
        definition = json.loads(con.execute("SELECT definition_json FROM hosted_tool_models WHERE model_id='detector'").fetchone()[0])
        assert "checkpoint" not in definition and definition["checkpoint_sha256"] == refs[0][0]


@pytest.mark.parametrize("operation", ["yolo_training", "rfdetr_training"])
def test_trained_detector_installs_published_weights_and_survives_restart(system, operation):
    """A server training job's published weights become an installed detector."""
    import shutil
    from services.hosted.tool_api import ToolController
    store, admin, controller = system["store"], system["admin"], system["controller"]
    dataset_id = system["dataset"]["id"]
    job = controller.analysis.capture(admin, dataset_id, operation, {}, op())
    native_id = "fixture" + uuid.uuid4().hex[:8]
    directory = system["root"] / "native-training" / "job"
    run = directory / ("yolo_runs" if operation == "yolo_training" else "rfdetr_runs") / native_id
    run.mkdir(parents=True)
    weights = ["best.pt"] if operation == "yolo_training" else ["checkpoint_best_total.pth", "checkpoint_best_ema.pth"]
    for name in weights:
        (run / name).write_bytes(b"trained fixture weights - never loaded " + name.encode())
    (run / "labelmap.txt").write_text("vehicle\n")
    (run / "run.json").write_text(json.dumps({"status": "succeeded", "config": {"task": "detect", "variant": "rfdetr-nano"},
                                              "result": {"best_path": str(run / weights[0])}}))
    (directory / "result.json").write_text(json.dumps({"snapshot_id": job["snapshot_id"], "dataset_id": dataset_id, "revision": job["dataset_revision"],
                                                       "engine_result": {"native_job_id": native_id, "status": {"status": "succeeded"}}}))
    entries = [{"relative_path": path.relative_to(directory).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}
               for path in sorted(directory.rglob("*")) if path.is_file()]
    receipt = directory / "receipt.json"
    receipt.write_text(json.dumps({"operation": operation, "state": "complete", "result_path": "result.json", "artifacts": entries}))
    output = {"operation": operation, "snapshot_id": job["snapshot_id"], "dataset_id": dataset_id, "revision": job["dataset_revision"],
              "native_directory": str(directory), "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(), "receipt_size_bytes": receipt.stat().st_size}
    controller.analysis.publish_native_result(admin, job["job_id"], output, op(), native_root=directory.parent)
    shutil.rmtree(directory)  # Installation must use only the published artifacts.
    with store.read_connection() as con:
        published = con.execute("SELECT sha256 FROM hosted_analysis_artifacts WHERE job_id=? AND relative_path=?",
                                (job["job_id"], run.relative_to(directory).as_posix() + "/" + weights[0])).fetchone()[0]

    url, body = "/api/hosted/tools/models/from-analysis", {"analysis_job_id": job["job_id"], "model_id": "trained-detector", "operation_id": op()}
    assert system["client"].post(url, json=body).status_code == 403
    other = controller.analysis.capture(admin, dataset_id, "statistics", {}, op())
    refused = system["admin_client"].post(url, json={**body, "analysis_job_id": other["job_id"], "operation_id": op()})
    assert refused.status_code == 422 and refused.json()["error"] == "trained_model_job_not_supported", refused.text
    response = system["admin_client"].post(url, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["checkpoint_sha256"] == published and response.json()["source"]["analysis_job_id"] == job["job_id"]
    assert system["admin_client"].post(url, json=body).json() == response.json()
    again = system["admin_client"].post(url, json={**body, "operation_id": op()})
    assert again.status_code == 409 and again.json()["error"] == "tool_model_exists"
    with store.read_connection() as con:
        stored = json.loads(con.execute("SELECT definition_json FROM hosted_tool_models WHERE model_id='trained-detector'").fetchone()[0])
        assert con.execute("SELECT 1 FROM hosted_artifact_references WHERE kind='tool_model' AND owner_id='trained-detector' AND sha256=?", (published,)).fetchone()
    assert stored["checkpoint_sha256"] == published and "checkpoint" not in stored
    if operation == "rfdetr_training":
        assert stored["variant"] == "rfdetr-nano" and stored["class_ids"] == [0]
    # The existing dataset-detector selection accepts it, mapped by the trained classes.
    current = store.get_dataset(admin, dataset_id)
    mapping = dict(zip(stored["labels"], stored["source"]["dataset_class_ids"]))
    selected = system["admin_client"].post(f"/api/hosted/tools/datasets/{dataset_id}/detector",
        json={"model_id": "trained-detector", "expected_revision": current["revision"], "class_mapping": mapping, "operation_id": op()})
    assert selected.status_code == 200, selected.text
    controller.close()
    restarted = ToolController(store, system["auth"], system["artifacts"], system["root"], configuration=controller.configuration)
    try:
        definition = restarted.registry.definition("trained-detector")
        assert definition["checkpoint_sha256"] == published and "trained-detector" not in restarted.unavailable_models
        assert Path(definition["checkpoint"]).is_relative_to(restarted.model_root)
        assert hashlib.sha256(Path(definition["checkpoint"]).read_bytes()).hexdigest() == published
    finally:
        restarted.close()


def test_trained_class_predictor_installs_published_head_and_links_its_classes(system):
    """A Train class predictor result becomes an installed class predictor."""
    import shutil
    store, admin, controller = system["store"], system["admin"], system["controller"]
    dataset_id = system["dataset"]["id"]
    job = controller.analysis.capture(admin, dataset_id, "clip_training", {}, op())
    directory = system["root"] / "native-training" / "classifier"
    outputs = directory / "classifier-output"
    outputs.mkdir(parents=True)
    (outputs / "classifier.pkl").write_bytes(b"trained head - never unpickled by the server")
    (outputs / "classifier.meta.pkl").write_bytes(b"trained recipe - never unpickled by the server")
    (outputs / "classes.json").write_text(json.dumps({"classes": ["__bg_0", "vehicle"], "background_classes": ["__bg_0"]}))
    (directory / "result.json").write_text(json.dumps({"snapshot_id": job["snapshot_id"], "dataset_id": dataset_id, "revision": job["dataset_revision"],
                                                       "engine_result": {"head_classes": ["__bg_0", "vehicle"]}}))
    entries = [{"relative_path": path.relative_to(directory).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}
               for path in sorted(directory.rglob("*")) if path.is_file()]
    receipt = directory / "receipt.json"
    receipt.write_text(json.dumps({"operation": "clip_training", "state": "complete", "result_path": "result.json", "artifacts": entries}))
    output = {"operation": "clip_training", "snapshot_id": job["snapshot_id"], "dataset_id": dataset_id, "revision": job["dataset_revision"],
              "native_directory": str(directory), "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(), "receipt_size_bytes": receipt.stat().st_size}
    controller.analysis.publish_native_result(admin, job["job_id"], output, op(), native_root=directory.parent)
    head = hashlib.sha256((outputs / "classifier.pkl").read_bytes()).hexdigest()
    shutil.rmtree(directory)  # Installation must use only the published artifacts.

    url, body = "/api/hosted/tools/models/from-analysis", {"analysis_job_id": job["job_id"], "model_id": "trained-classifier", "operation_id": op()}
    response = system["admin_client"].post(url, json=body)
    assert response.status_code == 200, response.text
    vehicle = system["dataset"]["classes"][0]["id"]
    assert response.json()["kind"] == "classifier" and response.json()["checkpoint_sha256"] == head
    assert response.json()["labels"] == ["vehicle"] and response.json()["source"]["dataset_class_ids"] == [vehicle]
    definition = controller.registry.definition("trained-classifier")
    assert definition["kind"] == "classifier" and Path(definition["metadata_path"]).is_file()
    current = store.get_dataset(admin, dataset_id)
    selected = system["admin_client"].post(f"/api/hosted/tools/datasets/{dataset_id}/classifier",
        json={"model_id": "trained-classifier", "expected_revision": current["revision"], "class_mapping": {"vehicle": vehicle}, "operation_id": op()})
    assert selected.status_code == 200, selected.text
    assert selected.json()["settings"]["classifier"]["model_id"] == "trained-classifier"


def test_detector_label_follows_class_retirement(system):
    install(system, "detector")
    store, admin, dataset_id = system["store"], system["admin"], system["dataset"]["id"]
    current = store.get_dataset(admin, dataset_id)
    url = f"/api/hosted/tools/datasets/{dataset_id}/detector"
    selected = system["admin_client"].post(url, json={"model_id": "detector", "expected_revision": current["revision"], "operation_id": op()})
    assert selected.status_code == 200, selected.text
    vehicle = current["classes"][0]["id"]
    truck = store.add_class(admin, dataset_id, "truck", op(), current["class_version"])
    bus = store.add_class(admin, dataset_id, "bus", op(), truck["class_version"])
    # Merge: the model label now produces the class the boxes were merged into.
    merged = store.retire_class(admin, dataset_id, vehicle, "merge", op(), bus["class_version"], target_class_id=truck["class"]["id"])
    assert merged["model_settings"] == [{"kind": "detector", "model_id": "detector", "labels": ["vehicle"]}]
    spec, _ = system["controller"]._spec(system["alice"], dataset_id, "detect_full")
    assert spec.config["detector"]["class_bindings"]["vehicle"]["id"] == truck["class"]["id"]
    # Delete: the label is ignored, and the selection still counts as checked.
    store.retire_class(admin, dataset_id, truck["class"]["id"], "delete", op(), merged["class_version"], background_empty=True)
    spec, _ = system["controller"]._spec(system["alice"], dataset_id, "detect_full")
    assert spec.config["detector"]["class_bindings"] == {"vehicle": None}
    # An administrator may ignore a label on purpose, but not every label.
    current = store.get_dataset(admin, dataset_id)
    body = {"model_id": "detector", "expected_revision": current["revision"], "class_mapping": {"vehicle": None}, "operation_id": op()}
    refused = system["admin_client"].post(url, json=body)
    assert refused.status_code == 422 and refused.json()["error"] == "tool_class_mapping_invalid", refused.text


def test_classifier_artifacts_class_binding_and_private_runtime_state(system):
    install(system)
    install(system, "classifier")
    install(system, "detector")
    store, admin, dataset_id = system["store"], system["admin"], system["dataset"]["id"]
    dataset = store.get_dataset(admin, dataset_id)
    body = {"model_id": "classifier", "expected_revision": dataset["revision"], "operation_id": op()}
    url = f"/api/hosted/tools/datasets/{dataset_id}/classifier"
    selected = system["admin_client"].post(url, json=body)
    assert selected.status_code == 200, selected.text
    assert selected.json()["settings"]["classifier"]["class_mapping"] == {"vehicle": dataset["classes"][0]["id"]}
    with store.read_connection() as con:
        refs = con.execute("SELECT sha256 FROM hosted_artifact_references WHERE kind='tool_model' AND owner_id='classifier'").fetchall()
        assert len(refs) == 2
        definition = json.loads(con.execute("SELECT definition_json FROM hosted_tool_models WHERE model_id='classifier'").fetchone()[0])
        assert definition["metadata_sha256"] in {row[0] for row in refs}
        assert "metadata_path" not in definition
    image = acquire(system, system["images"][0])
    pending = system["client"].post("/api/hosted/tools/request", json=request(image, "sam_point_auto", uuid="hold-class-change"))
    assert pending.status_code == 202, pending.text
    eventually(lambda: (system["gate"] / "hold-class-change.started").exists())
    renamed = store.rename_class(admin, dataset_id, dataset["classes"][0]["id"], "renamed vehicle", op(), expected_class_version=dataset["class_version"])
    # Class identity survives renaming; results captured with old names do not.
    assert renamed["name"] == "renamed vehicle"
    (system["gate"] / "hold-class-change.release").touch()
    assert finish(system["client"], pending.json()["id"])[0]["state"] == "stale"
    assert system["admin_client"].post(url, json=body).json() == selected.json()
    state = system["client"].get("/api/hosted/tools/state", params={"dataset_id": dataset_id})
    assert state.status_code == 200, state.text
    assert state.json()["capabilities"]["sam_point_auto"]["configured"] is True
    assert "pid" not in state.text and "owners" not in state.text and "session_id" not in state.text
    catalog = system["client"].get("/api/hosted/tools/catalog", params={"dataset_id": dataset_id}).json()
    assert "classifier" in {row["model_id"] for row in catalog["models"]}
    dataset = store.get_dataset(admin, dataset_id)
    # Unmatched label names require an explicit admin mapping; no numeric fallback.
    detector_body = {"model_id": "detector", "expected_revision": dataset["revision"], "operation_id": op()}
    detector_url = f"/api/hosted/tools/datasets/{dataset_id}/detector"
    assert system["admin_client"].post(detector_url, json=detector_body).status_code == 422
    detector_body["class_mapping"] = {"vehicle": dataset["classes"][0]["id"]}
    assert system["admin_client"].post(detector_url, json=detector_body).status_code == 200
    spec, _ = system["controller"]._spec(system["alice"], dataset_id, "detect_full")
    assert spec.config["detector"]["class_bindings"]["vehicle"]["name"] == "renamed vehicle"


def test_heavy_uses_confirmed_snapshot_and_durable_no_replay_receipt(system):
    store, alice, admin = system["store"], system["alice"], system["admin"]
    image = acquire(system, system["images"][0])
    def ctx(value, editor="alice-editor"):
        return MutationContext(value["id"], value["current_version"], value["generation"], editor, op())
    image = store.save(alice, ctx(image), {"objects": []}, complete=True, negative=True)
    image = store.submit(alice, ctx(image))
    image = store.acquire_editor(admin, image["id"], "admin-editor", expected_version=image["current_version"], generation=image["generation"])
    confirmed = store.approve(admin, ctx(image, "admin-editor"))
    body = {"dataset_id": system["dataset"]["id"], "job": "fixture", "operation_id": op(), "parameters": {"uuid": "hold-heavy-api"}}
    assert system["client"].post("/api/hosted/tools/heavy", json=body).status_code == 403
    accepted = system["admin_client"].post("/api/hosted/tools/heavy", json=body)
    assert accepted.status_code == 202, accepted.text
    request_id = accepted.json()["id"]
    eventually(lambda: (system["gate"] / "hold-heavy-api.started").exists())
    # Real actor/session/version/lease guarded manual storage remains available
    # while the isolated heavy worker is active; it does not enter that queue.
    second = acquire(system, system["images"][1])
    draft = store.save(alice, ctx(second), {"objects": []}, complete=True, negative=True)
    assert draft["current_version"] != second["current_version"]
    assert system["client"].get("/api/hosted/tools/state").json()["phase"] == "heavy"
    (system["gate"] / "hold-heavy-api.release").touch()
    status, result = finish(system["admin_client"], request_id)
    assert status["state"] == "completed", status
    assert result.json()["result"] == {"images": [confirmed["id"]]}  # Other Incoming excluded.
    retried = system["admin_client"].post("/api/hosted/tools/heavy", json=body)
    assert retried.status_code == 202 and retried.json()["id"] == request_id
    assert retried.json()["state"] == "completed"


def test_qwen_install_is_portable_registered_and_model_choice_restricted(system):
    install(system)
    image = acquire(system, system["images"][0])
    body = request(image, "qwen_caption")
    body["parameters"] = {"user_prompt": "Describe this fixture", "model_id": "qwen"}
    assert system["client"].post("/api/hosted/tools/request", json=body).status_code == 503
    install(system, "qwen")
    accepted = system["client"].post("/api/hosted/tools/request", json=body)
    assert accepted.status_code == 202, accepted.text
    assert finish(system["client"], accepted.json()["id"])[0]["state"] == "completed"
    body["operation"] = "qwen_caption_preview"
    preview = system["client"].post("/api/hosted/tools/request", json=body)
    assert preview.status_code == 202, preview.text
    assert finish(system["client"], preview.json()["id"])[0]["state"] == "completed"
    catalog = system["client"].get("/api/hosted/tools/catalog").json()
    assert catalog["parameters"]["qwen_caption_preview"] == catalog["parameters"]["qwen_caption"]
    body["parameters"]["model_id"] = "unregistered-model"
    assert system["client"].post("/api/hosted/tools/request", json=body).status_code == 403
    body["parameters"] = {"unload_others": True}
    assert system["client"].post("/api/hosted/tools/request", json=body).status_code == 422
    with system["store"].read_connection() as con:
        definition = json.loads(con.execute("SELECT definition_json FROM hosted_tool_models WHERE model_id='qwen'").fetchone()[0])
        refs = {row[0] for row in con.execute("SELECT sha256 FROM hosted_artifact_references WHERE kind='tool_model' AND owner_id='qwen'")}
    assert "model_path" not in definition
    assert {definition["checkpoint_sha256"], *definition["files"].values()} <= refs
    # Lose the configured external source; the installed definition still
    # reconstructs only its registered immutable files on a fresh controller.
    source = Path(system["configuration"]["models"]["qwen"]["model_path"])
    source.rename(source.with_name("source-offline"))
    from services.hosted.tool_api import ToolController
    controller = ToolController(system["store"], system["auth"], system["artifacts"], system["root"], configuration=system["configuration"])
    try:
        definition = controller.registry.definition("qwen")
        for relative, digest in definition["files"].items():
            assert hashlib.sha256((Path(definition["model_path"]) / relative).read_bytes()).hexdigest() == digest
        assert "qwen" in {row["model_id"] for row in controller.catalog(system["alice"])["models"]}
    finally:
        controller.close()


def test_native_heavy_publishes_artifacts_and_recovers_result_without_reexecution(system):
    from services.hosted.tool_api import NATIVE_ANALYSIS_FACTORY, ToolController
    store, alice, admin = system["store"], system["alice"], system["admin"]
    image = acquire(system, system["images"][0])
    def context(value, editor="alice-editor"):
        return MutationContext(value["id"], value["current_version"], value["generation"], editor, op())
    image = store.save(alice, context(image), {"objects": []}, complete=True, negative=True)
    image = store.submit(alice, context(image))
    image = store.acquire_editor(admin, image["id"], "admin-editor", expected_version=image["current_version"], generation=image["generation"])
    store.approve(admin, context(image, "admin-editor"))
    controller = system["controller"]
    native_root = (system["root"] / "native").resolve()
    controller.configuration["heavy_jobs"]["statistics"] = {"factory": NATIVE_ANALYSIS_FACTORY,
        "config": {"native_root": str(native_root)}, "device": "cpu", "operation": "statistics",
        "allowed_parameters": [], "timeout": 30}
    body = {"dataset_id": system["dataset"]["id"], "job": "statistics", "operation_id": op(), "parameters": {}}
    response = system["admin_client"].post("/api/hosted/tools/heavy", json=body)
    assert response.status_code == 202, response.text
    request_id, job_id = response.json()["id"], response.json()["analysis_job_id"]
    status, result = finish(system["admin_client"], request_id)
    assert status["state"] == "completed", status
    assert status["publication_state"] == "complete"
    published = result.json()
    assert published["analysis_job_id"] == job_id and published["result"]["state"] == "complete"
    assert "native_directory" not in result.text
    assert controller.analysis.status(admin, job_id)["state"] == "complete"
    reference = controller.analysis.result_reference(admin, job_id)
    system["artifacts"].verify(reference)
    eventually(lambda: request_id not in controller._pins)
    # Retained artifacts and receipt survive private native worktree loss and a
    # new supervisor. Neither result retrieval nor command retry runs compute.
    import shutil
    shutil.rmtree(native_root)
    controller.close()
    restarted = ToolController(store, system["auth"], system["artifacts"], system["root"], configuration=controller.configuration)
    try:
        assert restarted.result(admin, request_id) == published
        from services.hosted.tool_api import HeavyRequest
        assert restarted.heavy(admin, HeavyRequest(**body))["state"] == "completed"
        assert not native_root.exists()
    finally:
        restarted.close()


def test_ingestion_admission_pins_separate_unassigned_candidates(system, monkeypatch):
    from services.hosted.analysis import read_canonical_snapshot, read_candidate_set
    from services.hosted.runtime import RuntimeRejected
    from services.hosted.tool_api import NATIVE_ANALYSIS_FACTORY
    controller, store, admin = system["controller"], system["store"], system["admin"]
    image_bytes = io.BytesIO()
    Image.new("RGB", (16, 16), "blue").save(image_bytes, "PNG")
    media = system["artifacts"].put_bytes(image_bytes.getvalue())
    image = store.import_image(admin, system["dataset"]["id"], media.sha256, "new.png", {}, op(), width=16, height=16, size_bytes=media.size_bytes)
    controller.configuration["heavy_jobs"]["ingestion"] = {"factory": NATIVE_ANALYSIS_FACTORY,
        "config": {"native_root": str(system["root"] / "native")}, "device": "cpu", "operation": "ingestion",
        "allowed_parameters": ["candidate_image_ids"], "timeout": 30}
    observed = {}
    def inspect_admission(context, spec, operation, payload, **kwargs):
        reference = read_canonical_snapshot(payload["canonical_snapshot"], allowed_root=controller.media_root)
        candidates = read_candidate_set(payload["candidate_set"], allowed_root=controller.media_root)
        assert operation == "ingestion" and reference["images"] == []
        assert [item["id"] for item in candidates["images"]] == [image["id"]]
        assert "candidate_image_ids" not in payload
        assert dict(spec.config["hosted_salad_heads"]) == {}
        observed.update(candidates=candidates)
        raise RuntimeRejected("fixture_stops_before_neural_compute")
    monkeypatch.setattr(controller._ensure_runtime(), "begin_heavy", inspect_admission)
    body = {"dataset_id": system["dataset"]["id"], "job": "ingestion", "operation_id": op(), "parameters": {"candidate_image_ids": [image["id"]]}}
    response = system["admin_client"].post("/api/hosted/tools/heavy", json=body)
    assert response.status_code == 409 and response.json()["error"] == "fixture_stops_before_neural_compute"
    frozen = controller.analysis.get_candidate_set(admin, observed["candidates"]["candidate_set_id"])
    assert frozen["manifest"]["images"][0]["version_id"] == image["current_version"]
    assert "media_path" not in frozen["manifest"]["images"][0]
    assert store.image(admin, image["id"])["state"] == "unassigned"
    body.update(operation_id=op(), parameters={"candidate_image_ids": [system["images"][0]["id"]]})
    assert system["admin_client"].post("/api/hosted/tools/heavy", json=body).json()["error"] == "ingestion_candidate_not_unassigned_incoming"


def test_object_aware_ingestion_is_refused_up_front_when_it_cannot_run(system):
    """Asking for objects never quietly becomes a whole-image run."""
    from services.hosted.tool_api import NATIVE_ANALYSIS_FACTORY
    controller, dataset_id = system["controller"], system["dataset"]["id"]
    task = {"factory": NATIVE_ANALYSIS_FACTORY, "config": {"native_root": str(system["root"] / "native")},
            "device": "cpu", "operation": "ingestion", "allowed_parameters": [], "timeout": 30}
    controller.configuration["heavy_jobs"]["ingestion"] = task
    def start():
        return system["admin_client"].post("/api/hosted/tools/heavy", json={"dataset_id": dataset_id, "job": "ingestion", "operation_id": op(),
            "parameters": {"candidate_image_ids": [system["images"][0]["id"]], "object_aware": True, "object_weight": 0.5, "detector_confidence": 0.5}})
    def mode():
        return system["admin_client"].get(f"/api/hosted/tools/catalog?dataset_id={dataset_id}").json()["heavy_job_options"]["ingestion"]["object_mode"]
    refused = start()
    assert refused.status_code == 409 and refused.json()["error"] == "ingestion_object_mode_unavailable"
    assert "no detector" in refused.json()["detail"] and mode() == {**mode(), "available": False, "detector": None, "reason": refused.json()["detail"]}
    # With a detector chosen, the task still needs the DINOv3 files that describe boxes.
    install(system, "detector")
    current = system["store"].get_dataset(system["admin"], dataset_id)
    assert system["admin_client"].post(f"/api/hosted/tools/datasets/{dataset_id}/detector",
        json={"model_id": "detector", "expected_revision": current["revision"], "operation_id": op()}).status_code == 200
    refused = start()
    assert refused.status_code == 409 and "DINOv3" in refused.json()["detail"]
    assert mode()["detector"] == {"model_id": "detector", "kind": "yolo"} and not mode()["available"]
    bad = system["admin_client"].post("/api/hosted/tools/heavy", json={"dataset_id": dataset_id, "job": "ingestion", "operation_id": op(),
        "parameters": {"candidate_image_ids": [system["images"][0]["id"]], "object_aware": True, "object_weight": 3}})
    assert bad.status_code == 422 and bad.json()["error"] == "ingestion_object_weight_invalid"


def test_caption_jobs_retry_quality_preserve_evidence_and_never_save_annotations(system):
    install(system)
    install(system, "qwen")
    image = acquire(system, system["images"][0])
    body = {key: value for key, value in request(image).items() if key not in {"operation", "parameters"}}
    body.update(operation_id=op(), caption_request={"user_prompt": "retry-fixture"},
        settings={"attempts": 2, "cooldown_after_crash_seconds": 0, "max_failed_attempt_row_rate": 1})
    url = "/api/hosted/tools/caption-jobs"
    response = system["client"].post(url, json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    result = eventually(lambda: (row if (row := system["client"].get(url + "/" + job_id).json()).get("status") in {"completed", "failed"} else None))
    assert result["status"] == "completed", result
    assert result["result"]["attempts_seen"] == 2
    assert result["result"]["latest_caption"]["caption"] == "A red image."
    assert result["result"]["saved_text_labels"] == 0
    unchanged = system["store"].image(system["alice"], image["id"])
    assert unchanged["current_version"] == image["current_version"]
    with system["store"].read_connection() as con:
        row = con.execute("SELECT attempts_json FROM hosted_caption_jobs WHERE id=?", (job_id,)).fetchone()
        attempts = json.loads(row[0])
    assert attempts[0]["quality_failures"] == ["prompt leak"]
    assert attempts[0]["final_status"] == "failed_attempt" and attempts[1]["final_status"] == "ok"
    from services.hosted.artifacts import ArtifactRef
    for attempt in attempts:
        system["artifacts"].verify(ArtifactRef(**attempt["evidence"]))
    retry = system["client"].post(url, json=body)
    assert retry.status_code == 202 and retry.json()["job_id"] == job_id
    assert retry.json()["result"]["attempts_seen"] == 2
    # Existing completed legacy results remain visible without executing again.
    from services.hosted.caption_jobs import CaptionJobRequest
    jobs = system['controller'].caption_jobs
    captured = CaptionJobRequest(**json.loads(jobs._row(job_id)['request_json']))
    legacy_identity = jobs._validate(system['alice'], captured, include_media=False)
    with system['store'].transaction() as con:
        con.execute('UPDATE hosted_caption_jobs SET runtime_identity=? WHERE id=?', (legacy_identity, job_id))
    assert system['client'].get(url + '/' + job_id).json()['result'] == retry.json()['result']
    assert system["admin_client"].get(url + "/" + job_id).status_code == 404
    mutation = MutationContext(image["id"], image["current_version"], image["generation"], "alice-editor", op())
    system["store"].save(system["alice"], mutation, {"objects": []}, complete=True, negative=True)
    assert system["client"].get(url + "/" + job_id + "/result").status_code == 409


def test_machine_qualified_qa_requires_exact_durable_job_and_survives_edits(system):
    import copy
    from services.hosted.caption_export import _effective_review
    install(system)
    install(system, "qwen")
    image = acquire(system, system["images"][0])
    body = {key: value for key, value in request(image).items() if key not in {"operation", "parameters"}}
    body.update(operation_id=op(), caption_request={}, settings={"instruction_dataset": True, "subcaptions_per_image": 1})
    response = system["client"].post("/api/hosted/tools/caption-jobs", json=body)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    job = eventually(lambda: (value if (value := system["client"].get("/api/hosted/tools/caption-jobs/" + job_id).json()).get("status") in {"completed", "failed"} else None))
    assert job["status"] == "completed", job
    generated = job["result"]["latest_caption"]
    pair = generated["generated_qa_pairs"][0]
    assert pair["metadata"]["machine_validation_content_sha256"]
    annotations = {"objects": [], "alternate_captions": [{"id": "generated-record", "caption": generated["caption"],
        "backend_job_id": job_id, "generated_qa_pairs": copy.deepcopy(generated["generated_qa_pairs"]),
        "caption_quality": generated["caption_quality"], "evidence": job["result"]["evidence"]}]}
    def mutation(value):
        return MutationContext(value["id"], value["current_version"], value["generation"], "alice-editor", op())
    forged = copy.deepcopy(annotations)
    forged["alternate_captions"][0]["generated_qa_pairs"][0]["answer"] = "Forged qualification."
    with pytest.raises(DomainError, match="machine_validation_requires_server_evidence"):
        system["store"].save(system["alice"], mutation(image), forged)
    unknown = copy.deepcopy(annotations)
    unknown["alternate_captions"][0]["backend_job_id"] = "does-not-exist"
    with pytest.raises(DomainError, match="machine_validation_requires_server_evidence"):
        system["store"].save(system["alice"], mutation(image), unknown)
    other = acquire(system, system["images"][1])
    with pytest.raises(DomainError, match="machine_validation_source_changed"):
        system["store"].save(system["alice"], mutation(other), annotations)
    saved = system["store"].save(system["alice"], mutation(image), annotations)
    assert system["store"].image(system["alice"], image["id"])["annotations"]["alternate_captions"][0]["generated_qa_pairs"] == generated["generated_qa_pairs"]
    # A later correction keeps original evidence, while losing qualification
    # for the changed answer. It does not trap the annotator in a failed save.
    edited = copy.deepcopy(annotations)
    edited["alternate_captions"][0]["generated_qa_pairs"][0]["answer"] = "Blue."
    system["store"].save(system["alice"], mutation(saved), edited)
    current_pair = system["store"].image(system["alice"], image["id"])["annotations"]["alternate_captions"][0]["generated_qa_pairs"][0]
    assert current_pair["metadata"] == pair["metadata"]
    assert _effective_review(current_pair, "generated_qa")["validation_status"] != "machine_validated"


def test_caption_job_cancel_resume_and_health_gate_are_durable(system):
    install(system)
    install(system, "qwen")
    image = acquire(system, system["images"][0])
    body = {key: value for key, value in request(image).items() if key not in {"operation", "parameters"}}
    body.update(operation_id=op(), caption_request={"user_prompt": "hold-caption-job"}, settings={"attempts": 1})
    url = "/api/hosted/tools/caption-jobs"
    response = system["client"].post(url, json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    eventually(lambda: (system["gate"] / "hold-caption-job.started").exists())
    cancelled = system["client"].post(url + "/" + job_id + "/cancel", json={"operation_id": op()})
    assert cancelled.status_code == 200, cancelled.text
    eventually(lambda: system["client"].get(url + "/" + job_id).json()["status"] == "cancelled")
    (system["gate"] / "hold-caption-job.release").touch()
    body["operation_id"] = op()
    resumed = system["client"].post(url + "/" + job_id + "/resume", json=body)
    assert resumed.status_code == 202, resumed.text
    eventually(lambda: system["client"].get(url + "/" + job_id).json()["status"] == "completed")
    assert system["client"].post(url + "/" + job_id + "/resume", json=body).json()["status"] == "completed"
    body.update(operation_id=op(), caption_request={"user_prompt": "recovery-fixture"})
    gated = system["client"].post(url, json=body)
    assert gated.status_code == 202, gated.text
    gated_id = gated.json()["job_id"]
    failed = eventually(lambda: (value if (value := system["client"].get(url + "/" + gated_id).json()).get("status") == "failed" else None))
    assert failed["error"] == "caption_health_gate_failed"
    assert failed["result"]["latest_caption"]["caption"] == "A red image."
    assert failed["result"]["health"]["violations"][0]["rate"] == "recovery_event_case_rate"


def test_edr_package_is_portable_pinned_and_shares_one_stable_dataset_queue(system):
    install(system, "detector")
    controller = system["controller"]
    source = Path(system["configuration"]["models"]["detector"]["checkpoint"]).parent / "edr"
    source.mkdir()
    recipe = source / "recipe.json"
    recipe.write_text('{"fixture":"package transport only; no ensemble loaded"}')
    controller.configuration["models"]["edr"] = {"kind": "edr", "model_path": str(source),
        "files": {"recipe.json": hashlib.sha256(recipe.read_bytes()).hexdigest()},
        "recipe_file": "recipe.json", "labels": ["vehicle"], "components": {"yolo": "detector"}}
    install(system, "edr")
    dataset_id = system["dataset"]["id"]
    for kind, model in (("detector", "detector"), ("edr", "edr")):
        dataset = system["store"].get_dataset(system["admin"], dataset_id)
        selected = system["admin_client"].post(f"/api/hosted/tools/datasets/{dataset_id}/{kind}",
            json={"model_id": model, "expected_revision": dataset["revision"], "operation_id": op()})
        assert selected.status_code == 200, selected.text
    direct, owner = controller._spec(system["alice"], dataset_id, "detect_full")
    ensemble, second_owner = controller._spec(system["alice"], dataset_id, "edr_prepass")
    assert owner == second_owner == "dataset" and direct.identity == ensemble.identity
    package = ensemble.config["edr"]["model"]
    assert package["component_models"]["yolo"]["checkpoint_sha256"] == controller.registry.definition("detector")["checkpoint_sha256"]
    with system["store"].read_connection() as con:
        definition = json.loads(con.execute("SELECT definition_json FROM hosted_tool_models WHERE model_id='edr'").fetchone()[0])
        registered = {row[0] for row in con.execute("SELECT sha256 FROM hosted_artifact_references WHERE kind='tool_model' AND owner_id='edr'")}
    assert "model_path" not in definition
    assert {definition["checkpoint_sha256"], *definition["files"].values()} <= registered
    # A changed component is never silently substituted into an installed
    # ensemble, even if its user-facing model ID remains the same.
    replacement = controller.model_root / "replacement.pt"
    replacement.write_bytes(b"new fixture detector version")
    controller.registry.register("detector", {"kind": "yolo", "checkpoint": str(replacement), "labels": ["vehicle"]})
    with pytest.raises(DomainError, match="tool_model_selection_changed|tool_edr_component_changed"):
        controller._spec(system["alice"], dataset_id, "edr_prepass")


def test_caption_restart_stops_the_job_until_a_person_resumes_it(system, monkeypatch):
    from services.hosted.caption_jobs import CaptionJobRequest
    from services.hosted.tool_api import ToolController
    install(system)
    install(system, "qwen")
    image = acquire(system, system["images"][0])
    body = {key: value for key, value in request(image).items() if key not in {"operation", "parameters"}}
    body.update(operation_id=op(), caption_request={"user_prompt": "hold-caption-restart"},
        settings={"attempts": 1, "max_auto_resumes": 1, "max_failed_attempt_row_rate": 1})
    response = system["client"].post("/api/hosted/tools/caption-jobs", json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    eventually(lambda: (system["gate"] / "hold-caption-restart.started").exists())
    system["controller"].close()
    with system["store"].transaction() as con:
        con.execute("UPDATE hosted_editor_leases SET expires_at=0 WHERE image_id=?", (image["id"],))
    restarted = ToolController(system["store"], system["auth"], system["artifacts"], system["root"], configuration=system["configuration"])
    original = restarted._spec
    def fixture_spec(actor, dataset_id, operation):
        spec, owner = original(actor, dataset_id, operation)
        config = json.loads(json.dumps(dict(spec.config), default=lambda value: dict(value) if hasattr(value, "items") else list(value)))
        return AdapterSpec("test_hosted_tools_api:FixtureTools", {**config, "fixture_gate_root": str(system["gate"])}, "cpu"), owner
    monkeypatch.setattr(restarted, "_spec", fixture_spec)
    try:
        state = restarted.caption_jobs.status(system["alice"], job_id)
        assert state["status"] == "interrupted" and state["auto_resume_count"] == 0
        assert state["message"].startswith("The server restarted.")
        (system["gate"] / "hold-caption-restart.release").touch()
        fresh = system["store"].acquire_editor(system["alice"], image["id"], "alice-new-editor",
            expected_version=image["current_version"], generation=image["generation"])
        resumed = restarted.caption_jobs.resume_waiting(system["alice"], image["id"], "alice-new-editor",
            previous_generation=image["generation"], generation=fresh["generation"], expected_version=fresh["current_version"])
        assert resumed == []
        assert restarted.caption_jobs.status(system["alice"], job_id)["status"] == "interrupted"
        restarted.caption_jobs.resume(system["alice"], job_id, CaptionJobRequest(**{**body, "operation_id": op(),
            "editor_id": "alice-new-editor", "generation": fresh["generation"]}))
        done = eventually(lambda: (value if (value := restarted.caption_jobs.status(system["alice"], job_id))["status"] in {"completed", "failed"} else None))
        assert done["status"] == "completed", done
        assert done["auto_resume_count"] == 0 and done["context"]["generation"] == fresh["generation"]
        assert done["result"]["attempts_seen"] == 2
        assert system["store"].image(system["alice"], image["id"])["current_version"] == image["current_version"]
    finally:
        restarted.close()


def test_caption_batch_uses_frozen_confirmed_members_and_real_health_gates(system, monkeypatch):
    install(system, "qwen")
    store, admin, client = system["store"], system["admin"], system["admin_client"]
    # Incoming and assigned records remain outside the approved snapshot.
    content = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(content, format="PNG")
    ref = system["artifacts"].put_bytes(content.getvalue())
    image = store.import_image(admin, system["dataset"]["id"], ref.sha256, "confirmed.png", {}, op(), width=40, height=30, size_bytes=ref.size_bytes)
    image = store.acquire_editor(admin, image["id"], "admin-editor")
    image = store.save(admin, MutationContext(image["id"], image["current_version"], image["generation"], "admin-editor", op()), {"objects": []}, complete=True, negative=True)
    image = store.approve(admin, MutationContext(image["id"], image["current_version"], image["generation"], "admin-editor", op()))
    snapshot = store.create_snapshot(admin, image["dataset_id"], op(), "Caption fixture")
    batches = system["controller"].caption_batches
    original = batches._spec
    def fixture_spec(actor, qwen, directory):
        spec = original(actor, qwen, directory)
        return AdapterSpec("test_hosted_tools_api:FixtureCaptionBatch", spec.config, "cpu")
    monkeypatch.setattr(batches, "_spec", fixture_spec)
    body = {"dataset_id": image["dataset_id"], "snapshot_id": snapshot["snapshot_id"], "operation_id": op(),
            "sample_size": 0, "settings": {"attempts": 1}, "pilot": {"min_cases": 1, "deterministic_recovery_confidence": 0}}
    url = "/api/hosted/tools/caption-batches"
    assert system["client"].post(url, json=body).status_code == 403
    response = client.post(url, json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    done = eventually(lambda: (value if (value := client.get(url + "/" + job_id).json()).get("status") in {"completed", "failed"} else None))
    assert done["status"] == "completed", done
    assert done["result"]["certification"]["status"] == "certified", done
    assert done["result"]["total_cases"] == 1 and done["result"]["saved_text_labels"] == 0
    captions = client.get(url + "/" + job_id + "/captions").json()
    assert [row["image_id"] for row in captions["captions"]] == [image["id"]]
    assert captions["captions"][0]["caption"] == "A red square on a plain surface."
    assert store.image(admin, image["id"])["current_version"] == image["current_version"]
    assert client.post(url, json=body).json()["job_id"] == job_id
    # Native Wilson gate remains strict; finite zero-event samples cannot
    # certify an exact zero true recovery rate with positive confidence.
    body["operation_id"] = op()
    body["pilot"]["deterministic_recovery_confidence"] = .95
    again = client.post(url, json=body)
    assert again.status_code == 202, again.text
    second = eventually(lambda: (value if (value := client.get(url + "/" + again.json()["job_id"]).json()).get("status") in {"completed", "failed"} else None))
    assert second["status"] == "completed", second
    assert second["result"]["certification"]["status"] == "not_certified"
    body.update(operation_id=op(), certified_pilot_id=again.json()["job_id"], pilot=None)
    assert client.post(url, json=body).status_code == 409
    proposal_url = url + "/" + job_id + "/images/" + image["id"]
    proposal = client.get(proposal_url + "/proposal").json()
    current = store.acquire_editor(admin, image["id"], "admin-caption-review", expected_version=image["current_version"], generation=image["generation"])
    apply_body = {"expected_version": current["current_version"], "generation": current["generation"],
        "editor_id": "admin-caption-review", "operation_id": op(), "proposal_sha256": proposal["proposal_sha256"]}
    applied = client.post(proposal_url + "/apply", json=apply_body)
    assert applied.status_code == 200, applied.text
    annotations = store.image(admin, image["id"])["annotations"]
    assert annotations["caption"] == proposal["caption"] and annotations["objects"] == []
    assert annotations["alternate_captions"][-1]["evidence_sha256"] == proposal["proposal_sha256"]
    assert annotations["alternate_captions"][-1]["caption_quality"] == proposal["quality"]
    assert annotations["alternate_captions"][-1]["provider"] == "local_qwen"
    assert client.post(proposal_url + "/apply", json=apply_body).json() == applied.json()
    apply_body["operation_id"] = op()
    assert client.post(proposal_url + "/apply", json=apply_body).status_code == 409


def test_caption_batch_restart_reuses_retained_success_without_generating_it_again(system, monkeypatch):
    from services.hosted.caption_batch import CaptionBatchRequest
    from services.hosted.tool_api import ToolController
    store, admin = system["store"], system["admin"]
    install(system, "qwen")
    for color in ("blue", "yellow"):
        stream = io.BytesIO()
        Image.new("RGB", (20, 20), color).save(stream, format="PNG")
        ref = system["artifacts"].put_bytes(stream.getvalue())
        image = store.import_image(admin, system["dataset"]["id"], ref.sha256, color + ".png", {}, op(), width=20, height=20, size_bytes=ref.size_bytes)
        image = store.acquire_editor(admin, image["id"], "admin-editor")
        image = store.save(admin, MutationContext(image["id"], image["current_version"], image["generation"], "admin-editor", op()), {"objects": []}, complete=True, negative=True)
        store.approve(admin, MutationContext(image["id"], image["current_version"], image["generation"], "admin-editor", op()))
    snapshot = store.create_snapshot(admin, system["dataset"]["id"], op(), "Recovery fixture")
    images = store.get_snapshot(admin, snapshot["snapshot_id"])["manifest"]["images"]
    first, second = [image["id"] for image in images]
    def bind(controller):
        original = controller.caption_batches._spec
        def spec(actor, qwen, directory):
            value = original(actor, qwen, directory)
            return AdapterSpec("test_hosted_tools_api:FixtureCaptionBatch", {**dict(value.config),
                "fixture_gate": str(system["gate"]), "fixture_hold_image": second}, "cpu")
        monkeypatch.setattr(controller.caption_batches, "_spec", spec)
    bind(system["controller"])
    body = CaptionBatchRequest(dataset_id=system["dataset"]["id"], snapshot_id=snapshot["snapshot_id"], operation_id=op(), sample_size=0,
        settings={"attempts": 2, "max_auto_resumes": 1, "max_failed_attempt_row_rate": 1}, pilot=None)
    job = system["controller"].caption_batches.start(admin, body)
    eventually(lambda: (system["gate"] / "batch-held").exists())
    eventually(lambda: len(system["controller"].caption_batches._attempts(job["job_id"])) == 1)
    system["controller"].close()
    (system["gate"] / "batch-release").touch()
    restarted = ToolController(store, system["auth"], system["artifacts"], system["root"], configuration=system["configuration"])
    bind(restarted)
    try:
        state = restarted.caption_batches.status(admin, job["job_id"])
        assert state["status"] == "interrupted" and state["result"]["processed"] >= 1
        assert not restarted.caption_batches.threads
        resume_id = op()
        restarted.caption_batches.resume(admin, job["job_id"], resume_id)
        finished = eventually(lambda: (value if (value := restarted.caption_batches.status(admin, job["job_id"]))["status"] in {"completed", "failed"} else None))
        assert finished["status"] == "completed", finished
        assert finished["auto_resume_count"] == 0
        assert finished["result"]["attempts_seen"] == 3
        assert (system["gate"] / (first + ".calls")).read_text().count("called") == 1
        assert (system["gate"] / (second + ".calls")).read_text().count("called") == 2
        # The job is marked finished just before its working folder is removed.
        eventually(lambda: not (restarted.caption_batches.root / job["job_id"]).exists())
        # Retrying the committed resume must resolve its receipt even if the
        # configured model subsequently changes; it must not execute again.
        def changed_configuration(*_):
            raise DomainError("caption_batch_configuration_changed", 409)
        monkeypatch.setattr(restarted.caption_batches, "_validate", changed_configuration)
        replay = restarted.caption_batches.resume(admin, job["job_id"], resume_id)
        assert replay["status"] == "completed" and replay["auto_resume_count"] == 0
    finally:
        restarted.close()


def _native_statistics(system):
    """Real CPU native analysis, with no model loading or provider calls."""
    from services.hosted.tool_api import HeavyRequest, NATIVE_ANALYSIS_FACTORY
    image = acquire(system, system['images'][0])
    def context(row, editor='alice-editor'):
        return MutationContext(row['id'], row['current_version'], row['generation'], editor, op())
    image = system['store'].save(system['alice'], context(image), {'objects': []}, complete=True, negative=True)
    image = system['store'].submit(system['alice'], context(image))
    image = system['store'].acquire_editor(system['admin'], image['id'], 'admin-editor', expected_version=image['current_version'], generation=image['generation'])
    system['store'].approve(system['admin'], context(image, 'admin-editor'))
    ctl = system['controller']
    ctl.configuration['heavy_jobs']['statistics'] = {'factory': NATIVE_ANALYSIS_FACTORY,
        'config': {'native_root': str((system['root'] / 'native').resolve())}, 'device': 'cpu',
        'operation': 'statistics', 'allowed_parameters': [], 'timeout': 30}
    return HeavyRequest(dataset_id=system['dataset']['id'], job='statistics', operation_id=op())


@pytest.mark.parametrize('change', ['logout', 'expiry', 'disable_reenable', 'demote_repromote', 'reset', 'cancel', 'noop'])
def test_native_publication_uses_durable_job_authority(system, monkeypatch, change):
    """Publication boundary races use job epoch; reads still need a live login."""
    import threading
    ctl, auth, store, admin = (system[key] for key in ('controller', 'auth', 'store', 'admin'))
    body = _native_statistics(system)
    second = auth.create_user(admin, 'second-admin', 'admin')
    auth.redeem(second['invite_token'], PASSWORD)
    second_actor = auth.authenticate(auth.login('second-admin', PASSWORD, 'fixture').token)
    entered, release = threading.Event(), threading.Event()
    publish = ctl.analysis.publish_heavy_result
    def held(*args, **kwargs):
        entered.set()
        assert release.wait(12)
        return publish(*args, **kwargs)
    monkeypatch.setattr(ctl.analysis, 'publish_heavy_result', held)
    accepted = ctl.heavy(admin, body)
    rid, jid = accepted['id'], accepted['analysis_job_id']
    assert entered.wait(12)
    if change == 'logout':
        auth.logout(system['admin_client'].headers['authorization'])
    elif change == 'expiry':
        with store.transaction() as con:
            con.execute('UPDATE hosted_sessions SET expires_at=0 WHERE user_id=?', (admin.user_id,))
    elif change == 'disable_reenable':
        auth.set_user(second_actor, admin.user_id, disabled=True, role='admin')
        auth.set_user(second_actor, admin.user_id, disabled=False, role='admin')
    elif change == 'demote_repromote':
        auth.set_user(second_actor, admin.user_id, disabled=False, role='annotator')
        auth.set_user(second_actor, admin.user_id, disabled=False, role='admin')
    elif change == 'reset':
        link = auth.reset_link(second_actor, admin.user_id)
        auth.redeem(link['reset_token'], PASSWORD)
    elif change == 'cancel':
        assert ctl.cancel(admin, rid)['state'] == 'cancelled'
    elif change == 'noop':
        auth.set_user(second_actor, admin.user_id, disabled=False, role='admin')
    release.set()
    eventually(lambda: rid not in ctl._publishing)
    binding = eventually(lambda: row if (row := ctl._analysis_binding(rid))['state'] in {'complete', 'failed', 'cancelled'} else None)
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    canonical = ctl.analysis.status(fresh, jid)
    if change in {'logout', 'expiry', 'noop'}:
        assert binding['state'] == canonical['state'] == 'complete'
        assert ctl.result(fresh, rid)['result']['state'] == 'complete'
        assert ctl.heavy(fresh, body)['id'] == rid
    else:
        expected = 'cancelled' if change == 'cancel' else 'failed'
        assert binding['state'] == canonical['state'] == expected
        assert canonical['error'] == ('request_cancelled' if change == 'cancel' else 'heavy_job_authority_revoked')
        with pytest.raises(DomainError, match='analysis_result_unavailable'):
            ctl.result(fresh, rid)
    with pytest.raises(Exception):
        ctl.result(second_actor, rid)


@pytest.mark.parametrize('retained,legacy', [(True, False), (False, False), (False, True), (False, 'failed')])
def test_native_restart_retained_output_or_interrupts_without_recompute(system, monkeypatch, retained, legacy):
    from services.hosted.tool_api import ToolController
    ctl, auth, store, admin = (system[key] for key in ('controller', 'auth', 'store', 'admin'))
    body = _native_statistics(system)
    monkeypatch.setattr(ctl, '_start_publication', lambda request_id: None)
    accepted = ctl.heavy(admin, body)
    rid, jid = accepted['id'], accepted['analysis_job_id']
    runtime = ctl._ensure_runtime()
    assert runtime.wait(rid, actor_id=admin.user_id, timeout=12)['state'] == 'completed'
    output = runtime.result(rid, actor_id=admin.user_id)['result']
    with store.transaction() as con:
        if retained:
            con.execute("UPDATE hosted_tool_analysis SET state='publishing',output_json=? WHERE request_id=?", (json.dumps(output), rid))
        if legacy:
            con.execute('DELETE FROM hosted_heavy_grants WHERE request_id=?', (rid,))
            if legacy == 'failed':
                con.execute("UPDATE hosted_tool_analysis SET state='failed',error='login_required' WHERE request_id=?", (rid,))
    auth.logout(system['admin_client'].headers['authorization'])
    ctl.close()
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    restarted = ToolController(store, auth, system['artifacts'], system['root'], configuration=ctl.configuration)
    try:
        restarted._ensure_runtime()
        binding = eventually(lambda: row if (row := restarted._analysis_binding(rid))['state'] in {'complete', 'failed', 'interrupted'} else None)
        assert binding['state'] == ('complete' if retained else 'interrupted')
        assert restarted.analysis.status(fresh, jid)['state'] == binding['state']
        assert restarted.heavy(fresh, body)['id'] == rid
        if retained:
            assert restarted.result(fresh, rid)['result']['state'] == 'complete'
    finally:
        restarted.close()


def test_heavy_context_scope_and_account_epoch_fence_dispatch(system):
    from dataclasses import replace
    from services.hosted.runtime import RequestContext
    from services.hosted.tool_api import HeavyRequest
    ctl, admin = system['controller'], system['admin']
    body = HeavyRequest(dataset_id=system['dataset']['id'], job='fixture', operation_id=op(), parameters={'uuid': 'hold-scope'})
    accepted = ctl.heavy(admin, body)
    eventually(lambda: (system['gate'] / 'hold-scope.started').exists())
    with system['store'].read_connection() as con:
        grant = ctl.job_authority.row(con, accepted['id'])
    context = RequestContext(**json.loads(grant['context_json']))
    for wrong in (replace(context, dataset_id='other'), replace(context, operation='statistics'),
                  replace(context, model_config={}), replace(context, background_job_id='other')):
        with pytest.raises(DomainError, match='heavy_job_scope_invalid'):
            ctl.authorize(wrong, 'heavy_result')
    system['auth'].logout(system['admin_client'].headers['authorization'])
    assert ctl.authorize(context, 'heavy_result') is True
    from services.hosted.runtime import RuntimeRejected
    with pytest.raises(RuntimeRejected, match='heavy_job_scope_invalid'):
        ctl._ensure_runtime().begin_heavy(context, AdapterSpec('test_hosted_tools_api:FixtureTools', dict(context.model_config), 'changed-device'), context.operation, {}, request_id=accepted['id'])
    (system['gate'] / 'hold-scope.release').touch()
    eventually(lambda: ctl._ensure_runtime().request_status(accepted['id'], actor_id=admin.user_id)['state'] == 'completed')
    fresh = system['auth'].authenticate(system['auth'].login('admin', PASSWORD, 'fixture').token)
    assert ctl.result(fresh, accepted['id'])['result']['images'] == []


def test_native_exact_committed_receipt_repairs_legacy_failed_binding(system):
    from services.hosted.tool_api import ToolController
    ctl, auth, store, admin = (system[key] for key in ('controller', 'auth', 'store', 'admin'))
    body = _native_statistics(system)
    accepted = ctl.heavy(admin, body)
    rid, jid = accepted['id'], accepted['analysis_job_id']
    eventually(lambda: ctl._analysis_binding(rid)['state'] == 'complete')
    original = ctl.result(admin, rid)
    # Emulate a pre-fix crash after canonical publication and before binding commit.
    with store.transaction() as con:
        con.execute("UPDATE hosted_tool_analysis SET state='failed',publication_json=NULL,error='login_required' WHERE request_id=?", (rid,))
        con.execute('DELETE FROM hosted_heavy_grants WHERE request_id=?', (rid,))
    auth.logout(system['admin_client'].headers['authorization'])
    ctl.close()
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    restarted = ToolController(store, auth, system['artifacts'], system['root'], configuration=ctl.configuration)
    try:
        assert restarted.result(fresh, rid) == original
        assert restarted.analysis.status(fresh, jid)['state'] == 'complete'
        assert restarted.heavy(fresh, body)['state'] == 'completed'
    finally:
        restarted.close()


@pytest.mark.parametrize('completed', [False, True])
def test_restore_invalidates_unfinished_heavy_grants_and_keeps_completed_history(system, monkeypatch, completed):
    from services.hosted.job_authority import invalidate_restored_jobs
    from services.hosted.runtime import RequestContext
    ctl, auth, store, admin = (system[key] for key in ('controller', 'auth', 'store', 'admin'))
    body = _native_statistics(system)
    if not completed:
        monkeypatch.setattr(ctl, '_start_publication', lambda request_id: None)
    accepted = ctl.heavy(admin, body)
    rid, jid = accepted['id'], accepted['analysis_job_id']
    if completed:
        eventually(lambda: ctl._analysis_binding(rid)['state'] == 'complete')
    else:
        assert ctl._ensure_runtime().wait(rid, actor_id=admin.user_id, timeout=12)['state'] == 'completed'
    with store.transaction() as con:
        context = RequestContext(**json.loads(ctl.job_authority.row(con, rid)['context_json']))
        auth.invalidate_restored_sessions(con)
        invalidate_restored_jobs(con)
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    if completed:
        assert ctl.result(fresh, rid)['result']['state'] == 'complete'
    else:
        with pytest.raises(DomainError, match='installation_restored'):
            ctl.authorize(context, 'heavy_result')
        assert ctl.status(fresh, rid)['state'] == ctl.analysis.status(fresh, jid)['state'] == 'interrupted'
        assert ctl.analysis.status(fresh, jid)['error'] == 'installation_restored'


def test_completed_generic_heavy_result_uses_current_admin_login(system):
    from services.hosted.tool_api import HeavyRequest
    ctl, auth, admin = system['controller'], system['auth'], system['admin']
    accepted = ctl.heavy(admin, HeavyRequest(dataset_id=system['dataset']['id'], job='fixture', operation_id=op()))
    eventually(lambda: ctl.status(admin, accepted['id'])['state'] == 'completed')
    expected = ctl.result(admin, accepted['id'])
    second = auth.create_user(admin, 'account-manager', 'admin')
    auth.redeem(second['invite_token'], PASSWORD)
    manager = auth.authenticate(auth.login('account-manager', PASSWORD, 'fixture').token)
    auth.set_user(manager, admin.user_id, disabled=False, role='annotator')
    demoted = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    with pytest.raises(DomainError):
        ctl.result(demoted, accepted['id'])
    auth.set_user(manager, admin.user_id, disabled=False, role='admin')
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    assert ctl.result(fresh, accepted['id']) == expected

    # A separate unfinished job is still revoked and its blocked worker stopped.
    held = ctl.heavy(fresh, HeavyRequest(dataset_id=system['dataset']['id'], job='fixture', operation_id=op(), parameters={'uuid': 'hold-revoked-worker'}))
    eventually(lambda: (system['gate'] / 'hold-revoked-worker.started').exists())
    auth.set_user(manager, admin.user_id, disabled=True, role='admin')
    auth.set_user(manager, admin.user_id, disabled=False, role='admin')
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    eventually(lambda: ctl.status(fresh, held['id'])['state'] == 'failed' and ctl._ensure_runtime().snapshot()['phase'] == 'available')
    assert ctl._ensure_runtime().request_status(held['id'], actor_id=admin.user_id)['state'] == 'cancelled'
    assert ctl.result(fresh, accepted['id']) == expected


@pytest.mark.parametrize('failure', ['logout', 'dispatch_failure', 'binding_failure', 'restart_before_dispatch'])
def test_native_capture_grant_and_binding_commit_as_one_admission(system, monkeypatch, failure):
    from services.hosted.runtime import RuntimeRejected
    from services.hosted.tool_api import ToolController
    ctl, auth, store, admin = (system[key] for key in ('controller', 'auth', 'store', 'admin'))
    body = _native_statistics(system)
    capture = ctl.analysis.capture
    def after_capture(*args, **kwargs):
        result = capture(*args, **kwargs)
        if failure == 'logout':
            auth.logout(system['admin_client'].headers['authorization'])
        return result
    monkeypatch.setattr(ctl.analysis, 'capture', after_capture)
    if failure in {'dispatch_failure', 'restart_before_dispatch'}:
        def rejected(*args, **kwargs):
            if failure == 'restart_before_dispatch':
                raise SystemExit('fixture process exit before dispatch')
            raise RuntimeRejected('fixture_dispatch_failed')
        monkeypatch.setattr(ctl._ensure_runtime(), 'begin_heavy', rejected)
    if failure == 'binding_failure':
        mint = ctl.job_authority.mint
        def failed_binding(*args, **kwargs):
            mint(*args, **kwargs)
            raise OSError('fixture grant binding failure')
        monkeypatch.setattr(ctl.job_authority, 'mint', failed_binding)
    if failure == 'logout':
        accepted = ctl.heavy(admin, body)
        eventually(lambda: ctl._analysis_binding(accepted['id'])['state'] == 'complete')
    else:
        with pytest.raises((RuntimeRejected, OSError, SystemExit)):
            ctl.heavy(admin, body)
    with store.read_connection() as con:
        jobs = [dict(row) for row in con.execute('SELECT id,state FROM hosted_analysis_jobs')]
        bindings = [dict(row) for row in con.execute('SELECT request_id,job_id,state FROM hosted_tool_analysis')]
        grants = [dict(row) for row in con.execute('SELECT request_id,state FROM hosted_heavy_grants')]
    if failure == 'binding_failure':
        assert jobs == bindings == grants == []
    elif failure == 'restart_before_dispatch':
        assert len(jobs) == len(bindings) == len(grants) == 1
        assert jobs[0]['state'] == 'captured' and bindings[0]['state'] == 'pending' and grants[0]['state'] == 'active'
    else:
        expected = 'complete' if failure == 'logout' else 'failed'
        assert len(jobs) == len(bindings) == len(grants) == 1
        assert jobs[0]['state'] == bindings[0]['state'] == grants[0]['state'] == expected
    ctl.close()
    fresh = auth.authenticate(auth.login('admin', PASSWORD, 'fixture').token)
    restarted = ToolController(store, auth, system['artifacts'], system['root'], configuration=ctl.configuration)
    try:
        replay = restarted.heavy(fresh, body)
        if failure == 'restart_before_dispatch':
            replay = eventually(lambda: result if (result := restarted.status(fresh, replay['id']))['state'] == 'interrupted' else None)
        assert replay['state'] == {'logout': 'completed', 'dispatch_failure': 'failed', 'binding_failure': 'unavailable', 'restart_before_dispatch': 'interrupted'}[failure]
        with store.read_connection() as con:
            assert not con.execute("SELECT 1 FROM hosted_analysis_jobs WHERE state='captured'").fetchone()
    finally:
        restarted.close()


def test_qwen_preview_controller_payload_runs_actual_adapter_and_pipeline(system, monkeypatch):
    from test_hosted_paid_batches import _oriented_batch_image
    install(system); install(system, 'qwen')
    image, original, view = _oriented_batch_image(system, 'JPEG')
    ctl = system['controller']
    configured = ctl._spec
    def actual_preview_spec(*args):
        spec, owner = configured(*args)
        return AdapterSpec('test_hosted_tools_api:PreviewUserTools', spec.config, spec.device), owner
    monkeypatch.setattr(ctl, '_spec', actual_preview_spec)
    body = request(image, 'qwen_caption_preview')
    body['parameters'] = {'user_prompt': 'Describe the encoded image.'}
    response = system['client'].post('/api/hosted/tools/request', json=body)
    assert response.status_code == 202, response.text
    status, result = finish(system['client'], response.json()['id'])
    assert status['state'] == 'completed', status
    assert result.status_code == 200, result.text
    output = result.json()['result']
    assert output['meta']['image_width'] == 64 and output['meta']['image_height'] == 48
    assert output['hosted_evidence']['models'] == []
    assert 'Describe the encoded image.' in output['full_text']
    assert view['source_sha256'] not in result.text and view['sha256'] not in result.text
    for operation in ('qwen_infer', 'qwen_caption', 'qwen_caption_preview'):
        body['operation'] = operation
        body['parameters'] = {'source_media_hash': 'a' * 64}
        denied = system['client'].post('/api/hosted/tools/request', json=body)
        assert denied.status_code == 422 and denied.json()['error'] == 'tool_parameter_not_allowed'


@pytest.mark.parametrize('legacy_input', ['compatible', 'unsafe', 'missing_policy', 'missing_capture'])
def test_caption_batch_legacy_media_resume_preserves_exact_capture(system, monkeypatch, legacy_input):
    from services.hosted.caption_batch import CaptionBatchRequest
    from services.hosted.media import LEGACY_MEDIA_VIEW_POLICY
    store, admin, controller = system['store'], system['admin'], system['controller']
    install(system, 'qwen')
    stream = io.BytesIO()
    Image.new('RGBA' if legacy_input == 'unsafe' else 'RGB', (20, 20), (255, 0, 0, 0) if legacy_input == 'unsafe' else 'red').save(stream, format='PNG')
    source = system['artifacts'].put_bytes(stream.getvalue())
    image = store.import_image(admin, system['dataset']['id'], source.sha256, 'legacy.png', {}, op(), width=20, height=20, size_bytes=source.size_bytes)
    image = store.acquire_editor(admin, image['id'], 'admin-editor')
    image = store.save(admin, MutationContext(image['id'], image['current_version'], image['generation'], 'admin-editor', op()), {'objects': []}, complete=True, negative=True)
    store.approve(admin, MutationContext(image['id'], image['current_version'], image['generation'], 'admin-editor', op()))
    snapshot = store.create_snapshot(admin, system['dataset']['id'], op())
    batches = controller.caption_batches
    monkeypatch.setattr(batches, '_launch', lambda _: None)
    body = CaptionBatchRequest(dataset_id=system['dataset']['id'], snapshot_id=snapshot['snapshot_id'], operation_id=op(), sample_size=0, pilot=None)
    job = batches.start(admin, body)
    row = batches._row(admin, job['job_id']); captured_body = CaptionBatchRequest(**json.loads(row['request_json']))
    manifest, _, legacy_identity = batches._validate(admin, captured_body, include_media=False)
    directory = batches.root / job['job_id']; directory.mkdir()
    view = {'policy': LEGACY_MEDIA_VIEW_POLICY, 'coordinate_space': 'encoded', 'source_sha256': source.sha256,
        'source_size_bytes': source.size_bytes, 'source_format': 'PNG', 'orientation': 1, 'frame_index': 0, 'frame_count': 1,
        'sha256': source.sha256, 'size_bytes': source.size_bytes, 'width': 20, 'height': 20, 'content_type': 'image/png', 'suffix': '.png'}
    controller.media._retain(stream.getvalue(), view)
    system['artifacts'].pin(source, directory)
    content = {**manifest, 'snapshot_id': snapshot['snapshot_id']}
    content['images'][0].update(media_path=str(directory / source.sha256))
    if legacy_input != 'missing_policy':
        content['images'][0]['working_media'] = view
    path = directory / 'canonical-snapshot.json'
    before = json.dumps(content)
    if legacy_input != 'missing_capture':
        path.write_text(before)
    with store.transaction() as con:
        con.execute("UPDATE hosted_caption_batches SET identity=?,state='interrupted' WHERE id=?", (legacy_identity, job['job_id']))
    if legacy_input == 'compatible':
        assert batches.resume(admin, job['job_id'], op())['status'] == 'queued'
        admitted = batches._execution_input(admin, captured_body, batches._row(admin, job['job_id']))
        assert admitted[2] == legacy_identity and admitted[3]['images'][0]['working_media'] == view
    else:
        with pytest.raises(DomainError, match='media_policy_upgrade_required'):
            batches.resume(admin, job['job_id'], op())
    if path.exists():
        assert path.read_text() == before
