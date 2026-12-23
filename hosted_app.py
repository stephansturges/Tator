"""Lightweight hosted control process. No import of the legacy model runtime.

Run ``uvicorn hosted_app:create_app --factory --host 127.0.0.1`` with
TATOR_HOSTED_STATE_DIR and TATOR_HOSTED_ORIGIN configured. Development callers
must explicitly construct a test app; production never disables authentication.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
import fcntl
from html import escape
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.exceptions import RequestValidationError
from PIL import Image
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool

from services.hosted.artifacts import ArtifactError, ArtifactStore
from services.hosted.auth import AuthService
from services.hosted.errors import DomainError
from services.hosted import gpu_health
from services.hosted.maintenance import Maintenance
from services.hosted.store import HostedStore
from services.hosted.operations_api import install_operations_api
from services.hosted.http_boundary import BodyLimitMiddleware, JsonGzipMiddleware
from services.hosted.tool_api import install_tool_api
from services.hosted.provider_api import install_provider_api
from services.hosted.analysis_api import install_analysis_api
from services.hosted.jackpot import JackpotService
from services.hosted.job_notices import install_job_notices
from services.hosted.tranches_api import install_tranches_api
from services.hosted.workbench_bridge import WorkbenchBridge
from services.hosted.workbench import PREFIX as WORKBENCH_PREFIX, UPLOAD_LIMIT as WORKBENCH_UPLOAD_LIMIT, install_workbench, workbench_url
from services.hosted.types import Actor, MutationContext
from services.hosted.preconditions import ImagePrecondition, precondition_payload
from services.hosted.media import HostedMedia, inspect_media
from services.hosted.migration import import_reports, warm_import_reports
from services.hosted.thumbnails import DEFAULT_THUMBNAIL_SIZE, THUMBNAIL_SIZES, Thumbnails
from services.hosted.static_assets import PublicStaticAssets
from services.hosted.release import read_release, stamp_page

WEB_ROOT = Path(__file__).resolve().parent / "ybat-master"
server_log = logging.getLogger("tator.hosted")
COOKIE = "tator_session"
RELEASE = read_release()


def public_identity(identity: Actor) -> dict:
    return {"user_id": identity.user_id, "username": identity.username, "role": identity.role}


class Credentials(BaseModel):
    username: str = Field(max_length=128)
    password: str = Field(max_length=1024)


class Redeem(BaseModel):
    token: str = Field(min_length=20, max_length=200)
    password: str = Field(min_length=12, max_length=1024)


class NewUser(BaseModel):
    username: str
    role: str = "annotator"
    display_name: str | None = Field(default=None, max_length=200)
    password: str | None = Field(default=None, max_length=1024)


class UserProfile(BaseModel):
    display_name: str | None = Field(default=None, max_length=200)


class BoxRate(BaseModel):
    rate: float | None = None
    currency: str = Field(default="EUR", max_length=3)


class JackpotSettings(BaseModel):
    enabled: bool
    spin_boxes: int
    win_chance: float
    boost_minutes: float
    multiplier: float


class JackpotSpin(BaseModel):
    operation_id: str = Field(min_length=8, max_length=100)


class UserPassword(BaseModel):
    password: str = Field(max_length=1024)


class UserChange(BaseModel):
    role: str
    disabled: bool
    expected_role: str
    expected_disabled: bool


class NewDataset(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    classes: list[str] = Field(default_factory=list, max_length=10000)
    operation_id: str = Field(min_length=8, max_length=128)


class DatasetGuidance(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    context: str = Field(max_length=32000)
    labelmap_glossary: str = Field(max_length=64000)
    expected_revision: int = Field(ge=0)
    operation_id: str = Field(min_length=8, max_length=128)


class Assignment(BaseModel):
    image_ids: list[str] = Field(min_length=1, max_length=10000)
    annotator_id: str
    operation_id: str = Field(min_length=8, max_length=128)
    expected: dict[str, ImagePrecondition] | None = None


class RecallPrecondition(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    expected_version: str = Field(min_length=1)
    generation: int = Field(ge=0)


class RecallImages(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    image_ids: list[str] = Field(min_length=1, max_length=50000)
    expected: dict[str, RecallPrecondition]
    reason: str = Field(min_length=1, max_length=10000)
    operation_id: str = Field(min_length=8, max_length=128)


class SplitPreview(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    image_ids: list[str] = Field(min_length=1, max_length=50000)
    target_split: Literal['train', 'val', 'test', 'unsplit']


class SplitAssignment(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    assignments: dict[str, Literal['train', 'val', 'test', 'unsplit']]
    expected_revision: int = Field(ge=0)
    expected: dict[str, RecallPrecondition]
    operation_id: str = Field(min_length=8, max_length=128)


class BulkReviewItem(BaseModel):
    image_id: str
    expected_version: str
    generation: int = Field(ge=0)
    operation_id: str = Field(min_length=8, max_length=128)


class BulkReview(BaseModel):
    operation_id: str = Field(min_length=8, max_length=128)
    editor_id: str = Field(min_length=8, max_length=128)
    images: list[BulkReviewItem] = Field(min_length=1, max_length=500)


class BulkIncoming(BaseModel):
    operation_id: str = Field(min_length=8, max_length=128)
    editor_id: str = Field(min_length=8, max_length=128)
    mode: Literal["labelled", "background"]
    images: list[BulkReviewItem] = Field(min_length=1, max_length=1000)
    # From a tranche's own view: its Not assigned members may be approved.
    tranche_id: str | None = Field(default=None, max_length=128)


class Editor(BaseModel):
    editor_id: str = Field(min_length=8, max_length=128)
    expected_version: str | None = None
    generation: int | None = Field(default=None, ge=0)
    takeover: bool = False


class Mutation(BaseModel):
    expected_version: str
    generation: int = Field(ge=0)
    editor_id: str = Field(min_length=8, max_length=128)
    operation_id: str = Field(min_length=8, max_length=128)

    def context(self, image_id: str) -> MutationContext:
        return MutationContext(image_id=image_id, **self.model_dump(include={"expected_version", "generation", "editor_id", "operation_id"}))


class Save(Mutation):
    annotations: dict
    complete: bool = False
    negative: bool = False


class Review(Mutation):
    feedback: str = Field(default="", max_length=10000)
    annotator_id: str | None = None
    marks: list[dict[str, Any]] | None = Field(default=None, max_length=50)


class ImportConflictChoice(Mutation):
    choice: str
    negative: bool = False


class ClassChange(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    operation_id: str = Field(min_length=8, max_length=128)
    expected_class_version: int = Field(ge=0)


class ClassRetirement(BaseModel):
    mode: Literal["merge", "delete"]
    target_class_id: str | None = Field(default=None, min_length=1, max_length=200)
    background_empty: bool = False
    operation_id: str = Field(min_length=8, max_length=128)
    expected_class_version: int = Field(ge=0)


class ClassRestore(BaseModel):
    operation_id: str = Field(min_length=8, max_length=128)
    expected_class_version: int = Field(ge=0)


class ClassRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    reason: str = Field(min_length=1, max_length=5000)
    operation_id: str = Field(min_length=8, max_length=128)


class WorkbenchApply(BaseModel):
    model_config = {"extra": "forbid"}
    operation_id: str = Field(min_length=8, max_length=128)
    # The reviewed images and the exact workbench label contents seen in review.
    expected: dict[str, str]
    confirm_empty: bool = False


class ClassReview(BaseModel):
    approved: bool
    operation_id: str = Field(min_length=8, max_length=128)
    expected_class_version: int = Field(ge=0)
    feedback: str = Field(default="", max_length=10000)


def create_app(state_dir: str | Path | None = None, *, testing=False, origin: str | None = None, workbench: str | None = None,
               workbench_root: str | Path | None = None) -> FastAPI:
    configured = state_dir or os.environ.get("TATOR_HOSTED_STATE_DIR")
    if not configured:
        raise RuntimeError("Set TATOR_HOSTED_STATE_DIR to a new dedicated hosted state directory.")
    origin = (origin or os.environ.get("TATOR_HOSTED_ORIGIN") or ("http://testserver" if testing else "")).rstrip("/")
    parsed = urlsplit(origin)
    if not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username:
        raise RuntimeError("TATOR_HOSTED_ORIGIN must be an exact origin, without a path or credentials.")
    if not testing and parsed.scheme != "https":
        raise RuntimeError("Hosted production requires a configured HTTPS origin.")
    if not testing and sqlite3.sqlite_version_info < (3, 51, 3):
        raise RuntimeError("Hosted production requires SQLite 3.51.3 or later, including its WAL fix.")
    root = Path(configured).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not testing and root.stat().st_mode & 0o077:
        raise RuntimeError("The hosted state directory must be private (mode 0700).")
    store = HostedStore(root / "hosted.sqlite3")
    auth = AuthService(store)
    jackpot = JackpotService(store, auth)
    artifacts = ArtifactStore(root / "artifacts")
    media_store = HostedMedia(store, artifacts)
    thumbnails = Thumbnails(root / "derived" / "thumbnails", media_store, artifacts)
    # As many as render at once. Further first views wait on the event loop, not
    # in the thread pool that saves and sign-in checks share.
    thumbnail_slots = asyncio.Semaphore(3)

    def native_roots():
        tools = getattr(app.state, "tools", None)
        configured = getattr(tools, "configuration", {}).get("heavy_jobs", {}) if tools else {}
        return [value["config"]["native_root"] for value in configured.values()
                if isinstance(value, dict) and isinstance(value.get("config"), dict) and value["config"].get("native_root")]

    maintenance = Maintenance(store, root, native_roots=native_roots, artifacts=artifacts)
    workbench_address = workbench_url(workbench if workbench is not None else os.environ.get("TATOR_HOSTED_WORKBENCH_URL"))
    shutdown_hooks = []
    @asynccontextmanager
    async def control_lifespan(_application):
        descriptor = os.open(root / "control.lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another hosted control process owns this state directory. Use exactly one Uvicorn worker.") from error
            # Only the one live control process may reconcile interrupted calls.
            app.state.providers.normalize_terminal_batches()
            with store.transaction() as con:
                # Remote Batch work outlives this process. Its reservations
                # become reconcilable only with verified terminal evidence.
                con.execute("UPDATE hosted_provider_calls SET state='unknown' WHERE state='dispatched' AND NOT EXISTS (SELECT 1 FROM hosted_paid_batch_rows r WHERE r.call_id=hosted_provider_calls.id)")
            app.state.tools.stop_unfinished_jobs()
            # Upkeep for months of uptime: WAL, expired rows, leftovers, disk.
            maintenance.start()
            yield
        finally:
            maintenance.stop()
            for hook in shutdown_hooks:
                await hook()
            store.close_idle_connections()
            os.close(descriptor)

    app = FastAPI(title="Tator hosted authority", docs_url=None, redoc_url=None, openapi_url=None, lifespan=control_lifespan)
    app.state.store, app.state.auth, app.state.artifacts = store, auth, artifacts
    app.state.media = media_store
    app.state.root = root
    app.state.maintenance = maintenance
    public_assets = PublicStaticAssets(WEB_ROOT)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[parsed.hostname])
    app.add_middleware(JsonGzipMiddleware)
    app.add_middleware(BodyLimitMiddleware, large_prefixes=(WORKBENCH_PREFIX,), large_limit=WORKBENCH_UPLOAD_LIMIT)

    @app.exception_handler(DomainError)
    async def domain_error(_request, error):
        outcome = {name: getattr(error, name) for name in ("commit_outcome", "operation_id", "result_restricted")
                   if getattr(error, name, None) is not None}
        return JSONResponse({"error": error.code, "detail": error.detail, **outcome}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, error):
        # Pydantic's default errors include input values, sometimes the complete
        # request. Never echo credentials or annotation content in errors.
        return JSONResponse({"error": "invalid_request", "detail": "Check the request fields.",
                             "fields": [{"field": ".".join(map(str, item["loc"])), "type": item["type"]} for item in error.errors()]}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error):
        # Unknown addresses typed into a browser get the readable page;
        # API and script callers keep Starlette's JSON reply.
        if (error.status_code == 404 and "text/html" in request.headers.get("accept", "")
                and not request.url.path.startswith(("/api/", WORKBENCH_PREFIX))):
            return page_refusal(request, DomainError("not_found", 404))
        return JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=getattr(error, "headers", None))

    @app.exception_handler(ArtifactError)
    async def artifact_error(_request, _error):
        return JSONResponse({"error": "artifact_invalid", "detail": "The stored file failed validation."}, status_code=422)

    def database_refusal(error: sqlite3.OperationalError) -> JSONResponse:
        # The transaction was rolled back: say so plainly, so a client keeps
        # its unsaved work and retries instead of assuming it was stored.
        message = str(error).lower()
        if "full" in message:
            server_log.error("hosted database write refused: disk full")
            return JSONResponse({"error": "disk_full", "commit_outcome": "not_committed", "detail":
                "The server's disk is full, so this change was not saved. Keep this page open; an administrator needs to free space on the server."}, status_code=507)
        if "locked" in message or "busy" in message:
            server_log.warning("hosted database busy: %s", error)
            return JSONResponse({"error": "database_busy", "commit_outcome": "not_committed", "detail":
                "The server is busy and did not save this change. Try again in a moment."}, status_code=503, headers={"Retry-After": "2"})
        server_log.error("hosted database error", exc_info=error)
        return JSONResponse({"error": "database_error", "commit_outcome": "not_committed", "detail": "The server could not complete this request."}, status_code=500)

    @app.exception_handler(sqlite3.OperationalError)
    async def database_error(_request, error):
        return database_refusal(error)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        def finish(response):
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "same-origin"
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
            cacheable = getattr(request.state, "public_static_response", False) or getattr(request.state, "private_cacheable_response", False)
            if not (cacheable and response.status_code in {200, 304}):
                response.headers["Cache-Control"] = "no-store"
            return response

        # Same-origin is enforced even for pre-login requests. No CORS wildcard
        # or caller-supplied editor identity grants a server permission.
        request_origin = request.headers.get("origin")
        if request_origin and request_origin != origin:
            return finish(JSONResponse({"error": "origin_rejected"}, status_code=403))
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError:
            return finish(JSONResponse({"error": "invalid_content_length"}, status_code=400))
        if length > (WORKBENCH_UPLOAD_LIMIT if request.url.path.startswith(WORKBENCH_PREFIX) else 260 * 1024 * 1024):
            return finish(JSONResponse({"error": "request_too_large"}, status_code=413))
        if request.url.path.startswith("/api/hosted/") and request.url.path not in {"/api/hosted/login", "/api/hosted/redeem"}:
            # Authenticate before multipart/JSON parsers consume the request.
            # Domain mutations repeat the captured proof inside their transaction.
            try:
                request.state.hosted_actor = await run_in_threadpool(actor, request)
            except DomainError as error:
                return finish(JSONResponse({"error": error.code, "detail": error.detail}, status_code=error.status))
            except sqlite3.OperationalError as error:
                return finish(database_refusal(error))
            # New bulk data waits while the disk is inside its reserve; saves
            # and every other request continue.
            if request.method == "POST" and (length > 32 * 1024 * 1024 or request.url.path == "/api/hosted/tools/heavy"
                                             or re.fullmatch(r"/api/hosted/datasets/[^/]+/incoming", request.url.path)):
                try:
                    maintenance.require_space("adding images and starting server jobs"
                                              if request.url.path != "/api/hosted/tools/heavy" else "starting server jobs")
                except DomainError as error:
                    return finish(JSONResponse({"error": error.code, "detail": error.detail}, status_code=error.status))
        response = await call_next(request)
        return finish(response)

    def actor(request: Request) -> Actor:
        if hasattr(request.state, "hosted_actor"):
            return request.state.hosted_actor
        token = request.cookies.get(COOKIE, "")
        mutation = request.method not in ("GET", "HEAD", "OPTIONS")
        proof = request.headers.get("x-tator-csrf")
        identity = auth.authenticate(token, csrf=(proof or "") if mutation else proof)
        expected_instance = request.headers.get("x-tator-instance")
        if (mutation or expected_instance is not None) and expected_instance != auth.instance_id:
            raise DomainError("installation_changed", 409, "Reconnect before saving to this installation.")
        return identity

    def admin(identity: Actor = Depends(actor)) -> Actor:
        auth.require_admin(identity)
        return identity

    @app.get("/health")
    def health(request: Request):
        # Cheap: one indexed read, a cached statvfs and in-memory state.
        # A signed-out caller learns only the overall status.
        try:
            with store.read_connection() as con:
                con.execute("SELECT 1").fetchone()
            database = "ok"
        except sqlite3.Error:
            database = "unavailable"
        disk = maintenance.disk()
        status = "unavailable" if database != "ok" else "ok" if disk["state"] == "ok" else "degraded"
        body = {"status": status, "mode": "hosted"}
        identity = None
        if request.cookies.get(COOKIE) and database == "ok":
            try:
                identity = actor(request)
            except (DomainError, sqlite3.Error):
                identity = None
        if identity is not None:
            # Every signed-in page shows these as its server health indicator.
            tools = getattr(app.state, "tools", None)
            runtime = getattr(tools, "_runtime", None)
            workers = runtime.snapshot() if runtime is not None else {"phase": "not started"}
            gpu = gpu_health.headroom(owner["pid"] for owner in workers.get("owners", ()) if owner.get("pid"))
            body["checks"] = health_checks(disk, gpu, workers)
            body["release"] = RELEASE
        if identity is not None and identity.role == "admin":
            wal = Path(str(store.path) + "-wal")
            body["database"] = {"state": database, "size_bytes": store.path.stat().st_size,
                                "wal_bytes": wal.stat().st_size if wal.exists() else 0}
            body["disk"] = disk
            last = maintenance.last_run
            body["maintenance"] = {"last_run_at": last.get("at"), "seconds": last.get("total_seconds"),
                                   "errors": last.get("errors", {})} if last else {"last_run_at": None}
            body["workers"] = workers
            body["gpu"] = gpu
        return JSONResponse(body, status_code=503 if database != "ok" else 200)

    def health_checks(disk, gpu, workers):
        gib = 1024 ** 3
        checks = {"database": {"state": "ok"}}
        checks["disk"] = {"state": "ok"} if disk["state"] == "ok" else {"state": "warning", "detail": (
            f"The server's disk is nearly full ({disk['free_bytes'] / gib:.1f} GB free). Saving still works; "
            + ("uploads and server jobs are paused." if disk["state"] == "critical" else "an administrator should free space."))}
        memory = gpu_health.available_memory_bytes()
        checks["memory"] = {"state": "ok"} if memory is None or memory >= gib else {"state": "warning", "detail":
            f"The server is nearly out of memory ({memory / gib:.1f} GB free), so it may be slow or stop answering."}
        failed = sorted({owner["error"] for owner in workers.get("owners", ()) if owner.get("error")})
        if workers.get("phase") == "failed":
            checks["assist"] = {"state": "warning", "detail": "The assistance tools stopped. An administrator needs to restart the server."}
        elif workers.get("phase") in {"pausing", "draining", "unloading", "heavy", "restoring"}:
            # The job's own processes hold the GPU here, not another program.
            checks["assist"] = {"state": "warning", "detail": "A server job started by an administrator is using the GPU. "
                                "Assisted tools are paused and resume when it ends; saving still works."}
        elif gpu and gpu["state"] == "starved":
            checks["assist"] = {"state": "warning", "detail": (
                f"Another program is using the GPU: {gpu['available_mib'] / 1024:.1f} GB of {gpu['total_mib'] / 1024:.0f} GB is left "
                f"and SAM and the detectors need about {gpu['minimum_mib'] / 1024:.0f} GB. Assisted tools and preloads fail, "
                "and autosave waits while one is running.")}
        elif failed:
            checks["assist"] = {"state": "warning", "detail": "An assistance model failed on its last attempt; it restarts with the next request."}
        else:
            checks["assist"] = {"state": "ok"}
        return checks

    @app.post("/api/hosted/login")
    def login(body: Credentials, request: Request):
        result = auth.login(body.username, body.password, request.client.host if request.client else "unknown")
        response = JSONResponse({"user": public_identity(result.actor), "csrf": result.csrf, "instance_id": auth.instance_id, "expires_at": result.expires_at,
                                 "workbench": bool(workbench_address) and result.actor.role == "admin"})
        response.set_cookie(COOKIE, result.token, max_age=auth.session_seconds, secure=not testing, httponly=True, samesite="strict", path="/")
        return response

    @app.post("/api/hosted/redeem")
    def redeem(body: Redeem):
        auth.redeem(body.token, body.password)
        return {"ok": True}

    @app.get("/api/hosted/session")
    def session(request: Request, identity: Actor = Depends(actor)):
        return {"user": public_identity(identity), "csrf": auth.session_csrf(request.cookies[COOKIE]), "instance_id": auth.instance_id,
                "workbench": bool(workbench_address) and identity.role == "admin"}

    @app.post("/api/hosted/logout")
    def logout(request: Request, _identity: Actor = Depends(actor)):
        auth.logout(request.cookies[COOKIE])
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get("/api/hosted/users")
    def users(include_removed: bool = False, work: bool = True, identity: Actor = Depends(admin)):
        return {"users": auth.list_users(identity, include_removed=include_removed, work=work)}

    @app.post("/api/hosted/users")
    def create_user(body: NewUser, identity: Actor = Depends(admin)):
        return auth.create_user(identity, body.username, body.role, display_name=body.display_name, password=body.password)

    @app.post("/api/hosted/users/{user_id}/work-count/reset")
    def user_work_count_reset(user_id: str, identity: Actor = Depends(admin)):
        return auth.reset_work_count(identity, user_id)

    @app.post("/api/hosted/users/{user_id}/box-rate")
    def user_box_rate(user_id: str, body: BoxRate, identity: Actor = Depends(admin)):
        return auth.set_box_rate(identity, user_id, body.rate, body.currency)

    @app.post("/api/hosted/jackpot/{user_id}")
    def user_jackpot(user_id: str, body: JackpotSettings, identity: Actor = Depends(admin)):
        return jackpot.configure(identity, user_id, body.model_dump())

    @app.get("/api/hosted/me/jackpot")
    def my_jackpot(identity: Actor = Depends(actor)):
        return jackpot.state(identity)

    @app.post("/api/hosted/me/jackpot/spin")
    def my_jackpot_spin(body: JackpotSpin, identity: Actor = Depends(actor)):
        return jackpot.spin(identity, body.operation_id)

    @app.get("/api/hosted/me/earnings")
    def my_earnings(identity: Actor = Depends(actor)):
        return auth.earnings(identity)

    @app.post("/api/hosted/users/{user_id}/profile")
    def user_profile(user_id: str, body: UserProfile, identity: Actor = Depends(admin)):
        return auth.set_profile(identity, user_id, body.display_name)

    @app.post("/api/hosted/users/{user_id}/password")
    def user_password(user_id: str, body: UserPassword, identity: Actor = Depends(admin)):
        return auth.set_password(identity, user_id, body.password)

    @app.post("/api/hosted/users/{user_id}/links/cancel")
    def cancel_user_links(user_id: str, identity: Actor = Depends(admin)):
        return auth.cancel_links(identity, user_id)

    @app.post("/api/hosted/users/{user_id}/remove")
    def remove_user(user_id: str, identity: Actor = Depends(admin)):
        return auth.remove_user(identity, user_id)

    @app.patch("/api/hosted/users/{user_id}")
    def change_user(user_id: str, body: UserChange, identity: Actor = Depends(admin)):
        return auth.set_user(identity, user_id, **body.model_dump())

    @app.post("/api/hosted/users/{user_id}/reset")
    def reset_user(user_id: str, identity: Actor = Depends(admin)):
        return auth.reset_link(identity, user_id)

    @app.get("/api/hosted/datasets")
    def datasets(identity: Actor = Depends(actor)):
        return {"datasets": store.list_datasets(identity)}

    @app.post("/api/hosted/datasets")
    def create_dataset(body: NewDataset, identity: Actor = Depends(admin)):
        return store.create_dataset(identity, body.name, body.classes, body.operation_id)

    @app.get("/api/hosted/datasets/{dataset_id}")
    def dataset(dataset_id: str, identity: Actor = Depends(actor)):
        record = store.get_dataset(identity, dataset_id)
        # What each import did (newest first). Source paths are server-side
        # provenance, so only administrators see them.
        record["import_reports"] = import_reports(store, record) if identity.role == "admin" else []
        return record

    # A dataset imported before reports were stored derives its report from the
    # stored plan. Read those plans now, not inside the first request.
    warm_import_reports(store)

    # An image added by a migration import has no grid thumbnail until someone
    # looks at it. Make the missing ones in the background, one at a time.
    # TATOR_HOSTED_THUMBNAIL_WARMUP=0 turns this off; a test app leaves it off
    # unless the variable asks for it.
    if os.environ.get("TATOR_HOSTED_THUMBNAIL_WARMUP", "0" if testing else "1").strip().lower() not in ("", "0", "false", "no", "off"):
        from services.hosted.thumbnail_warmup import warm_missing_thumbnails
        stop_thumbnail_warmup = threading.Event()
        warm_missing_thumbnails(store, thumbnails, stop=stop_thumbnail_warmup)

        async def end_thumbnail_warmup():
            stop_thumbnail_warmup.set()
        shutdown_hooks.append(end_thumbnail_warmup)

    @app.post("/api/hosted/datasets/{dataset_id}/guidance")
    def dataset_guidance(dataset_id: str, body: DatasetGuidance, identity: Actor = Depends(admin)):
        return store.patch_dataset_settings(identity, dataset_id,
            {"context": body.context, "labelmap_glossary": body.labelmap_glossary},
            body.expected_revision, body.operation_id)

    @app.post("/api/hosted/datasets/{dataset_id}/classes")
    def add_class(dataset_id: str, body: ClassChange, identity: Actor = Depends(admin)):
        return store.add_class(identity, dataset_id, **body.model_dump())

    @app.patch("/api/hosted/datasets/{dataset_id}/classes/{class_id}")
    def rename_class(dataset_id: str, class_id: str, body: ClassChange, identity: Actor = Depends(admin)):
        return store.rename_class(identity, dataset_id, class_id, **body.model_dump())

    @app.get("/api/hosted/datasets/{dataset_id}/classes/{class_id}/retirement")
    def class_retirement_preview(dataset_id: str, class_id: str, identity: Actor = Depends(admin)):
        return store.class_retirement_preview(identity, dataset_id, class_id)

    @app.post("/api/hosted/datasets/{dataset_id}/classes/{class_id}/retire")
    def retire_class(dataset_id: str, class_id: str, body: ClassRetirement, identity: Actor = Depends(admin)):
        return store.retire_class(identity, dataset_id, class_id, body.mode, body.operation_id, body.expected_class_version,
                                  target_class_id=body.target_class_id, background_empty=body.background_empty)

    @app.post("/api/hosted/datasets/{dataset_id}/classes/{class_id}/restore")
    def restore_class(dataset_id: str, class_id: str, body: ClassRestore, identity: Actor = Depends(admin)):
        return store.restore_class(identity, dataset_id, class_id, body.operation_id, body.expected_class_version)

    @app.get("/api/hosted/class-requests")
    def class_requests(dataset_id: str | None = None, identity: Actor = Depends(actor)):
        rows = store.list_class_requests(identity, dataset_id, resolved_limit=51)
        resolved = sorted((row for row in rows if row["state"] != "pending"), key=lambda row: (row["reviewed_at"] or 0, row["id"]))
        if len(resolved) > 50:
            rows = [row for row in rows if row["id"] != resolved[0]["id"]]
        return {"requests": rows, "older_resolved_hidden": len(resolved) > 50}

    @app.post("/api/hosted/datasets/{dataset_id}/class-requests")
    def request_class(dataset_id: str, body: ClassRequest, identity: Actor = Depends(actor)):
        return store.request_class(identity, dataset_id, **body.model_dump())

    @app.post("/api/hosted/class-requests/{request_id}/resolve")
    def resolve_class_request(request_id: str, body: ClassReview, identity: Actor = Depends(admin)):
        return store.resolve_class_request(identity, request_id, **body.model_dump())

    @app.get("/api/hosted/submissions")
    def submissions(dataset_id: str | None = None, offset: int = 0, limit: int = 100, identity: Actor = Depends(actor)):
        return {"submissions": store.own_submission_status(identity, dataset_id, limit=limit, offset=offset)}

    @app.get("/api/hosted/images")
    def images(dataset_id: str | None = None, state: str | None = None, offset: int = 0, limit: int = 100, compact: bool = False, identity: Actor = Depends(actor)):
        if not 1 <= limit <= 500 or offset < 0:
            raise DomainError("invalid_pagination", 422)
        rows = store.list_images(identity, dataset_id=dataset_id, state=state, limit=limit, offset=offset)
        if compact:
            # Navigation needs identity and display labels, not editing leases
            # or version metadata. Opening an image still fetches fresh authority.
            rows = [{key: row[key] for key in ("id", "filename", "split")} for row in rows]
        return {"images": rows}

    @app.post("/api/hosted/datasets/{dataset_id}/incoming")
    def upload(dataset_id: str, file: UploadFile = File(...), annotations: str | None = Form(None),
               yolo_labels_json: str | None = Form(None), labelmap_names: str | None = Form(None),
               label_coordinate_space: Literal['encoded', 'exif_display'] | None = Form(None),
               expected_class_version: int | None = Form(None), operation_id: str = Form(...), identity: Actor = Depends(admin)):
        if not 8 <= len(operation_id) <= 128 or len(annotations or "") > 16 * 1024 * 1024:
            raise DomainError("invalid_import", 422)
        if (yolo_labels_json is not None and (annotations is not None or labelmap_names is None or expected_class_version is None)
                or yolo_labels_json is None and (labelmap_names is not None or expected_class_version is not None)
                or len(yolo_labels_json or "") > 16 * 1024 * 1024 or len(labelmap_names or "") > 1024 * 1024):
            raise DomainError('invalid_yolo_import', 422)
        try:
            labels = json.loads(annotations) if annotations is not None else None
            names = json.loads(labelmap_names) if labelmap_names is not None else None
            yolo_labels = json.loads(yolo_labels_json) if yolo_labels_json is not None else None
            if yolo_labels_json is not None and not isinstance(yolo_labels, str):
                raise ValueError()
            if labels is not None and not isinstance(labels, dict):
                raise ValueError()
        except (ValueError, OSError):
            raise DomainError("invalid_image_import", 422, "Select a supported image and valid annotations.") from None
        filename = str(file.filename or "image").replace("\\", "/").rsplit("/", 1)[-1]
        info = inspect_media(file.file)
        with artifacts.exclusive():
            media_store.stage(file.file, info)
            if yolo_labels is not None:
                result = store.import_yolo_image(identity, dataset_id, info.source_sha256, filename, yolo_labels, names,
                                                expected_class_version, operation_id, width=info.width, height=info.height, size_bytes=info.size_bytes,
                                                media_info=info, label_coordinate_space=label_coordinate_space)
            else:
                result = store.import_image(identity, dataset_id, info.source_sha256, filename, labels, operation_id, width=info.width, height=info.height, size_bytes=info.size_bytes, split='unsplit',
                                            media_info=info, label_coordinate_space=label_coordinate_space)
        # The grid's thumbnail is made now, in the background, rather than on the first view.
        thumbnails.warm(info.source_sha256)
        return result

    @app.post("/api/hosted/datasets/{dataset_id}/assignments")
    def assign(dataset_id: str, body: Assignment, identity: Actor = Depends(admin)):
        return store.assign(identity, dataset_id, body.image_ids, body.annotator_id, body.operation_id, expected=precondition_payload(body.expected))

    @app.post("/api/hosted/datasets/{dataset_id}/recall-images")
    def recall_images(dataset_id: str, body: RecallImages, identity: Actor = Depends(admin)):
        return store.recall_images(identity, dataset_id, body.image_ids,
                                   {key: value.model_dump() for key, value in body.expected.items()},
                                   body.reason, body.operation_id)

    @app.post('/api/hosted/datasets/{dataset_id}/splits/preview')
    def preview_splits(dataset_id: str, body: SplitPreview, identity: Actor = Depends(admin)):
        return store.preview_splits(identity, dataset_id, body.image_ids, body.target_split)

    @app.post('/api/hosted/datasets/{dataset_id}/splits')
    def set_splits(dataset_id: str, body: SplitAssignment, identity: Actor = Depends(admin)):
        return store.set_splits(identity, dataset_id, body.assignments, body.expected_revision,
                                {key: value.model_dump() for key, value in body.expected.items()}, body.operation_id)

    @app.post("/api/hosted/datasets/{dataset_id}/approve-images")
    def bulk_review(dataset_id: str, body: BulkReview, identity: Actor = Depends(admin)):
        if len({row.image_id for row in body.images}) != len(body.images) or len({row.operation_id for row in body.images}) != len(body.images):
            raise DomainError("invalid_bulk_targets", 422)
        results = []
        for row in body.images:
            ctx = MutationContext(row.image_id, row.expected_version, row.generation, body.editor_id, row.operation_id)
            try:
                results.append({"image_id": row.image_id, "status": "approved", "result": store.approve_from_review_queue(identity, ctx, dataset_id=dataset_id)})
            except DomainError as error:
                results.append({"image_id": row.image_id, "status": "rejected", "error": error.code, "detail": error.detail})
        return {"images": results}

    @app.post("/api/hosted/datasets/{dataset_id}/confirm-incoming")
    def confirm_incoming(dataset_id: str, body: BulkIncoming, identity: Actor = Depends(admin)):
        # Each image is its own command and receipt; the reply lists every skip.
        if len({row.image_id for row in body.images}) != len(body.images) or len({row.operation_id for row in body.images}) != len(body.images):
            raise DomainError("invalid_bulk_targets", 422)
        results = []
        for row in body.images:
            ctx = MutationContext(row.image_id, row.expected_version, row.generation, body.editor_id, row.operation_id)
            try:
                results.append({"image_id": row.image_id, "status": "approved", "result": store.confirm_incoming_image(identity, ctx, dataset_id=dataset_id, mode=body.mode, tranche_id=body.tranche_id)})
            except DomainError as error:
                results.append({"image_id": row.image_id, "status": "skipped", "error": error.code, "detail": error.detail})
        return {"images": results}

    @app.get("/api/hosted/images/{image_id}")
    def image_record(image_id: str, include_review: bool = False, identity: Actor = Depends(actor)):
        return store.image(identity, image_id, include_review=include_review)

    def image_file_unavailable() -> DomainError:
        return DomainError("image_file_unavailable", 503,
            "This image's stored file cannot be read on the server. Tell an administrator; nothing was changed.")

    @app.get("/api/hosted/images/{image_id}/media")
    def media(image_id: str, identity: Actor = Depends(actor)):
        # Authorize by membership before resolving a content digest. Never expose
        # the artifact directory through a static-file mount.
        record = {"media_hash": store.image_media_hash(identity, image_id)}
        try:
            view = media_store.resolve(record["media_hash"])
        except OSError as error:
            raise image_file_unavailable() from error
        reference = media_store.reference(view)
        # Answer with a sentence before any byte is sent, not with a reply
        # that breaks off, when the stored file is gone.
        if not artifacts.contains(reference):
            raise image_file_unavailable()
        def chunks():
            with artifacts.open(reference) as source:
                while chunk := source.read(1024 * 1024):
                    yield chunk
        return StreamingResponse(chunks(), media_type=view["content_type"], headers={
            "Content-Length": str(view["size_bytes"]),
            "X-Tator-Source-Media-Hash": record["media_hash"],
        })

    @app.get("/api/hosted/images/{image_id}/thumbnail")
    async def thumbnail(image_id: str, request: Request, size: int = DEFAULT_THUMBNAIL_SIZE, identity: Actor = Depends(actor)):
        # Same membership authorization as /media. Pixels behind an image ID never
        # change, so the signed-in browser may keep this small derived copy.
        if size not in THUMBNAIL_SIZES:
            raise DomainError("thumbnail_size_invalid", 422, f"Use one of {', '.join(map(str, THUMBNAIL_SIZES))} pixels.")

        def locate():
            digest = store.image_media_hash(identity, image_id)
            path = thumbnails.path(digest, size)
            return digest, path if path.is_file() else None
        digest, path = await run_in_threadpool(locate)
        tag = thumbnails.etag(digest, size)
        headers = {"ETag": tag, "Cache-Control": "private, max-age=604800, immutable", "Vary": "Cookie"}
        request.state.private_cacheable_response = True
        if tag in request.headers.get("if-none-match", ""):
            return Response(status_code=304, headers=headers)
        if path is None:
            try:
                async with thumbnail_slots:
                    path = await run_in_threadpool(thumbnails.get, digest, size)
            except OSError as error:
                raise image_file_unavailable() from error
        return FileResponse(path, media_type="image/jpeg", headers=headers)

    @app.get("/api/hosted/images/{image_id}/original")
    def original_media(image_id: str, identity: Actor = Depends(actor)):
        digest = store.image_media_hash(identity, image_id)
        with artifacts.open(digest) as source:
            with Image.open(source) as picture:
                content_type = Image.MIME.get(picture.format, "application/octet-stream")
        def chunks():
            with artifacts.open(digest) as source:
                while chunk := source.read(1024 * 1024):
                    yield chunk
        return StreamingResponse(chunks(), media_type=content_type, headers={"Content-Disposition": 'attachment; filename="original-image"'})

    @app.post("/api/hosted/images/{image_id}/editor")
    def acquire_editor(image_id: str, body: Editor, identity: Actor = Depends(actor)):
        acquired = store.acquire_editor(identity, image_id, body.editor_id, expected_version=body.expected_version, generation=body.generation, takeover=body.takeover)
        app.state.tools.caption_jobs.resume_waiting(identity, image_id, body.editor_id,
            previous_generation=body.generation, generation=acquired["generation"], expected_version=acquired["current_version"])
        return acquired

    @app.post("/api/hosted/images/{image_id}/save")
    def save(image_id: str, body: Save, identity: Actor = Depends(actor)):
        return store.save(identity, body.context(image_id), body.annotations, complete=body.complete, negative=body.negative)

    @app.post("/api/hosted/images/{image_id}/release")
    def release(image_id: str, body: Mutation, identity: Actor = Depends(actor)):
        return store.release_editor(identity, body.context(image_id))

    @app.post("/api/hosted/images/{image_id}/submit")
    def submit(image_id: str, body: Mutation, identity: Actor = Depends(actor)):
        return store.submit(identity, body.context(image_id))

    @app.post("/api/hosted/images/{image_id}/approve")
    def approve(image_id: str, body: Mutation, identity: Actor = Depends(admin)):
        return store.approve(identity, body.context(image_id))

    @app.post("/api/hosted/images/{image_id}/return")
    def return_image(image_id: str, body: Review, identity: Actor = Depends(admin)):
        return store.return_image(identity, body.context(image_id), feedback=body.feedback, marks=body.marks)

    @app.post("/api/hosted/images/{image_id}/override")
    def override(image_id: str, body: Review, identity: Actor = Depends(admin)):
        return store.override(identity, body.context(image_id), reason=body.feedback)

    @app.get("/api/hosted/images/{image_id}/history")
    def history(image_id: str, identity: Actor = Depends(actor)):
        return store.history(identity, image_id)

    @app.post("/api/hosted/images/{image_id}/import-conflicts/{conflict_id}/resolve")
    def resolve_import_conflict(image_id: str, conflict_id: str, body: ImportConflictChoice, identity: Actor = Depends(admin)):
        return store.resolve_import_conflict(identity, body.context(image_id), conflict_id, body.choice, negative=body.negative)

    @app.get("/api/hosted/receipts/{operation_id}")
    def receipt(operation_id: str, identity: Actor = Depends(actor)):
        return store.receipt(identity, operation_id)

    install_tranches_api(app, store, actor, admin)
    shutdown_hooks.append(install_workbench(app, auth=auth, origin=origin, cookie=COOKIE, web_root=WEB_ROOT, url=workbench_address))
    install_operations_api(app, store, auth, artifacts, admin, root)
    install_tool_api(app, store, auth, artifacts, actor, admin, root)
    install_provider_api(app, store, artifacts, actor, admin)
    bench_root = workbench_root if workbench_root is not None else os.environ.get("TATOR_HOSTED_WORKBENCH_ROOT")
    bench_root = Path(bench_root).resolve() if bench_root else None
    if workbench_address and (bench_root is None or not bench_root.is_dir()):
        raise RuntimeError("Set TATOR_HOSTED_WORKBENCH_ROOT to the workbench service's existing storage root.")
    bridge = app.state.workbench_bridge = WorkbenchBridge(store, artifacts, app.state.tools.operations, bench_root, workbench_address)

    @app.get("/api/hosted/workbench/bridges")
    def workbench_bridges(dataset_id: str, identity: Actor = Depends(admin)):
        return {"bridges": bridge.bridges(identity, dataset_id), "available": bridge.available}

    @app.get("/api/hosted/workbench/bridges/{bridge_id}")
    def workbench_bridge(bridge_id: str, identity: Actor = Depends(admin)):
        return bridge.bridge(identity, bridge_id)

    @app.post("/api/hosted/datasets/{dataset_id}/workbench/export")
    def workbench_export(dataset_id: str, identity: Actor = Depends(admin)):
        return bridge.start_export(identity, dataset_id)

    @app.get("/api/hosted/workbench/jobs/{job_id}")
    def workbench_job(job_id: str, identity: Actor = Depends(admin)):
        return bridge.job(identity, job_id)

    @app.get("/api/hosted/workbench/bridges/{bridge_id}/changes")
    def workbench_changes(bridge_id: str, identity: Actor = Depends(admin)):
        return bridge.changes(identity, bridge_id)

    @app.post("/api/hosted/workbench/bridges/{bridge_id}/apply")
    def workbench_apply(bridge_id: str, body: WorkbenchApply, identity: Actor = Depends(admin)):
        return bridge.start_apply(identity, bridge_id, expected=body.expected, confirm_empty=body.confirm_empty, operation_id=body.operation_id)
    app.state.tools.provider_gateway = app.state.provider_gateway
    install_analysis_api(app, store, artifacts, actor, admin, app.state.tools.analysis)
    install_job_notices(app, store, admin)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return stamp_page((WEB_ROOT / "hosted.html").read_text(), RELEASE)

    # Readable pages follow the theme the person chose in the workspace (same keys as hosted.js).
    THEME_SCRIPT = ('<script>try{const r=document.documentElement,m=localStorage.getItem("tator.themeMode");'
                    'r.dataset.theme=["light","dark","pipboy"].includes(m)?m:"dark";'
                    'if(m==="pipboy"&&localStorage.getItem("tator.pipboyAccent")==="amber")r.dataset.pipboyAccent="amber"}catch(e){}</script>')
    page_messages = {
        "login_required": ("Sign in to continue", "You are not signed in, or your session has ended. After you sign in, this page opens.", "Sign in"),
        "not_found": ("Page not found", "There is no page at this address. Check the link, or start from the dataset workspace.", None),
        "administrator_required": ("For administrators", "This page is for administrators. Your assigned images are in the dataset workspace.", None),
        "image_not_found": ("Image not available", "This image is not available to your account. It may have been submitted, reassigned, confirmed or archived.", None),
        "analysis_not_found": ("Analysis not found", "This analysis does not exist or is no longer available.", None),
        "analysis_consumer_mismatch": ("Not a pruning analysis", "This analysis is not a dataset pruning run. Open it from Dataset analysis in the workspace.", None),
    }

    def page_refusal(request: Request, error: DomainError) -> HTMLResponse:
        """A readable page for a browser navigation; API callers keep JSON."""
        if "text/html" not in request.headers.get("accept", ""):
            raise error
        title, message, link = page_messages.get(error.code, (
            "This page cannot be opened",
            error.detail if isinstance(error.detail, str) and error.detail else "This page cannot be opened from this link.", None))
        # Signing in returns to this page: the workspace accepts only its own
        # page paths in ``next`` (see hosted.js), so this is no open redirect.
        target = "/?" + urlencode({"next": request.url.path + (f"?{request.url.query}" if request.url.query else "")}) if error.code == "login_required" else "/"
        return HTMLResponse('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Tator · {escape(title)}</title><link rel="stylesheet" href="/tator_theme.css"><link rel="stylesheet" href="/hosted.css">{THEME_SCRIPT}</head>'
            f'<body><main class="hosted-login"><h1>{escape(title)}</h1><p>{escape(message)}</p>'
            f'<p><a href="{escape(target)}">{escape(link or "Back to the dataset workspace")}</a></p></main></body></html>',
            status_code=error.status)

    @app.get("/pruning", response_class=HTMLResponse)
    def pruning(request: Request, job: str = "", view: str = ""):
        try:
            identity = actor(request)
            auth.require_admin(identity)
            status = app.state.tools.analysis.status(identity, job)
            if status["consumer"] != "pruning":
                raise DomainError("analysis_consumer_mismatch", 409)
        except DomainError as error:
            return page_refusal(request, error)
        bootstrap = json.dumps({"job_id": job, "dataset_id": status["dataset_id"], "user_id": identity.user_id,
            "csrf": auth.session_csrf(request.cookies[COOKIE]), "instance_id": auth.instance_id}).replace("<", "\\u003c")
        # Return to the same dataset and the analysis result this page was
        # opened from, not to whichever dataset the workspace shows first.
        back = {"dataset": status["dataset_id"], "analysis": job}
        if view in {"incoming", "submitted", "confirmed", "tranches"}:
            back["view"] = view
        revision = status["dataset_revision"]
        version = f"Confirmed dataset snapshot · revision {revision}"
        if status["stale"]:
            try:
                current = store.get_dataset(identity, status["dataset_id"])["revision"]
            except DomainError:
                current = None
            version = (f"Earlier confirmed version · revision {revision}"
                       + (f" · the dataset is now at revision {current}" if current is not None else "")
                       + " · read-only")
        return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Tator · Dataset pruning</title><link rel="stylesheet" href="/tator_theme.css"><link rel="stylesheet" href="/hosted.css">' + THEME_SCRIPT +
            '<link rel="stylesheet" href="/dataset_pruning.css">'
            '<script>window.TatorPruningBoot=' + bootstrap + ';</script>'
            '<script src="/dataset_pruning.js" defer></script><script src="/hosted_pruning_ui.js" defer></script>'
            f'</head><body><header class="hosted-header"><a class="hosted-brand" href="{escape("/?" + urlencode(back))}">← Dataset workspace</a>'
            f'<span>{escape(version)}</span></header><p id="hostedPruningNotice" role="status"></p>'
            # A hosted page reviews one finished analysis: its setup stays hidden.
            '<div id="tabDatasetPruning" class="active" data-review-only><script src="/dataset_pruning_markup.js"></script></div></body></html>')

    @app.get("/annotate", response_class=HTMLResponse)
    def annotate(request: Request, image: str = "", tranche: str | None = None,
                 queue: str | None = None, recovery: str | None = None):
        try:
            return annotate_page(request, actor(request), image, tranche, queue, recovery)
        except DomainError as error:
            return page_refusal(request, error)

    def annotate_page(request: Request, identity: Actor, image: str, tranche: str | None,
                      queue: str | None, recovery: str | None) -> str:
        scope_left = False
        requested_scope = None
        try:
            record = store.image(identity, image)
        except DomainError as error:
            # A completed submit/archive can revoke image access before its
            # reply arrives. Only that actor's matching handoff receipt permits
            # a data-free shell; no image, dataset or raw receipt is disclosed.
            receipt = store.raw_receipt(identity, recovery) if recovery and error.status == 404 else None
            result = receipt.get("result", {}) if receipt else {}
            if not (receipt and receipt["operation"] in {"submit", "approve", "return", "archive_image"}
                    and (result.get("id") if receipt["operation"] != "archive_image" else result.get("target_id")) == image):
                raise
            navigation = {"scope": None, "tranche": None}
            scope_left = True
        else:
            requested_scope = {"dataset_id": record["dataset_id"], "tranche_id": tranche, "queue": queue} if queue is not None else None
            try:
                navigation = store.queue_scope(identity, image, tranche_id=tranche, queue=queue)
            except DomainError as error:
                if error.code not in {"image_left_queue", "queue_scope_changed", "queue_scope_mismatch"}:
                    raise
                navigation = store.queue_scope(identity, image)
                scope_left = True
        bootstrap = json.dumps({"image_id": image, "user": {"user_id": identity.user_id,
            "username": identity.username, "role": identity.role},
            "scope": navigation["scope"], "tranche": navigation["tranche"],
            "requested_scope": requested_scope, "scope_left": scope_left, "workbench": bool(workbench_address) and identity.role == "admin",
            "csrf": auth.session_csrf(request.cookies[COOKIE]), "instance_id": auth.instance_id}).replace("<", "\\u003c")
        html = stamp_page((WEB_ROOT / "tator.html").read_text(), RELEASE)
        # Hosted annotation exposes only the labeling pane. Workspace graphs
        # load Plotly separately; keep the legacy page's graph dependency intact.
        html = re.sub(r'<script src="plotly-[^"\n]+"></script>', '', html, count=1)
        # The pruning tab is hidden here; /pruning loads its panel and script itself.
        html = re.sub(r'<script src="dataset_pruning(_markup)?\.js[^"\n]*"></script>', '', html, count=2)
        html = html.replace('<script src="canvas.min.js', '<script>window.TatorHostedBoot=' + bootstrap + ';</script>\n<script src="/hosted_media_prefetch.js"></script>\n<script src="/hosted_queue.js"></script>\n<script src="/hosted_health.js"></script>\n<script src="/hosted_earnings.js"></script>\n<script src="/hosted_jackpot.js"></script>\n<script src="/hosted_canvas.js"></script>\n<script src="/hosted_tools_ui.js"></script>\n<script src="canvas.min.js', 1)
        # Hide the unmanaged legacy tabs before first paint, then render the
        # role-aware navigation to hosted, snapshot-bound destinations.
        html = html.replace("<body>", '<body class="hosted-canvas">', 1)
        return html.replace("</head>", '<link rel="stylesheet" href="/hosted_canvas.css"><link rel="stylesheet" href="/hosted_health.css"><link rel="stylesheet" href="/hosted_earnings.css"><link rel="stylesheet" href="/hosted_jackpot.css"><link rel="stylesheet" href="/hosted_admin_nav.css"><script src="/hosted_admin_nav.js" defer></script><script src="/hosted_caption_ui.js" defer></script><script src="/hosted_caption_review.js" defer></script><script src="/hosted_paid_batches_ui.js" defer></script><script src="/hosted_import_conflicts_ui.js" defer></script><script src="/hosted_history_ui.js" defer></script><script src="/hosted_instruction_review.js" defer></script></head>', 1)

    @app.api_route("/fonts/{font_name}", methods=["GET", "HEAD"])
    def font(font_name: str, request: Request):
        return public_assets.font(font_name, request)

    @app.api_route("/{asset_name}", methods=["GET", "HEAD"])
    def asset(asset_name: str, request: Request):
        try:
            return public_assets.response(asset_name, request)
        except DomainError as error:
            # A mistyped address in the browser gets a page; scripts keep JSON.
            if error.code == "not_found":
                return page_refusal(request, error)
            raise

    return app
