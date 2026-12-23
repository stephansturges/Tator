"""Failed and stopped jobs an administrator has not dismissed yet.

The job tables stay the only record of what happened. This adds one table of
dismissals and reads the jobs that ended badly through an index on their state.
"""
from __future__ import annotations

from typing import Literal
from urllib.parse import urlencode

from fastapi import Depends
from pydantic import BaseModel, ConfigDict, Field

LIMIT = 100
RESTARTED = "The server restarted."
REASONS = {
    **dict.fromkeys(("control_restarted", "caption_control_stopped", "paid_batch_control_stopped", "supervisor_closed", "runtime_closed",
                     "runtime_request_not_retained", "runtime_result_not_retained"), RESTARTED),
    "control_restarted_during_submission": "The server restarted while this batch was being sent. Check with the provider whether it was accepted before you run it again.",
    "server_restored": "The server was restored from a backup.",
    "installation_restored": "The server was restored from a backup.",
    "caption_attempts_failed": "No usable caption after all attempts.",
    "caption_health_gate_failed": "Too many captions failed or missed the quality limits.",
    "worker_timeout": "The task ran past its time limit.",
    "worker_disconnected": "The compute worker stopped unexpectedly.",
    "worker_failed": "The task failed on the server; its log is kept there.",
    "worker_operation_failed": "The task failed on the server; its log is kept there.",
    "native_engine_failed": "The analysis engine stopped with an error; its log is kept on the server.",
    "native_gpu_unavailable": "The task needs a GPU, but none was available.",
    "native_model_unavailable": "A model file the task needs is not listed for it, or could not be loaded.",
    "native_classifier_classes_missing": "The class predictor needs confirmed objects of at least two classes in its training images.",
    "analysis_validation_split_required": "Training needs both training and validation images. Set some images to Validation, or leave images from more than one capture group unsplit.",
    "heavy_disk_insufficient": "Not enough free disk space on the server.",
    "login_required": "The login that started it ended.",
    "provider_batch_failed": "The provider could not run this batch.",
    "provider_batch_expired": "The provider did not finish this batch in time.",
    "paid_batch_provider_request_failed": "The provider could not be reached.",
    "paid_batch_transport_failed": "The provider could not be reached.",
}
# An image caption also ends when its image or session moves on. That is normal
# work, not a failure an administrator can act on.
MOVED_ON = ("annotation_version_changed", "ownership_changed", "editor_lease_conflict", "editor_lease_expired", "image_not_editable",
            "image_not_found", "caption_result_context_changed", "login_required")
TASKS = {
    "dqe": "Data Quality Explorer", "dqe_review": "Qwen visual review", "pruning": "Dataset pruning", "ingestion": "Data ingestion",
    "statistics": "Dataset statistics", "caption_export": "Caption export", "clip_training": "Class predictor training",
    "yolo_training": "YOLO training", "rfdetr_training": "RF-DETR training", "sam3_training": "SAM3 training",
    "qwen_training": "Qwen training", "salad_training": "SALAD descriptor training",
}
# kind: table, columns (error, dataset, image, task), which rows ended badly.
# Cancelled jobs are never listed: a person ended those.
SOURCES = {
    "caption_job": ("hosted_caption_jobs", "j.error,json_extract(j.request_json,'$.dataset_id'),json_extract(j.request_json,'$.image_id'),NULL",
                    f"j.state IN ('failed','interrupted') AND j.cancel_requested=0 AND COALESCE(j.error,'') NOT IN {MOVED_ON}"),
    "caption_batch": ("hosted_caption_batches", "j.error,json_extract(j.request_json,'$.dataset_id'),NULL,NULL",
                      "j.state IN ('failed','interrupted','waiting_for_admin') AND j.cancel_requested=0"),
    # The provider's own "failed" has no error until its results are collected.
    "paid_batch": ("hosted_paid_batches", "COALESCE(j.error,'provider_batch_'||json_extract(j.remote_json,'$.status')),json_extract(j.request_json,'$.dataset_id'),"
                   "json_extract(j.request_json,'$.image_context.image_id'),NULL",
                   "(j.state IN ('failed','interrupted','submission_unknown') AND j.error IS NOT NULL OR j.state='collected' AND json_extract(j.remote_json,'$.status') IN ('failed','expired'))"
                   " AND j.cancel_requested=0 AND j.archived=0"),
    "analysis": ("hosted_analysis_jobs", "json_extract(j.error_json,'$'),(SELECT dataset_id FROM hosted_snapshots s WHERE s.id=j.snapshot_id),NULL,j.consumer",
                 "j.state IN ('failed','interrupted')"),
}
NAMES = {"caption_job": "Image caption", "caption_batch": "Dataset captions", "paid_batch": "Remote caption batch"}


class DismissedNotice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["caption_job", "caption_batch", "paid_batch", "analysis"]
    job_id: str = Field(min_length=1, max_length=200)
    failed_at: float


class Dismissal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str = Field(min_length=8, max_length=128)
    notices: list[DismissedNotice] = Field(min_length=1, max_length=LIMIT)


class JobNotices:
    def __init__(self, store):
        self.store = store
        with store.transaction() as con:
            con.execute("CREATE TABLE IF NOT EXISTS hosted_job_dismissals(kind TEXT NOT NULL,job_id TEXT NOT NULL,failed_at REAL NOT NULL,"
                        "actor_id TEXT NOT NULL,dismissed_at REAL NOT NULL,PRIMARY KEY(kind,job_id))")
            for table, _, _ in SOURCES.values():
                con.execute(f"CREATE INDEX IF NOT EXISTS {table}_ended ON {table}(state,updated_at)")
            # An existing installation starts with the last day, not its whole history.
            con.execute("INSERT OR IGNORE INTO hosted_meta VALUES ('job_notices_since',?)", (str(store.clock() - 86400),))

    def list(self, actor):
        with self.store.read_connection() as con:
            self.store._actor(con, actor, admin=True)
            since = float(con.execute("SELECT value FROM hosted_meta WHERE key='job_notices_since'").fetchone()[0])
            found = []
            for kind, (table, columns, ended) in SOURCES.items():
                found += [(kind, *row) for row in con.execute(
                    f"SELECT j.id,j.actor_id,j.updated_at,{columns} FROM {table} j LEFT JOIN hosted_job_dismissals d ON d.kind=? AND d.job_id=j.id "
                    f"WHERE {ended} AND j.updated_at>? AND (d.failed_at IS NULL OR j.updated_at>d.failed_at) ORDER BY j.updated_at DESC LIMIT ?",
                    (kind, since, LIMIT + 1))]
            found.sort(key=lambda row: row[3], reverse=True)
            return {"notices": [self._notice(con, actor, *row) for row in found[:LIMIT]], "more": len(found) > LIMIT}

    @staticmethod
    def _notice(con, actor, kind, job_id, owner, failed_at, error, dataset_id, image_id, task):
        def name(query, value):
            row = con.execute(query, (value,)).fetchone()
            return row[0] if row else None
        if kind == "analysis":
            link = "/?" + urlencode({"dataset": dataset_id, "analysis": job_id}) if dataset_id else None
        else:
            # Caption runs open on the annotation page, over a confirmed image of
            # their dataset, and only for the person who started them.
            over = image_id or name("SELECT id FROM hosted_images i WHERE dataset_id=? AND state='confirmed' AND NOT EXISTS (SELECT 1 FROM hosted_archived_images a WHERE a.image_id=i.id) LIMIT 1", dataset_id)
            extra = {} if kind == "caption_job" else {"caption_run" if kind == "caption_batch" else "paid_batch": job_id}
            link = "/annotate?" + urlencode({"image": over, **extra}) if over and (kind == "caption_job" or owner == actor.user_id) else None
        return {"kind": kind, "job_id": job_id, "failed_at": failed_at, "job": NAMES.get(kind) or TASKS.get(task) or str(task).replace("_", " "),
                "dataset": name("SELECT name FROM hosted_datasets WHERE id=?", dataset_id), "image": name("SELECT filename FROM hosted_images WHERE id=?", image_id),
                "started_by": name("SELECT username FROM hosted_users WHERE id=?", owner), "open": link, "error": error,
                "reason": REASONS.get(error) or str(error or "unknown reason").replace("_", " ").capitalize() + "."}

    def dismiss(self, actor, body):
        rows = [notice.model_dump() for notice in body.notices]
        def change(con):
            con.executemany("INSERT INTO hosted_job_dismissals VALUES (?,?,?,?,?) ON CONFLICT(kind,job_id) DO UPDATE SET "
                            "failed_at=excluded.failed_at,actor_id=excluded.actor_id,dismissed_at=excluded.dismissed_at",
                            [(row["kind"], row["job_id"], row["failed_at"], actor.user_id, self.store.clock()) for row in rows])
            return {"dismissed": len(rows)}
        return self.store._command(actor, body.operation_id, "dismiss_job_notices", {"notices": rows}, change, admin=True)


def install_job_notices(app, store, admin_dependency):
    notices = app.state.job_notices = JobNotices(store)

    @app.get("/api/hosted/job-notices")
    def job_notices(actor=Depends(admin_dependency)):
        return notices.list(actor)

    @app.post("/api/hosted/job-notices/dismiss")
    def dismiss_job_notices(body: Dismissal, actor=Depends(admin_dependency)):
        return notices.dismiss(actor, body)
