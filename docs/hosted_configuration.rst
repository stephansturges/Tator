Hosted configuration reference
==============================

This page lists the environment variables the hosted server, its helper
commands, the deploy script and the backup units read. It was built by
searching the code, not earlier documentation. "Restart" means the value is
read once when the process starts: change it in the environment file and
restart the service. Nothing here is read again while the server runs.

Server (``tator-hosted`` service, ``hosted.env``)
-------------------------------------------------

``TATOR_HOSTED_STATE_DIR``
   Default: none (required outside tests). The state directory holding
   ``hosted.sqlite3``, artifacts, exports and working folders. Read by
   ``hosted_app.py`` and as the default ``--state-dir`` of
   ``tools/hosted_admin.py`` and ``tools/hosted_apply_selection.py``.
   Do not change on a running installation: moving it means stopping the
   service, moving the whole directory and restarting.

``TATOR_HOSTED_ORIGIN``
   Default: none (required outside tests). The public HTTPS origin, for
   example ``https://tator.example.org``, without a trailing slash. Read by
   ``hosted_app.py`` for cookie and origin checks. Restart; existing sessions
   from another origin stop working.

``TATOR_HOSTED_WORKBENCH_URL``
   Default: none (workbench disabled). Address of the legacy workbench service,
   for example ``unix:/run/tator-workbench/api.sock``. Read by
   ``hosted_app.py``. Restart.

``TATOR_HOSTED_WORKBENCH_ROOT``
   Default: none. Dataset root of the legacy workbench, used when applying
   workbench label edits to a hosted dataset. Read by ``hosted_app.py``.
   Restart.

``TATOR_HOSTED_MODEL_CONFIG``
   Default: none. Path to an installed model definition file. Read by ``services/hosted/tool_api.py``.
   Restart.

``TATOR_HOSTED_PROVIDER_PRICING``
   Default: none. Path to a provider pricing file for paid-provider costs. Read by ``services/hosted/provider_gateway.py``.
   Restart.

``TATOR_HOSTED_THUMBNAIL_WARMUP``
   Default: ``1`` (``0`` under tests). When on, the server builds missing
   thumbnails in the background after start. ``0``, ``false``, ``no``, ``off``
   or empty turn it off. Read by ``hosted_app.py``. Safe to change; restart.

``TATOR_HOSTED_MAINTENANCE_SECONDS``
   Default: ``300`` seconds. Interval between maintenance passes; ``0`` turns maintenance
   off. Read by
   ``services/hosted/maintenance.py``. Safe to change; restart.

``TATOR_HOSTED_DISK_RESERVE_GB``
   Default: ``5`` GiB. Free space kept in reserve on the state directory's
   disk. Below twice the reserve ``/health`` reports ``degraded``. Below it new bulk data is refused with ``507 disk_space_low`` so the
   reserve stays free for saving annotations. Read by ``services/hosted/maintenance.py``. Safe to
   change; restart.

``TATOR_HOSTED_EXPORT_DAYS``
   Default: ``14`` days. Prepared export archives older than this are removed
   by maintenance; ``0`` keeps every archive. Read by ``services/hosted/maintenance.py``. Safe to change;
   restart.

``TATOR_HOSTED_RECOVERY_DOWNLOAD_DAYS``
   Default: ``7`` days. Age after which recovery downloads are removed by
   maintenance. Read by ``services/hosted/maintenance.py``. Safe to change;
   restart.

``TATOR_HOSTED_WORKSPACE_DAYS``
   Default: ``3`` days. A server job workspace (``native-*``) is removed
   once nothing was written in it for this long and no job from its root is
   still running. Read by ``services/hosted/maintenance.py``. Safe to change;
   restart.

Set by the server for its own child processes
---------------------------------------------

Do not set these by hand.

* ``TATOR_HOSTED_PARENT_PID``: set by ``services/hosted/runtime.py`` for
  worker processes, read by ``services/hosted/worker.py`` so a worker stops
  when the server stops.
* ``TATOR_HOSTED_NATIVE_PARENT_PID``, ``TATOR_SKIP_CLIP_LOAD``,
  ``TATOR_INFERENCE_DEVICE``, ``SAM3_DEVICE``,
  ``TATOR_SAM3_GENERATED_CONFIG_ROOT``: set by
  ``services/hosted/native_analysis.py`` for native analysis processes.

Legacy workbench service (``tator-workbench.service``)
------------------------------------------------------

The unit sets ``PYTHONPATH``, ``PYTHONUNBUFFERED``, ``DATASET_ROOT``,
``DATASET_LINK_ROOTS``, ``HF_HOME``, ``TORCH_HOME`` and
``CUDA_VISIBLE_DEVICES``. They are read by ``localinferenceapi.py``, not by the
hosted server. Change them in the unit and restart the workbench service.

Deploy script (``deployment/hosted/deploy.sh``, ``deploy.env``)
---------------------------------------------------------------

Required: ``TATOR_DEPLOY_HOST`` (``local`` runs every step on this machine
instead of over ssh), ``TATOR_DEPLOY_BASE``, ``TATOR_DEPLOY_STATE_DIR``,
``TATOR_DEPLOY_PYTHON``, ``TATOR_DEPLOY_BACKUP_DIR``, ``TATOR_DEPLOY_UNITS``,
``TATOR_DEPLOY_HEALTH_HOST``. The script stops if one is missing.

Optional, with defaults:

* ``TATOR_DEPLOY_UPLOAD_DIR``: ``$TATOR_DEPLOY_BASE/release-uploads``.
* ``TATOR_DEPLOY_SYSTEMCTL``: ``systemctl --user``.
* ``TATOR_DEPLOY_HEALTH_URL``: ``http://127.0.0.1:8010``.
* ``TATOR_DEPLOY_HEALTH_TIMEOUT``: ``180`` seconds.
* ``TATOR_DEPLOY_MIN_FREE_MB``: ``2048`` MB of free space required.
* ``TATOR_DEPLOY_SSH_OPTS``: ``-o BatchMode=yes``.
* ``TATOR_DEPLOY_LD_LIBRARY_PATH``, ``TATOR_DEPLOY_REQUIRED_FILES``,
  ``TATOR_DEPLOY_OVERLAYS``, ``TATOR_DEPLOY_WORKBENCH_SOCKET``: empty.

These are read only when the script runs; changing them affects the next
deploy.

Backup units (``backup.env``)
-----------------------------

``TATOR_BACKUP_RECIPIENT`` (age public recipient), ``TATOR_BACKUP_DIR``
(output directory) and ``TATOR_BACKUP_KEEP`` (number of backups kept) are
passed by the backup service to ``tools/hosted_recovery.py backup`` together
with ``TATOR_HOSTED_STATE_DIR``. They take effect on the next timer run.
