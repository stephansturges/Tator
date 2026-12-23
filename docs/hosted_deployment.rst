Deploying and updating a hosted server
======================================

Hosted Tator is a self-hosted service: users sign in to a server-owned dataset,
annotators submit work, and administrators approve the canonical versions used
by analysis, training and export. Read the `workspace workflow
<hosted_workflow.rst>`_ for those roles and the `storage and recovery guide
<hosted_operations.rst>`_ before importing existing data.

Deployment acceptance requires actual GPU model behavior, restored data,
continued annotation and the final network entry point to be checked on the
chosen host. Paid-provider execution is a separate check when enabled. The steps
below are deployment instructions; local tests do not establish target acceptance.

Prepare the runtime
-------------------

Start with Python 3.11–3.13 when preparing a new control environment. Model
dependencies may constrain that choice: the CUDA deployment is being
qualified with its existing Python 3.10 CUDA environment. That is a target
configuration under test, not a claim that every tool supports Python 3.10.
Qualify the control process and each enabled model in the actual service
environment before cutover.

Use one control process, supervised model subprocesses and a private state
directory on local disk. Production startup enforces SQLite
**3.51.3 or newer**, including its WAL fix. Check the library linked to the
service's Python interpreter, not just the system ``sqlite3`` executable.
Keep the live database off NFS, SMB and synchronized folders.

The Linux/systemd example uses these paths; adapt all references together if
choosing another layout:

* ``/opt/tator``: reviewed source checkout, with its environment at ``.venv``.
* ``/var/lib/tator-hosted``: new writable state, owned by the service user,
  mode 0700. Never point this at an original dataset directory.
* ``/etc/tator``: operator-owned environment and model configuration.
* ``/srv/tator-models``: trusted, readable model sources; installed copies and
  caches are stored inside the state directory.

From the source checkout, create the environment and install the control
requirements::

    cd /opt/tator
    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements-hosted.txt
    .venv/bin/python -c 'import sqlite3; print(sqlite3.sqlite_version); assert sqlite3.sqlite_version_info >= (3, 51, 3)'
    .venv/bin/python -m pip check

Choose a Python build linked to a sufficiently recent SQLite if this check
fails. Installing Python packages does not upgrade its linked SQLite library.
The `hosted requirements <../requirements-hosted.txt>`_ include Pydantic 2,
HTTPX, Pillow, PyPNG and NumPy/SciPy. PyPNG preserves exact 16-bit PNG
transparency during working-image conversion.

These requirements cover the control process. Before enabling neural tools,
native analyses or the multistage paid-caption pipeline, install the selected
platform's full inference dependencies into that same environment. The
`general runtime requirements <../requirements.txt>`_ and `hosted model/runtime
guide <hosted_runtime.rst>`_ describe the model stacks and configuration; choose
Torch/CUDA builds for the actual host. Starting the control process does not
load models or prove that they can run.

Install ``age`` separately with the operating system's package manager and
check it with the service environment::

    .venv/bin/python -m tools.hosted_recovery check-age

Configure the service
---------------------

Create a dedicated non-login ``tator`` service user and group using the host's
account-management tools. With the example layout, install private state and
configuration files from the checkout::

    sudo install -d -o tator -g tator -m 0700 /var/lib/tator-hosted
    sudo install -d -o root -g tator -m 0750 /etc/tator
    sudo install -o root -g tator -m 0640 deployment/hosted/hosted.env.example /etc/tator/hosted.env
    sudo install -o root -g tator -m 0640 deployment/hosted/models.example.json /etc/tator/models.json

Use these copy commands for a new installation, not over an existing operator
configuration. Edit the installed files before starting the service:

* ``TATOR_HOSTED_STATE_DIR`` names the private state root.
* ``TATOR_HOSTED_ORIGIN`` is the exact browser HTTPS origin, for example
  ``https://tator.example.net``. It must have no path, query or credentials.
* ``TATOR_HOSTED_MODEL_CONFIG`` names the model-policy JSON file. The shipped
  example has no installed models and example ``cuda:0``/``cuda:1`` assignments;
  replace them with the devices and model definitions available on this host.
* Optional ``TATOR_HOSTED_PROVIDER_PRICING`` names a JSON file of verified
  provider prices and token limits; see `Paid providers`_ below.
* Optional ``TATOR_HOSTED_WORKBENCH_URL`` and ``TATOR_HOSTED_WORKBENCH_ROOT``
  enable the `admin workbench <hosted_workbench.rst>`_, a second service with
  the full original tools for administrators.

The `environment example <../deployment/hosted/hosted.env.example>`_,
`model example <../deployment/hosted/models.example.json>`_ and
`systemd unit <../deployment/hosted/tator-hosted.service>`_ must agree on paths.
The unit sets ``HF_HOME`` and ``TORCH_HOME`` below the state root, hides home
directories, and makes the filesystem read-only except for that root. If moving
state, also update those cache variables and ``ReadWritePaths``. The service
must be able to read its source, environment and trusted model files. Original
datasets do not need service write access.

Bootstrap the first administrator as the service user, from the checkout::

    sudo -u tator /opt/tator/.venv/bin/python -m tools.hosted_admin \
      --state-dir /var/lib/tator-hosted administrator

This creates the initial account and prompts twice for a password of at least
12 characters. It is a first-account bootstrap, not a password-reset command.
Keep passwords out of shell arguments and configuration examples. Later,
invite users through **People** and deliver their invitation links yourself.

Alternative: run under an existing Linux account
------------------------------------------------

The `user service <../deployment/hosted/tator-hosted-user.service>`_ runs through
``systemctl --user`` and needs no system-wide Tator service account. It uses the
login account's filesystem and GPU permissions. Keep state and configuration
private to that account, and allow its user manager to run after logout.

The example expects these paths under the service account's home:

* ``~/tator/current``: reviewed checkout and its ``.venv`` environment.
* ``~/.local/share/tator-hosted``: private state and model caches.
* ``~/.config/tator/hosted.env`` and ``models.json``: operator configuration.

A release or state directory may be reached through a symlink for the service
itself and for interactive model roots. Heavy analysis paths may not: give each
``heavy_jobs`` ``native_root`` and every ``cache_inputs`` ``path`` its real
location. Native analysis refuses a symlink anywhere in those paths, and the job
fails with ``native_root_invalid`` or ``analysis_path_invalid``.

For a new installation, create the directories, copy the configuration examples
and install the unit::

    install -d -m 0700 ~/.local/share/tator-hosted ~/.config/tator ~/.config/systemd/user
    install -m 0600 deployment/hosted/hosted.env.example ~/.config/tator/hosted.env
    install -m 0600 deployment/hosted/models.example.json ~/.config/tator/models.json
    install -m 0644 deployment/hosted/tator-hosted-user.service ~/.config/systemd/user/tator-hosted.service

Edit the environment file before starting. Set ``TATOR_HOSTED_STATE_DIR`` and
``TATOR_HOSTED_MODEL_CONFIG`` to absolute paths in this account's home; ``~`` is
not expanded in an environment file. Set the same HTTPS origin described below.
The unit's ``%h`` paths expand to the account's home. If the checkout or Python
environment lives elsewhere, change ``WorkingDirectory`` and ``ExecStart``
together. Adjust its cache variables when moving state.

Bootstrap the administrator with this account's service interpreter and state
path, without ``sudo -u tator``. A machine administrator enables persistence
once with ``sudo loginctl enable-linger SERVICE_ACCOUNT``. Verify it with
``loginctl show-user SERVICE_ACCOUNT -p Linger``; it should report ``Linger=yes``.
Then, as the service account::

    systemctl --user daemon-reload
    systemctl --user enable --now tator-hosted
    systemctl --user status tator-hosted
    journalctl --user -u tator-hosted -n 100 --no-pager

Use ``systemctl --user stop/start/restart tator-hosted`` for subsequent updates.
Choose either this user unit or the system unit, with one writable installation.
The same loopback binding, HTTPS proxy, origin checks, backup and runtime
acceptance requirements apply to both layouts. The user unit has no ``User`` or
``Group`` directive; it already runs as the account that installed it.

HTTPS and startup
-----------------

Production requires HTTPS. The supplied unit binds Uvicorn only to
``127.0.0.1:8010`` and trusts forwarded proxy headers only from loopback. Use a
local HTTPS reverse proxy; set ``TATOR_HOSTED_ORIGIN`` to its exact browser
origin. Keep authentication and application authorization enabled behind it.

For a private Tailscale deployment, with Tailscale already installed and joined
to the intended tailnet, configure Serve and use its reported HTTPS address::

    tailscale serve --bg http://127.0.0.1:8010
    tailscale serve status

Restrict tailnet access to intended users; public Funnel is unnecessary for
this private setup. See `Tailscale Serve
<https://tailscale.com/docs/reference/tailscale-cli/serve>`_. A different local
HTTPS proxy can use the same loopback upstream and exact-origin contract.

Install and start the customized unit. In the loopback health check, replace
``tator.example.net`` with the hostname from ``TATOR_HOSTED_ORIGIN``; the
application rejects other Host headers::

    sudo install -o root -g root -m 0644 deployment/hosted/tator-hosted.service /etc/systemd/system/tator-hosted.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now tator-hosted
    sudo systemctl status tator-hosted
    sudo journalctl -u tator-hosted -n 100 --no-pager
    curl --fail -H 'Host: tator.example.net' http://127.0.0.1:8010/health

Do not enable development reload or additional Uvicorn workers. The state-root
process lock rejects another live control process. ``KillMode=control-group``
stops its model subprocesses during shutdown. Keep the unit's explicit
``--forwarded-allow-ips 127.0.0.1``; a wildcard would trust arbitrary callers.

Health and readiness
--------------------

``GET /health`` is unauthenticated and returns
``{"status":"ok","mode":"hosted"}``: ``degraded`` when the state disk is low,
``unavailable`` with HTTP 503 when the database cannot be read (details for a
signed-in user and administrator are described in :doc:`hosted_operations`). Check it
through both loopback and the configured HTTPS address; a loopback request
needs the configured Host header as shown above. It proves the control
application and its database respond, not that models, encryption or a
provider are usable. There is no ``/ready`` route.

After signing in through HTTPS:

* ``GET /api/hosted/session`` checks the authenticated session.
* ``GET /api/hosted/tools/catalog?dataset_id=DATASET_ID`` and
  ``GET /api/hosted/tools/state?dataset_id=DATASET_ID`` expose the caller's tools
  and the chosen dataset's model selections. Substitute an accessible dataset
  ID. The **Tools & models** workspace provides these controls and installs
  registered model copies.
* Administrator-only ``GET /api/hosted/tools/runtime`` reports the runtime
  phase and owners. ``available`` with no owners can mean no model has loaded.

Use a disposable dataset to verify upload, editing, submission, review and
export, then invoke each enabled tool with its actual weights. Check the
service logs and resource use. Run ``check-age`` as the service user and
perform a recovery drill before relying on backups.

Migrate and cut over
--------------------

1. Inventory the source dataset, active annotation overlays, labelmap, splits,
   recipe files, fitted corrections, descriptors and model paths. Resolve
   discrepancies before accepting a migration baseline.
2. Follow the `migration guide <hosted_migration.rst>`_ to import into new hosted
   storage. Compare source/destination hashes, image/object counts, exact
   annotations, captions, class order, split/group metadata and registered
   model/recipe artifacts. Keep sources unchanged.
3. Exercise two annotators and an administrator with actual enabled model
   weights: private tool isolation, idle unload, heavy-job interruption and
   restoration, measured latency and memory use.
4. Test submit, return, approve, lost replies, stale tabs, administrator override
   and restart. Incoming work stays outside canonical analysis, training and
   export; explicit ingestion analysis uses separately captured candidates.
5. Download an encrypted backup, restore into a new private directory and
   continue an assignment after signing in again. Old cookies and leases must
   fail. Reconcile paid usage before enabling providers in the restored copy.
6. Resolve data-preservation, authorization and usability findings before
   switching the live entry point. Choose one writable installation; do not
   edit original and migrated copies concurrently.

Updates and rollback
--------------------

Before changing a live release, ask users to save or retain local drafts and
record active jobs. Stop admitting new work, let wanted jobs finish, and record
any unresolved paid requests; a server restart does not cancel remote Batch
work or establish whether an unknown paid request was charged.

Create a full encrypted backup and record its checksum, source revision and
configuration. Keep the previous release/environment available. Back up the
service unit, environment, external model-policy/pricing files and proxy setup
separately: they are not automatically included in the database/artifact
archive. Follow `backup and restore <hosted_operations.rst>`_ for the drill.

Then stop the whole service before replacing source or dependencies::

    sudo systemctl stop tator-hosted
    sudo systemctl is-active tator-hosted

For the user-service layout, use ``systemctl --user`` without ``sudo`` instead.

Deploy the reviewed release, install its requirements (including changes to
``requirements-hosted.txt``), and repeat the interpreter/SQLite and ``pip check``
checks. Retain the same state root for a compatible upgrade. Compare shipped
examples with operator configuration instead of overwriting it. Reload systemd
if its unit changed, start the service, and repeat health, login, a small
annotation/export workflow and the enabled tool checks before reopening work.

Do not point older code at a database changed by an incompatible release. For
rollback after the schema-2 upgrade, stop new writes and capture the newest
recoverable state from the target. Restore it into a new root using the same
schema-2 release on the recovery host, including work saved after cutover. Do not
run the former schema-1 application against it. If the target's latest state
cannot be recovered, keep the rollback blocked rather than reopen a stale
pre-cutover copy.

Update all service state/cache paths, preserve the current root and qualify the
recovery host's tools before reopening one writable installation. Restored
sessions and leases are invalidated; paid providers remain paused pending
reconciliation.
Archive through the workspace and reclaim only eligible unused objects through
its retention checks; never delete source directories to make room for cutover.

Redeploy
--------

For a server laid out as ``<base>/releases/<name>`` with a ``current`` symlink
that the units start from, two scripts redeploy a commit from the operator's
machine. Build the release from tracked files only; the same commit always gives
the same tarball and a ``sha256sum -c`` manifest beside it::

    deployment/hosted/build_release.sh <commit> ~/tator-releases

Raise the number in the tracked file ``VERSION`` and commit it before building
each new release. ``git archive`` writes the full commit and its date into
``RELEASE_COMMIT`` (the ``export-subst`` attribute in ``.gitattributes``), so a
release knows its own build; administrators see both in the workspace, and open
pages use the build to ask for a reload (:doc:`hosted_operations`). A source
checkout keeps the placeholder and shows *development*.

A release holds tracked files only, so the Python environment must live
outside the releases (for example ``<base>/runtime/venv``): point
``TATOR_DEPLOY_PYTHON`` and each unit's ``ExecStart`` at it. The example units
start ``current/.venv/bin/python``, which fits a source checkout with its own
environment; change that line when the server uses releases, or the service
will not start after the first redeploy.

Copy `deploy.env.example <../deployment/hosted/deploy.env.example>`_ outside the
repository and fill in the server, its directories, the units, the health-check
hostname, required model files and untracked directories copied into each
release (the SAM3 runtime under ``sam3/``). Then::

    deployment/hosted/deploy.sh --env my-deploy.env --dry-run ~/tator-releases/release-<name>.tar.gz
    deployment/hosted/deploy.sh --env my-deploy.env ~/tator-releases/release-<name>.tar.gz

``--dry-run`` only reads: disk space for the release and the database backup,
model files, units, SQLite version of the service interpreter, and whether the
release is already present and identical. The preflight refuses a release whose
``VERSION`` equals the live release's while the commit differs: raise the
number, commit it and build again. Deploying the same commit again, a live
release without ``VERSION``, ``--rollback`` and ``--restart`` are not affected.
A deploy then uploads the tarball,
takes an online database backup with the SQLite backup API and checks its
integrity, unpacks beside the live releases and checks every file against the
manifest, imports the release once, switches ``current`` with one atomic rename,
restarts the units in the listed order and checks ``/health``, the workspace page
at ``/``, ``/workbench`` (303 when signed out) and the workbench socket. Any
failed check stops the deploy before the switch; failed health checks after the
switch put ``current`` back and restart the previous release. The last lines
print the rollback command (``--rollback <previous>``). A ``degraded`` health
answer (the state disk is low) is printed as a warning and does not stop the
deploy. ``--no-restart`` switches
without touching the units; ``--restart`` later starts them in order and waits
for the same checks, without changing the release. The automatic switch back
happens only in a deploy or ``--rollback`` that restarts the units itself: if
the checks fail after a separate ``--restart``, nothing is switched back, so run
the printed ``--rollback <previous>`` command. ``--verify`` only checks.

The units keep retrying after a crash (``StartLimitIntervalSec=0``) and log with
the identifiers ``tator-hosted`` and ``tator-workbench`` (``journalctl -t
tator-hosted``). Journal size is set host-wide in ``journald.conf``.

Apply a pruned selection
------------------------

A selection computed elsewhere (for example a pruning run with its train, val
and test lists) is applied with an operator command that matches images by file
name. The manifest is JSON::

    {"format": "tator-selection-v1", "name": "pruned-2026",
     "keep":   [{"name": "a.jpg", "split": "train"}, {"name": "b.jpg", "split": "val"}],
     "remove": [{"name": "c.jpg", "reason": "duplicate of a.jpg"}]}

Run it on the server with the service interpreter. Without ``--apply`` it only
reads the database and reports matched, missing and ambiguous names, images
already archived, open in an editor or not confirmed, images not in the
manifest, capture groups that the new splits would separate, and the split
counts before and after::

    python -m tools.hosted_apply_selection --state-dir STATE --dataset DATASET_ID --manifest selection.json
    python -m tools.hosted_apply_selection --state-dir STATE --dataset DATASET_ID --manifest selection.json \
      --apply --admin ADMIN_USERNAME --backup-dir BACKUPS --report applied.json --expect-revision N

``--apply`` takes a database backup first (or accepts ``--backup-file``), then
archives each removed confirmed image and sets the kept images' splits through
the store's own archive and split operations, so history events and receipts
are written as for the web interface. It refuses names that match several
images (``--ambiguous skip|all`` resolves them, ``--match exact|stem`` changes
the comparison), missing names (``--allow-missing``), open editors and split
capture groups. ``--expect-revision N`` (the revision the dry run printed)
refuses when the dataset changed since it was reviewed; use it whenever the
service is running. The report file is reserved before anything changes.
Running the command again changes nothing already in place and finishes a run
that stopped partway. Archived images can be restored one by one from
**Export & recovery**, or all together with
``--undo applied.json --admin ADMIN_USERNAME --backup-dir BACKUPS``. The undo
restores every image this selection archived, also those of a run that stopped
partway and was finished by a second run, and puts back the previous splits of
images nobody changed since. A run that stopped partway can also be undone
from its own unfinished report file: it names the dataset and the selection,
so the images archived so far are restored (splits are only set at the end of
a run, so there are none to put back). An interrupted run releases its own
reservation on the image it was archiving, so the next run is not refused. If
the backup cannot be written or fails its check, its partial file is removed
and nothing is changed.

Paid providers
--------------

Provider keys are write-only through the administrator API and stored in the
private database. They are not independently encrypted on disk: the service
account and machine administrator can read them. Protect the live volume and
permissions; full recovery archives are age-encrypted. Configuration responses
never return stored credentials. Local Qwen does not use a provider budget.

Set ``TATOR_HOSTED_PROVIDER_PRICING`` to the **path** of an operator-owned JSON
file keyed by permitted model ID. Each entry requires integer
``input_microdollars_per_million``, ``cached_input_microdollars_per_million``,
``output_microdollars_per_million``, ``input_token_ceiling`` and
``max_output_tokens``. Use current provider rates and actual model limits;
unpriced models cannot dispatch. Remote Batch also requires a separate
``batch`` object with those five verified Batch rate/limit fields. Optional
``image_details`` lists allowed image-detail values; ``original`` must be
explicitly included to be available.

Reservations serialize against a UTC monthly budget in millionths of USD.
Unknown outcomes retain their reservation; underestimated usage pauses further
paid calls. These are application reservations, not a provider-enforced cap.
Review and reconcile bills through the provider calls API, including terminal Batch
requests whose output collection failed. Restore pauses providers because a
backup may predate external charges.

The gateway reads protected immutable images, disables automatic transport
retries, redirects and environment proxies, and never resends an exact request
with an unknown outcome. Local caption jobs use the metered multistage pipeline;
Remote Batch uses a separate combined caption/QA recipe. Results require human
application. See `provider admission, billing and recovery
<hosted_runtime.rst>`_ for the detailed contracts.
