Hosted storage, backups and recovery
====================================

The administrator's **Export & recovery** workspace has three distinct uses:

* **Dataset export** produces an interchange ZIP of confirmed canonical data.
  It does not contain accounts, assignments or Incoming work.
* **Full recovery backup** captures database state and referenced artifacts in
  an encrypted archive, including work in progress and retained history.
* **Archive/restore** changes image or dataset membership while preserving
  media and annotation history. Physical deletion is a separate operation.

Use the `deployment guide <hosted_deployment.rst>`_ for installation and release
updates, and the `migration guide <hosted_migration.rst>`_ for importing an
existing dataset. Backups cover registered artifacts; they do not automatically
capture every external legacy model or configuration file. The application
and recovery CLI use the schema-aware reference enumerator and restore hook
below by default.

Only server-acknowledged work is in the archive. Unsent edits and recovery
journals stored in a user's browser are not part of a server backup; resolve or
retain them separately before maintenance.

Preview thumbnails in the browse grids live under ``derived/thumbnails`` in the
state directory. They are small JPEG copies made from each image's working
view, which the canvas also uses: in the background when an image is uploaded,
one at a time, and otherwise on first view (for example after a migration
import). They are a disposable cache: backups
skip them, deleting the directory only means they are regenerated, and they
never change originals or annotations. Browsers may keep a thumbnail privately
for a week without asking again, because an image's pixels never change; full images remain
``no-store``.

Run the CLI examples from the matching source checkout with the service's
Python environment (for example, ``/opt/tator/.venv/bin/python`` in place of
``python``). They do not load the systemd environment file automatically.

Encrypted full recovery backup
------------------------------

``create_encrypted_backup`` uses SQLite's backup operation, then enumerates
immutable references from that captured database. Both steps and creation of
hard-link pins occur while holding the artifact reference/GC lock. The lock is
released before the integrity check, hashing and encryption, so uploads and
approvals wait only for the capture (seconds), not for the whole archive. The
database is copied in one step: one read snapshot, which in WAL mode never
blocks saves. Every pinned file is hashed once while the archive is written; a
mismatch fails the backup and nothing is published. Removing a subsequently
unreferenced store entry cannot remove a pinned backup input. Temporary pins
are released after success or failure.

The archive contains a versioned manifest, the consistent SQLite database and
the exact referenced artifacts. File I/O and tar encryption are streamed. The
destination appears only after the encrypted output has completed and been
fsynced. Existing destination files are never overwritten.

Encryption requires an installed ``age`` executable and an explicit public
recipient. There is no plaintext full-backup fallback. Keep the private age
identity on a separate trusted recovery machine; it is not copied into the
archive or submitted to the web application. The capture temporarily contains
plaintext SQLite and hard-link pins inside private
server staging. Normal completion/failure removes that staging; a process crash
can leave private staging for operator inspection and cleanup. Disk encryption
and access controls still apply to the running server and temporary capture.
The command-line flags and streaming convention follow the
`official age documentation <https://github.com/FiloSottile/age#usage>`_.

Before the first backup:

1. Install ``age`` and use ``age-keygen`` on the trusted recovery machine to
   create an identity file. Keep that private file separate from the server
   and backups. In a private directory, create the key once and print its public
   recipient::

       age-keygen -o /secure/recovery/identity.txt
       age-keygen -y /secure/recovery/identity.txt

   Supply only the resulting public ``age1...`` recipient to the browser.
2. Install the service release's `hosted requirements
   <../requirements-hosted.txt>`_ and run the following checks from its checkout
   with the service's Python environment and filesystem permissions::

       python -m tools.hosted_recovery --help
       python -m tools.hosted_recovery check-age

3. In **Export & recovery**, create a full backup using the public recipient,
   wait for completion, and download the encrypted file to separate storage.
   Leave room for the temporary database snapshot and encrypted output.

For operator automation, the equivalent CLI creates a new archive and prints
its result as JSON. Choose a private existing output directory writable by the
operator and a filename that does not already exist::

    python -m tools.hosted_recovery backup \
      --database /var/lib/tator-hosted/hosted.sqlite3 \
      --artifacts /var/lib/tator-hosted/artifacts \
      --output /var/backups/tator/tator-YYYYMMDD.age \
      --recipient AGE_PUBLIC_RECIPIENT

The CLI can capture a consistent running installation using the same reference
lock and SQLite backup operation as the web application. It does not stop the
service or prevent later edits. Do not replace this with a plain copy of a
live ``hosted.sqlite3`` file; committed data can also be in its WAL.

The default ``recovery_artifact_references(connection)`` receives the captured SQLite
connection. It must enumerate all durable media and registered custom-weight,
configuration and other required artifact references, including retained
history. Supported values are ``ArtifactRef``, digest strings, or rows with
``sha256`` and ``size_bytes``. It must not query the live database. A backup that
enumerates media only is not evidence that unregistered external model/config
files are recoverable. Register those files and their references first.
Trusted operators can override the callbacks with ``--references`` or
``--restore-hook`` using an importable ``module:function``. The normal hosted
flow does not require an override.

Record the archive's SHA-256, creation time, source revision and expected
installation. Keep the previous known-good backup until a newer one has passed
a restore drill. Back up the service unit, environment, external model/pricing
JSON and proxy configuration separately; record how to reinstall the matching
code and dependencies. Keep secrets in protected storage. A successful download
alone does not prove recoverability: test decryption and continued work.

Scheduled backups
-----------------

``deployment/hosted/`` has a daily systemd timer for the backup CLI:
``tator-hosted-backup.service`` (system installation),
``tator-hosted-backup-user.service`` (user installation; install it under the
name ``tator-hosted-backup.service``), ``tator-hosted-backup.timer`` and
``backup.env.example``. The service runs beside the live server, as the same
user, at low CPU and disk priority, and does not stop anything. Annotators keep
working: saves never wait, and uploads and approvals wait only for the short
capture (the database copy plus one hard link per referenced file).

1. Create a private archive directory, preferably on another disk than the
   state directory, owned by the service user::

       sudo install -d -o tator -g tator -m 0700 /var/backups/tator

2. Copy ``backup.env.example`` to ``/etc/tator/backup.env`` (``root:tator``,
   ``0640``) and set the public ``age1...`` recipient, the directory and the
   number of archives to keep. The private identity stays off the server.
3. Install and start the timer, then run one backup by hand and read its
   result::

       sudo install -m 0644 deployment/hosted/tator-hosted-backup.service deployment/hosted/tator-hosted-backup.timer /etc/systemd/system/
       sudo systemctl daemon-reload
       sudo systemctl enable --now tator-hosted-backup.timer
       sudo systemctl start tator-hosted-backup.service
       journalctl -u tator-hosted-backup.service -n 5
       systemctl list-timers tator-hosted-backup.timer

   For a user installation use ``~/.config/systemd/user``,
   ``~/.config/tator/backup.env`` and ``systemctl --user``; keep lingering
   enabled so the timer runs while nobody is signed in.

Each run writes ``tator-hosted-<UTC time>.age`` with ``--output-dir`` and,
with ``--keep N``, then removes older ``tator-hosted-*.age`` files in that
directory so the newest N remain. It removes nothing else, and nothing at all
when the backup failed. A failed run leaves the unit failed in
``systemctl --failed``; watch for it. ``Persistent=true`` runs a missed backup
at the next boot.

Room needed: the capture stages a copy of the database under
``artifacts/.staging`` on the state disk, and the archive is about the size of
the database plus the referenced artifacts. A crash during a backup can leave
a ``backup-*`` directory in ``artifacts/.staging``; it holds only a database
copy and hard links and may be deleted when no backup is running.

The archive directory is not off-site. Copy archives to separate storage on
your own schedule, and restore one into an empty directory now and then (see
below) to prove that they work.

Incremental copy on another machine
-----------------------------------

A full archive holds every image again each time, and needs that much free
space on the server while it is written. When neither the server nor the
machine that keeps the copy has room for two full archives, pull an
incremental copy instead. ``tools/hosted_backup_pull.py`` runs on the other
machine (standard library only, Python 3.9 or later, so the macOS system Python
will do). Each run:

1. runs ``python -m tools.hosted_recovery snapshot`` on the server over SSH.
   The snapshot is a consistent database copy plus hard links to exactly the
   files it references, taken under the same artifact lock as a backup, so it
   costs one database copy of disk space on the server;
2. copies only the files the machine does not have yet, as tar over SSH, and
   checks each file's SHA-256 against its name as it arrives;
3. copies the database gzip-compressed, checks its size and SHA-256 against the
   snapshot's manifest, then removes the snapshot from the server;
4. keeps the newest ``TATOR_PULL_KEEP`` snapshots and deletes files that no
   kept snapshot needs, and writes ``status.json``.

The copy (``blobs/<sha256>`` once each, ``snapshots/<name>/manifest.json`` and
``database.sqlite3.gz``) is **not encrypted**: keep it on an encrypted disk
such as a FileVault volume. An interrupted run keeps the files it finished; the
next run carries on. A failed run writes the error to ``status.json`` and, on
macOS, shows a notification.

Set it up on the machine that keeps the copy:

#. The machine must reach the server with ``ssh -o BatchMode=yes`` (a key, no
   prompt). Create an existing folder for snapshots on the server, on the same
   filesystem as the state.
#. Copy ``deployment/hosted/backup-pull.env.example`` to
   ``~/.config/tator/backup-pull.env`` and fill it in.
#. Run once by hand. The first run copies everything, so it takes a while; it
   refuses to start without room for the new files plus a margin::

       python3 tools/hosted_backup_pull.py run --config ~/.config/tator/backup-pull.env

#. Schedule it daily (macOS launchd; the tool copies itself into the copy's
   ``.tool`` folder and logs to ``pull.log`` there). A Mac that was asleep at
   that time runs it when it wakes::

       python3 tools/hosted_backup_pull.py install-schedule --at 03:30 --config ~/.config/tator/backup-pull.env
       python3 tools/hosted_backup_pull.py status --config ~/.config/tator/backup-pull.env

To restore, run this from a checkout on the machine that holds the copy, or on
a server you copied the folder to. It runs the same checks, authority reset and
publication as an archive restore::

    python -m tools.hosted_recovery restore-mirror \
      --mirror ~/TatorBackups --snapshot tator-snapshot-YYYYMMDDTHHMMSSZ \
      --destination /new/empty/state-root

Restore into an empty destination
---------------------------------

Stop or isolate the destination application. The restore operation does not
stop services or enter maintenance mode itself. Restore only into an absent or
empty root, on a local filesystem. Use the matching code/dependencies on the
trusted recovery machine where the private identity is available::

    python -m tools.hosted_recovery restore \
      --archive /recovery/tator-YYYYMMDD.age \
      --destination /recovery/tator-restored \
      --identity /secure/recovery/identity.txt

Use the default database filename when restoring for the hosted application.
The optional ``--database-name`` is for package/operator integrations; the web
service expects ``hosted.sqlite3`` under its configured state root.

If another verified immutable artifact store already exists on the destination
filesystem, add ``--reuse-artifacts /existing/state/artifacts`` to avoid keeping
a second permanent copy of identical image and model bytes. The option accepts
an existing real artifact-store directory; it does not create a missing cache.
Each matching blob is hash/size verified under the cache lock and hard-linked
into the private restore stage. Missing cache entries are restored normally.
A corrupt cache entry, symlink or cross-filesystem link failure stops recovery;
none is silently treated as a cache miss. Cache bytes are never overwritten.

Reuse still decrypts, reads, temporarily writes and verifies every archive
member, and checks the final encryption authentication before publication. It
does not turn a full backup into a database-only restore. Allow space for the
database, blobs missing from the cache, and at least the largest individual
archive blob as temporary scratch. Deleting a cache directory later does not
remove the restored hard links. The Python API exposes the same optional
``artifact_cache=ArtifactStore(existing_root)`` argument; omitting it retains
the normal independent-copy restore.

Decryption, archive member validation, SHA-256 verification and SQLite integrity
checks complete in a private staging root. Traversal paths, symlinks, hard-link
members, duplicate members, unexpected files, missing files and oversized
declared contents are rejected. Limits are configurable with ``RestoreLimits``
for package callers; the defaults cap the manifest at 32 MiB, members at one
million, individual files at 1 TiB and total captured content at 8 TiB.

A captured schema-1 hosted database is upgraded to schema 2 before the restore
hook opens its transaction. The same migration runs at normal startup; it
preserves IDs and history, links assignments to tranches, validates foreign
keys and normalizes archived nonconfirmed ownership. Test the upgrade on a copy
first. Recovery uses a schema-2 application; old schema-1 binaries reject the
upgraded state. See `Named annotation tranches <hosted_tranches.rst>`_.

The required ``restore_hook(connection, manifest)`` runs before publication,
inside a database transaction. The application hook must revoke sessions and
authentication links, clear editor leases, rotate the installation identity and
reconcile interrupted jobs. It preserves assignments, drafts, submissions,
confirmed history and attribution. Old browser operations must fail the new
installation fence before an old receipt can authorize a mutation.
The default hosted hook also validates secondary references for analysis files,
pruning checkpoints, caption evidence, paid-stage inputs, SALAD heads and
registered model packages. A result naming a blob absent from its registered
owner or recovery manifest prevents publication. Paid-provider accounts are
paused after restore until an administrator reconciles spending against the
provider: a recovered billing ledger may predate external charges.

The validated staged root is atomically renamed into the destination. The
default database filename is ``hosted.sqlite3`` and the artifact directory is
``artifacts``. No existing nonempty installation is overwritten. Hook or
decryption failure leaves the destination unpublished. Back up the original
installation and retain original source data until a separately approved cutover.

After a successful restore:

1. Keep the old installation stopped or isolated. Transfer the validated root
   to the chosen host if needed, without copying the private age identity.
   Ensure the restored tree is readable/writable by the service user and the
   state root has mode 0700.
2. Point the service at the new root. For the example systemd unit, update
   ``TATOR_HOSTED_STATE_DIR``, ``ReadWritePaths``, ``HF_HOME`` and ``TORCH_HOME``
   together. Restore external configuration and verify model-source paths.
3. Start one control process, check ``/health``, sign in again and inspect
   assignments, versions, archived membership and registered tools. Old
   sessions and editor leases are intentionally invalid.
4. Continue a small existing assignment, save it, submit/review it and export a
   confirmed image. Verify any enabled model on that host. Inspect interrupted
   jobs and paid calls before resuming them; never create a replacement paid
   request merely because a reply was lost.
5. Reconcile provider spending before enabling paid accounts. Keep the old root
   and backups until any work newer than the recovered snapshot is accounted
   for; do not operate both copies as writable production installations.

Running for months
------------------

The hosted service is meant to run unattended for months. One maintenance
thread starts and stops with the application (``services/hosted/maintenance.py``).
It wakes every five minutes (``TATOR_HOSTED_MAINTENANCE_SECONDS``; ``0`` turns
it off), does small independent chores and logs a line only when it removed
something, failed or took more than five seconds. Requests never wait for it.

* **Database.** A passive WAL checkpoint (it never waits for readers and never
  blocks a save); writers trim the log to 64 MiB after each complete
  checkpoint. ``PRAGMA optimize`` runs at the first sweep and every six hours.
* **Expired records.** Sign-in sessions a day past expiry, login attempts
  older than a day and editor leases expired for an hour. Invitation links
  stay (one per person at most, so an unaccepted invitation keeps showing as
  expired). Annotation versions, submissions,
  reviews, receipts, events and snapshots are history and are never removed.
* **Leftover files.** Artifact staging files and materialized export downloads
  older than a day, half-written thumbnails, thumbnails of an earlier
  rendering version, and recovery backup downloads after seven days
  (``TATOR_HOSTED_RECOVERY_DOWNLOAD_DAYS``): download a recovery backup and
  keep it elsewhere; the server copy is only a staging file.
* **Prepared exports.** The archive of a dataset export is kept so its
  download can be retried; for a large dataset that is tens of gigabytes each.
  It is removed after fourteen days (``TATOR_HOSTED_EXPORT_DAYS``; ``0`` keeps
  every archive). The export stays listed as history, and its download then
  says to prepare the export again.
* **Server job workspaces.** Each heavy job copies its images and models into a
  ``native-*`` workspace under the job's ``native_root``. Published results
  are kept in the artifact store, so a workspace is removed once nothing was
  written in it for three days (``TATOR_HOSTED_WORKSPACE_DAYS``) and no job
  from that root is still running or publishing.

**Thumbnails.** An image added through the browser gets its grid thumbnail
while it uploads. An image added by a migration import gets it in the
background after the service starts: one thumbnail at a time, in the order the
grid shows the images, so the first scroll through a large imported dataset
does not wait for them. ``TATOR_HOSTED_THUMBNAIL_WARMUP=0`` turns this off;
thumbnails are then made when an image is first shown.

**Free disk.** ``TATOR_HOSTED_DISK_RESERVE_GB`` (default 5) is kept free on
the state directory's disk for saving annotations. Inside the reserve, image
uploads, requests larger than 32 MiB and new server jobs are refused with
``507 disk_space_low`` and a sentence; saving, submitting and reviewing keep
working. Below twice the reserve the log warns, ``/health`` reports
``degraded`` and the admin workspace shows administrators one line with the
free space and the reserve (checked when the workspace loads and when its
window gets the focus). If the disk does fill, a save that cannot be written is rolled
back and answered with ``507 disk_full`` and ``commit_outcome:
not_committed``, so the browser keeps the unsaved work. A busy database answers
``503 database_busy`` with ``Retry-After`` instead of a bare server error.

**Health.** ``GET /health`` costs one database read and a cached disk check.
Anyone gets ``{"status": "ok" | "degraded" | "unavailable", "mode": "hosted"}``
(HTTP 503 when the database cannot be read). Any signed-in user also gets
``checks``: ``database``, ``disk``, ``memory`` (warning below 1 GB of free
RAM) and ``assist``, each ``ok`` or ``warning`` with a plain-language
``detail``, and ``release``: the ``version`` number, the ``build`` (the full
commit, ``null`` in a source checkout) and the ``label`` shown to
administrators. ``assist`` warns when the model workers' last attempt failed, while
a server job uses the GPU (assisted tools are paused until it ends), or
when other programs leave less than ``TATOR_HOSTED_GPU_MIN_FREE_MB`` (default
6144) free on every GPU the service can see; its own workers count as free.
GPU memory is read with ``nvidia-smi`` every 15 seconds at most, and a host
without it reports nothing. A signed-in administrator also gets database and
WAL size, free disk and reserve, the last maintenance run, the model worker
runtime state and the GPU figures.

**Health indicator.** Every signed-in page polls ``/health`` every 10 seconds
(every 3 seconds while it gets no answer) and shows a pill: in the workspace
header, and above the save state in the annotation panel. Click it for the
details. It is green when all is well. It turns amber for an assist, memory or disk warning,
an answer slower than 3 seconds, or an open image with changes that have not
reached the server for 20 seconds (with the reason, for example an
assistance tool still running, since autosave waits for it). It turns red
when the device is offline, two checks in a row get no answer or a 503, or
changes have not been saved for a minute. When the annotation panel is
minimized it shows only the dot, unless the state is red.

The pages the server sends name the build that served them. While ``/health``
reports another one, after an update or a rollback, the pill turns blue with
**New version available: please reload** (any problem above comes first) and a
note with **Reload** and **Later** appears once per build. On the canvas
**Reload** saves the open image and hands back its editing reservation first,
and refuses when that fails, while a tool runs, or when the server does not
answer; in the workspace it refuses during an image import. Nothing reloads by
itself. Nothing is shown when either side is a source checkout, while the
server does not answer, or when a reload for that build was already tried and an
old page came back. HTML is sent with ``Cache-Control: no-store`` and scripts
with ``no-cache`` and an ``ETag``, so a reload fetches the new release; a proxy
in front must not override those headers.

**Concurrency.** The service is one Uvicorn process. Database connections are
reused per thread, and writers of that process queue on an in-process lock
before SQLite's own lock, so short saves do not sleep in SQLite's busy
handler behind each other. Reading an image already viewed once, and pinning
images for a server job, no longer take the shared artifact lock; that lock is
held only to link a file or commit a reference. Durability is unchanged
(``synchronous=FULL``).

**Stopping and restarting.** A normal stop lets requests in flight finish,
stops the maintenance thread and model workers, and leaves editor leases to
expire (two minutes). After a crash or ``kill -9`` nothing needs manual
repair: SQLite recovers its log, the state and artifact locks are released
with the process, interrupted heavy-job pins are removed when tools next start,
and the maintenance thread removes half-written staging files and thumbnails.
Leases and sessions use the wall clock: if the clock jumps forward, open
editors reacquire their lease; if it jumps back, a lease can last longer by
that amount.

**Jobs across a restart.** At startup the server closes what the previous
process left running, and starts none of it again:

* Image captions and dataset caption runs end as ``interrupted`` and keep their
  finished captions. A person resumes them.
* A remote caption batch that was not sent yet ends as ``interrupted`` and its
  reserved budget is freed. A batch the provider already has is still collected.
  One that was being sent at that moment is ``submission_unknown``: check it
  with the provider.
* Data Quality Explorer, pruning, ingestion and training jobs end as
  ``interrupted``. A job whose result was already computed still publishes it.
* Exports and recovery backups run inside their request. A restart ends the
  request; start the export again.

The release before 1.1.0 resumed such caption runs by itself. Before a rollback
to it, cancel the interrupted caption runs that should stay stopped.

**Failed jobs.** Administrators see **Failed jobs** with a count in the
administrator strip of the workspace and the annotation page. It lists jobs
that failed or were stopped by a restart, with the time, the reason and who
started them, until **Dismiss**. A dismissed job that is resumed and fails again
is listed again. Cancelled jobs are not listed, nor image captions that ended
because the image was edited or handed on. Annotators never see the list. **Open** shows the job; a caption run or remote batch opens only for the
administrator who started it. The page asks for the list once a minute. The list
is read from the job tables; the ``hosted_job_dismissals`` table only holds what
was dismissed. Jobs of the separate workbench service are not included.

Storage reclamation
-------------------

Archive and restore preserve immutable annotation history and its media. The
archive storage view explains those references and the minimum 30-day retention
period; it does not promise that retained images become deletable on day 30.
Archive purge currently refuses while that history remains referenced.

The **Unused storage** section in **Export & recovery** scans stored artifacts
in pages and shows which unreferenced files have passed retention. Preview the
eligible files, inspect their total logical size, then explicitly confirm
deletion. The administrator-only HTTP routes use ``discover_orphans``,
``preview_orphan_purge`` and ``purge_orphans``. The deletion command binds an
exact preview, checks references again and journals per-file outcomes for
interruption recovery. A lost reply leaves **Check cleanup result** available
for the same command. Referenced images and model files remain protected.

Canonical dataset exports
-------------------------

``create_canonical_zip`` is separate from recovery backup. Its caller supplies a
frozen canonical snapshot as explicit ``ExportEntry`` objects: safe archive
paths plus either immutable ``ArtifactRef`` values or version-bound annotation
and labelmap bytes. It never discovers membership by walking a live directory.
The caller enforces administrator authorization and confirmed-only membership.
An ordinary dataset ZIP excludes account state, Incoming work and server
recovery history and cannot replace a full encrypted recovery backup.

Images are stored in the archive as they are (they are compressed already);
labels and text are deflated. Preparing an export writes the archive once and
holds the shared artifact lock only to record it. The download announces its
size, starts at once and is checked against the archive's hash while it is
sent: a damaged archive ends as a failed download, never as a complete-looking
file. Preparing the export of a large dataset
took about ten minutes in one request on a loaded development machine.

Encoded media and immutable working views
-----------------------------------------

All hosted consumers use the original encoded pixel grid. Admission and native
decoding share a 256 MiB input limit and a 64 million decoded-pixel limit, perform
a full decode, and do not resize. EXIF orientation is suppressed before loading
pixels, including TIFF's implicit rotation. Multi-frame inputs use their first
frame as a static image. Source artifacts are never rewritten.

The current working-pixel policy is ``encoded-rgb8-white-v2``. Opaque, single-frame
8-bit RGB or grayscale JPEG, PNG and WebP retain their source bytes when they have
no orientation or color-display transforms. Other inputs receive a metadata-free
RGB PNG: transparency is composited onto white, and unsigned 16-bit samples use
their high byte (divide by 256 and round down), without contrast stretching.
PNG sample depth is checked in the encoded header, because a decoder can expose
16-bit RGB as ordinary RGB. No conversion changes the encoded dimensions.
For a 16-bit PNG with a transparent-color key, the small ``pypng`` dependency
compares the original samples before conversion. Adjacent colors that reduce to
the same 8-bit value are not incorrectly treated as transparent. A missing
decoder returns ``media_decoder_unavailable`` (503); it never substitutes a
different conversion or changes the original file.

``hosted_media_views`` permanently maps each source digest and policy to its
working digest, dimensions and format. Existing ``encoded-rgb-v1`` views remain
immutable alongside v2 views; the coordinate-provenance policy is separate from
this pixel-conversion policy. Both original and working artifacts are
registered for backup, restore validation and orphan-retention protection.
Authenticated original downloads continue to return the original bytes.
Admission verifies that the working representation can be encoded, but registers
its immutable view only when first consumed. Failed label validation or class
version checks leave no permanent media-view references; unadmitted source blobs
remain subject to the ordinary orphan retention policy.

``hosted-snapshot.json`` remains an immutable record of source identities.
Exports and native materializations add ``hosted-media.json`` with the policy,
encoded coordinate space and an ``images`` mapping keyed by hosted image ID.
Each item names the exported relative path, actual working SHA-256 and size,
original source SHA-256 and size, dimensions, format and original orientation.
Native analyses validate the working hash and retain the source hash separately;
cache identity therefore describes the bytes actually consumed. Existing
snapshots and committed export receipts are not rewritten. An export retry
continues to deliver its already retained ZIP.

New analysis and caption work captures its working descriptor before execution.
Materialization verifies and copies those exact bytes; it does not decode them
again under a newer conversion policy. Historical analysis media and thumbnails
use that analysis's retained inputs. A new analysis of an older source snapshot
can capture v2 views without changing the old analysis.

Unfinished local work with an incompatible or unidentified older pixel policy
stops with ``media_policy_upgrade_required``. Retained evidence remains available;
start a new operation to use current views. Compatible, explicitly captured old
bytes can continue unchanged. Paid requests already sent retain their original
inputs and accounting and are never resent merely to upgrade their pixels.

Immutable objects
-----------------

``services.hosted.artifacts.ArtifactStore`` stores objects by their SHA-256
digest under ``blobs/sha256/<first-two-characters>/<digest>``. Media and custom
artifact bytes can share this store. Annotation versions may remain in SQLite.
Public routes must authorize dataset-image membership before reading an object;
knowing its digest does not grant access.

``put_stream`` copies in bounded chunks to a private temporary file, checks any
expected size/hash, flushes and fsyncs it, then publishes using an atomic hard
link that cannot overwrite an existing object. Its directory entry is fsynced
before returning. Existing matching objects are verified rather than replaced.
``put_file`` is an administrative import interface: it reads the source without
following a final symlink and never changes the original file. Remote clients
must not be given arbitrary server-path access through this interface.

Reference creation and removal have one lock order::

    with artifacts.exclusive():
        reference = artifacts.put_stream(upload)
        with store.transaction() as connection:
            # Record this exact reference in SQLite.
            ...

The lock is shared across threads and processes using this store root. Acquire
it before beginning a SQLite write transaction. Garbage collection uses the
same lock and checks references while holding it. The low-level
``delete_unreferenced`` primitive does not implement administrator authorization,
the minimum 30-day recovery period, or purge previews: those policies must be
satisfied by the caller before using it. This is not a user-facing deletion API.

Verification boundaries
-----------------------

The focused tests compose real SQLite snapshots, immutable files, reference
pinning, integrity/path validation, restore hooks and frozen ZIP contents.
Most composition tests explicitly inject a noncryptographic archive transport;
they do not demonstrate encryption. A separate test invokes real ``age`` and
``age-keygen`` when installed and otherwise skips. Production availability checks
fail if age cannot execute. Target-machine backup/download/restore and continued
annotation acceptance remain separate deployment checks.

Native CUDA feature producers
-----------------------------

The SAM3 analysis descriptor uses three 256-channel tracker feature maps.
The native bridge captures the first two maps before the mask decoder reduces
them to 32 and 64 channels. It retains the predictor's existing no-memory
embedding on the third map exactly once. Interactive mask prediction continues
to use its ordinary projected maps. The pooled descriptor stays 768-dimensional;
it is not padded or replaced with the decoder's smaller feature tensors.

Native producer identities include checkpoint and tokenizer hashes, exact SAM3
source hashes, the shared pooling implementation and numerical library versions.
Loaded functions must match the final corresponding definition in those source
files, including on Python 3.10. Lazy imports do not change an otherwise identical
producer. A deployment without Git metadata may include ``tator-source.json``
beside the vendored ``sam3/`` package, recording ``base_revision`` and a complete
``python_source_sha256`` mapping of paths such as ``sam3/model_builder.py``.
The source hashes are checked on use. The base commit provides context; local
modifications remain part of the exact hashed implementation.

Moving SAM3 pooling into the shared helper changes its MLX producer identity
once. Historical vectors and reports remain intact, but that older identity
does not authorize reuse under the new producer. The original trained SALAD
heads remain unchanged. Native CUDA and MLX identities also remain distinct;
numerical similarity alone does not permit relabeling an old raw cache.

Verified native DINOv3 and C-RADIO package directories can be supplied through
``DINOV3_TORCH_MODEL_ROOT`` and ``CRADIO_TORCH_MODEL_ROOT`` in the trusted heavy-job
configuration. Their files must be listed in the verified model inputs.
DINOv3 retains the established PIL resizing and ImageNet scaling. C-RADIO
retains the crop geometry and scene-resolution policy and loads the complete
pinned executable package. Qualify these producers with the original SALAD
heads, frozen images, mask/descriptor comparisons and nearest-neighbor checks.
Passing an import or a synthetic bridge test is not evidence of native model
parity. Point, box, text and PCS inference remain separate runtime checks.

Native SAM3 inference uses the assigned CUDA device explicitly, including its
auxiliary caches and mask postprocessing, and runs in float32. The adapter
balances the native tracker's constructor-owned BF16 autocast context so it
cannot change the precision of later classifier or embedding work.
Native producer identities also record CUDA matmul and cuDNN TF32 settings:
float32 tensors alone do not specify the arithmetic used by a CUDA kernel.
Changing these settings creates a different producer identity and prevents
reuse of descriptors computed under the previous math policy.

The historical MLX descriptor used different vision geometry from upstream
native SAM3: LayerNorm epsilon 1e-6 instead of 1e-5, and unscaled positional
frequencies in the four global attention blocks. It also described a box with
two corner tokens; native SAM3 adds a third padding token. The native analysis
adapter reproduces this geometry and the two-token box prompt only on its
freshly loaded, dedicated descriptor model, under the explicit
``historical_mlx_descriptor_v1`` producer profile. It validates the expected
1008-pixel, 14-pixel-patch architecture and exact padding token before removing
it for a single-box descriptor request. Unknown structures are rejected, and
mask selection still uses the highest predicted score. The original checkpoint bytes and native
annotation models are preserved. This profile describes compatibility with
the existing recipe; it does not claim that the old MLX architecture was
identical to the upstream native model.

The source attestation is qualified against the pinned native package after
checkpoint loading and descriptor inference. A future vendor update containing
conditional or repeated function definitions can be rejected by the strict
loaded-source check. Requalify that source update; do not bypass the guard.

Troubleshooting
---------------

The server refuses a request with a short code rather than half-doing it. In
every case below nothing was saved unless the message says otherwise; the page
keeps the person's unsaved work so it can be retried.

``507 disk_space_low``
   Seen: "The server's disk is almost full ... so <action> is paused."
   Meaning: free space on the state directory's disk fell inside the reserve
   (``TATOR_HOSTED_DISK_RESERVE_GB``, default 5 GiB). New bulk data is refused
   so the reserve stays available for saving annotations; annotation saves
   still work. Do: free space (old exports, recovery downloads and backups
   outside the state directory), or enlarge the disk. No restart is needed.

``507 disk_full``
   Seen: "The server's disk is full, so this change was not saved."
   Meaning: the database write itself failed for lack of space and was rolled
   back. Do: free space at once, then ask people to retry from their open page.

``503 database_busy``
   Seen: "The server is busy and did not save this change. Try again in a
   moment." The response carries ``Retry-After: 2``. Meaning: another write
   held the database. Do: retry. If it persists, look for a long-running
   command (for example ``tools/hosted_apply_selection.py`` or a restore)
   writing to the same database.

``503 image_file_unavailable``
   Seen: "This image's stored file cannot be read on the server." Meaning: the
   database row exists but the stored image file is missing or unreadable.
   Do: check the artifacts directory, its mount and permissions; restore the
   file from a backup if it is gone.

``503 export_file_unavailable``
   Seen: "This export's stored file cannot be read on the server. Prepare the
   export again." Meaning: the prepared file was removed (exports older than
   ``TATOR_HOSTED_EXPORT_DAYS`` are deleted) or is unreadable. Do: prepare the
   export again.

``429 caption_job_queue_full`` and ``429 paid_batch_queue_full``
   Meaning: the queue for that worker kind is at capacity. Do: wait for queued
   jobs to finish or cancel some, then submit again.

``409 installation_changed``
   Seen: "Reconnect before saving to this installation." Meaning: the page
   carries the identity of the installation it was opened against, and the
   server now runs a different one (for example after a restore or a new state
   directory). Do: copy anything unsaved, reload the page and sign in again.
