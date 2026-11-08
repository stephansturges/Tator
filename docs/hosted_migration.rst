Migrating a legacy YOLO dataset
===============================

This operator tool copies a reviewed source inventory into a new hosted dataset.
It never moves, deletes or rewrites source files. It does not discover the live
production installation, stop a server or perform a production cutover.

Prepare the destination using `Hosted deployment <hosted_deployment.rst>`_ first.
After import, follow the `administrator workflow <hosted_workflow.rst>`_ for
annotation and approval. Full backup and rollback are described in
`Hosted operations <hosted_operations.rst>`_. See the
`documentation index <index.rst>`_ for related guides.

Inventory first
---------------

Stop source annotation changes for inventory and apply. Choose the effective
dataset root and explicitly identify any external annotation overlay. Inventory
reads every file beneath that root, rejects symlinks and special files, hashes
the bytes and writes a JSON plan with a short reStructuredText report::

    python tools/hosted_migrate.py inventory \
      --source /data/legacy-dataset --output /review/migration-plan.json

Supported layouts are ``images/`` + ``labels/`` or
``train/images/`` + ``train/labels/`` with optional ``val`` and ``test`` siblings.
A ``labelmap.txt``, ``classes.txt`` or ``labels.txt`` supplies class names. Multiple
labelmaps must agree. YOLO boxes and polygons are converted to source pixels;
invalid class indices, nonfinite coordinates and invalid geometry stop the
inventory. Pixel extents are calculated from converted endpoints so a valid box
touching an image edge remains inside the strict hosted bounds despite floating
point roundoff. Boxes and polygons are always clipped to the image: the part
outside is cut away, never shifted. A row left with no area inside the image,
such as a zero-size box, is dropped. A row with the same class and the same
clipped geometry as an earlier row of the same file is an exact duplicate; only
the first is kept. The image's migration provenance records the line numbers in
``dropped_label_rows`` (no area), ``duplicate_label_rows`` (exact duplicates)
and ``clipped_label_rows`` (kept rows that crossed the image edge by more than
floating-point roundoff). ``--clip-boxes`` is still accepted by the command but
no longer needed. Source labels are retained unchanged as artifacts. Browser
YOLO imports use the same label preparation and return ``clipped_rows``,
``dropped_rows`` (every row not imported) and ``duplicate_rows`` (the part of
``dropped_rows`` that repeated an earlier row) in the upload response.

Source ``train``, ``val`` and ``test`` folders are not imported as splits.
Every image arrives unsplit, with its source path kept in its name and
provenance; splits are decided later, after export or for internal training.
The stored name keeps the leading source folder (for example ``test/car.jpg``)
on purpose: it keeps names unique when two source folders reuse a file name,
lets administrators find the source test images by name, and is the name that
analyses and caption cases already show.
Class names must fit on one line. Internal Unicode line separators and control
characters that split lines are rejected as well as embedded CR/LF, so a name
cannot become two export indices. Physical CR/LF delimiters separate labelmap
entries; other line separators inside an entry are errors.

The selected overlay takes precedence over base labels and caption text. It is
the explicitly supplied external overlay, or otherwise the local
``.annotation_overlay/`` directory. Missing files fall back to the source;
selecting an external overlay never falls back to a stale local overlay. An
empty overlay file deliberately clears the corresponding labels or caption.
Within each selected scope, caption text aliases are ordered ``text_labels``,
``captions``, then ``caption_labels``. Mirrored image paths precede basename
fallbacks; a basename is used only when it identifies one image in that scope.
All recognized shadowed text remains retained as inactive history. An ambiguous
unassociated sidecar remains an inventory blocker until explicitly mapped.

Media and coordinate frames
---------------------------

Admission fully decodes each image, including JPEG scan data, before creating
membership. The input limit is 256 MiB and the decoded limit is 64 million
pixels; images are never silently resized. Canonical dimensions and annotations
use the encoded pixel grid. EXIF display orientation is ignored, including TIFF
decoder rotation. Original source bytes and their SHA-256 remain unchanged.
Browsers, exported datasets and native consumers use an immutable neutral
working representation when required; see
`Encoded media and immutable working views
<hosted_operations.rst#encoded-media-and-immutable-working-views>`_.

Labeled images with EXIF orientation other than 1 require a declared source
coordinate frame. Add ``"label_coordinate_space": "encoded"`` or
``"label_coordinate_space": "exif_display"`` to the mapping, or declare frames
per image with ``"image_coordinate_spaces": {"train/car.jpg": "encoded"}``.
Per-image declarations take precedence. Display-frame boxes and polygons are
converted into encoded pixels and retain the source frame, orientation, source
hash and policy in annotation provenance. Unknown frames are inventory blockers;
the importer never guesses the meaning of existing labels. Empty label files
do not require a frame. Raw label files remain retained unchanged.

Historical hosted data can be inspected without rewriting it using
``HostedMedia(store, artifacts).audit()`` from an administrator's offline Python
session. It reports undecodable sources and oriented labeled versions without
coordinate provenance. Review each reported image against its original source.
An administrator can explicitly correct its annotations through the normal
editor and save a new version; the audit does not alter source bytes or history.
The report includes version IDs and examines historical versions as well as the
current one, so correcting current annotations does not erase an older warning.

Caption record history
----------------------

Caption JSONL is a complete record collection, not a patch to older files. An
explicit external overlay supplies that collection even when its JSONL file is
empty or absent. Otherwise an existing local overlay supplies the collection;
source JSONL is used only when there is no overlay directory. Shadowed JSONL
files remain immutable migration
artifacts, rather than becoming active caption alternatives. Active and inactive
records from the selected collection retain their IDs and lifecycle state.
Lifecycle spelling follows the native reader: case and surrounding whitespace
are normalized; missing, empty and unrecognized states mean active. An explicit
``deleted`` tombstone remains inactive. The original JSONL stays unchanged in
the retained artifacts.
Identical repeated IDs collapse; conflicting records with the same image and ID
stop inventory for resolution. Primary selection follows the selected text
sidecar, including an explicit clear, then the native record order (primary,
creation time, ID). Only the selected record remains primary. Older text
sidecars remain inactive history; all raw source files remain retained.
Flat-layout ``train/`` caption-record keys are
normalized only when unambiguous. Other unmatched keys stop inventory rather
than being attached by a guessed basename.

Unknown sidecars are listed as blockers; resolve them before apply. Repeated
image bytes are one image: the inventory keeps one copy and lists the others
under ``duplicates_removed``. Copies with the same labels keep the first path.
When their labels differ, the copy with the most objects is kept and marked
for review, so it stays unconfirmed in Incoming even in approved-baseline mode
until a person checks it. The kept image records the reason in
``annotations.migration.review_required`` (``duplicate_labels_differ``) and the
removed paths in ``annotations.migration.duplicate_keys``. Each removed copy's
objects are imported as an import conflict on the kept image, named by the
removed path and carrying ``migration.duplicate_of``. In the canvas,
**Imported labels** compares the copies; **Keep current labels** or **Use
imported objects** is the administrator's choice, and both versions stay in
history. Captions of a removed copy are not merged; its source files remain
retained artifacts. The tool does not infer the semantics of arbitrary
metadata or follow paths inside a training YAML file.

Explicit preservation mapping
-----------------------------

Supply ``--mapping /review/mapping.json`` when there are custom files or metadata.
For example::

    {
      "overlay_root": "/data/reviewed-annotation-overlay",
      "files": {
        "groups.json": {"role": "groups"},
        "recipes.json": {"role": "recipe", "association": {"scope": "whole_image"}},
        "notes.json": {"role": "metadata"}
      },
      "image_metadata": {
        "train/yard.jpg": {"video_group": "flight-27"}
      },
      "external_artifacts": [
        {"path": "/models/yard-salad.pt", "role": "salad_weights",
         "association": {"head_id": "yard-salad", "backbone": "dinov3"}},
        {"path": "/models/yard-salad.json", "role": "salad_metadata",
         "association": {"head_id": "yard-salad"}}
      ]
    }

File roles are ``metadata``, ``groups``, ``recipe``, ``salad_weights``,
``salad_metadata`` and ``caption_records``. External overlay files use
``@overlay/`` keys in ``files``. Every unknown file needs an explicit role; even
an obsolete sidecar can be retained as metadata instead of silently dropped.
Per-image metadata keys must match inventory image keys exactly.

Explicit group fields ``capture_group_id``, ``sequence_id``, ``video_id``,
``flight_id``, ``video_group``, ``source_group`` and ``duplicate_group`` are
carried into analysis and kept together by split assignment and pruning export.
Matching values join images only within the same field; no group is inferred
from arbitrary metadata or camera identity.

Custom recipe/SALAD bytes and associations are registered for backup and retained
with the dataset settings. This preserves provenance; it does not automatically
activate a legacy recipe or assert hosted-runtime compatibility. External global
registry state is not discovered automatically and must be supplied explicitly.

When migration provenance exceeds 512 KiB, its complete artifact association list
is stored as an immutable JSON artifact registered for backup. Dataset settings
retain its SHA-256, byte size and format in ``migration.artifacts_manifest``,
the full source-artifact count in ``migration.artifact_count``, and recipe/SALAD
associations in ``migration.artifacts`` for runtime discovery. Smaller imports
keep the complete association list inline. The manifest and every source
artifact remain independently registered; interruption and resume reuse the same
manifest bytes and operation receipt.

Apply and resume
----------------

Apply rehashes the full inventory before creating or resuming an unfinished
current-format migration::

    python tools/hosted_migrate.py apply \
      --plan /review/migration-plan.json --state-dir /srv/tator \
      --name "Imported dataset" --admin administrator

The administrator password is prompted, never passed as a command argument.
The default imports images into Incoming. Existing boxes and captions become
draft annotations; normal assignment and review rules then apply.

To accept an already-reviewed legacy dataset as an approved baseline, add both
``--mode approved-baseline`` and ``--accept-existing-labels``. Every image must
have a label file; an empty file becomes an explicit negative example. The
current administrator receives the new approval attribution. The importer does
not invent earlier review history.

Run records, source hashes, per-image progress and operation receipts live in the
hosted database. Repeating the same plan, administrator, name and mode resumes
an unfinished current-format run or returns a completed run's receipt. An
interruption can leave a partially imported dataset; it does not
delete completed work. Changed source inputs or concurrently edited image
versions stop continuation rather than overwrite them. Keep the exact reviewed
plan and source tree until migration and recovery acceptance are complete.
After upgrading the importer, regenerate and review an inventory before starting
a new migration; an older inventory with different resolved annotations is
rejected instead of silently being reinterpreted.
The current inventory format is ``tator-hosted-migration-v5``: v4 added
clipping, empty-row drops, duplicate-copy resolution and unsplit import; v5
also drops exact duplicate rows, records clipped rows and imports removed
duplicate copies as import conflicts. Unfinished v1 to v4 plans return
``migration_plan_requires_review``; regenerate and review their
resolved captions, class names and media/coordinate decisions before starting a
new run. Existing partial memberships and history remain in their original run;
the regenerated plan creates a separate dataset and does not adopt or replace
those memberships. Completed v1 to v4 runs retain their exact finish receipt and
can replay it without rereading or changing their original source tree. A
different command still requires a fresh inventory.

Import report
-------------

Apply stores a summary of the run in the dataset settings
(``import_reports``). ``GET /api/hosted/datasets/{id}`` returns
``import_reports`` to administrators, newest first, each with ``run_id``,
``source``, ``created_at``, ``mode``, ``state``, ``format``, ``images``,
``confirmed``, ``incoming``, ``without_label_file``, ``clipped_rows``,
``dropped_rows``, ``duplicate_rows``, ``duplicate_copies_removed``,
``duplicate_conflicts`` and ``review_required``. ``confirmed`` counts approvals
made under the run's own operation IDs, including a later baseline
confirmation step that used the run ID; ``incoming`` is the rest. For a dataset
imported before reports were stored, the report is derived on read from the
run, item, receipt and conflict records and the plan kept with the run
(``derived: true``); nothing is written. Counts an older plan did not record
are ``null``: a v4 import shows ``clipped_rows`` and ``duplicate_rows`` as
``null`` and ``duplicate_conflicts`` as 0.

The local fixture tests exercise filesystem preservation, overlay labels,
caption alternatives, custom artifacts and restart recovery. Importing a real dataset
and verifying its actual counts, splits, recipes and continued annotation remain
separate deployment steps.

Prepare an independent workflow trial
-------------------------------------

Use ``tools/hosted_workflow_trial.py`` to test assignment and review with a small
copy of approved data. It reads a frozen canonical snapshot and the original
immutable media. It does not edit the source dataset, restore old ownership or
copy its approvals into the trial.

Save the canonical snapshot JSON with schema ``hosted-canonical-snapshot-v1``;
if the response wraps it in ``manifest``, save that object. Also save an explicit
JSON array of source image IDs to include. Select at most 500 images. Stage them outside the
artifact store, and keep the generated plan outside that staging directory::

    python tools/hosted_workflow_trial.py \
      --snapshot /review/canonical-manifest.json \
      --artifacts /srv/tator/state/artifacts \
      --destination /review/trial-inputs \
      --plan /review/trial-plan.json \
      --image-ids /review/trial-image-ids.json \
      --namespace example-workflow-trial

The destination and plan must not already exist. The tool verifies source hashes,
encoded dimensions, splits, classes, boxes, polygons and captions against the
generated inventory before publishing it. Original encoded image bytes,
including EXIF and colour profiles, are copied unchanged. Annotation coordinates
stay in the encoded pixel grid. A selection with both unsplit images and named
train/val/test splits is rejected; stage those groups separately.

Caption records retain their text, lifecycle and review metadata, with fresh
record IDs. The source annotations and IDs remain in provenance. Extra custom
annotation and object fields are retained there and listed in the accompanying
report; they are not silently interpreted as active fields. Incompatible
geometry stops staging for review.

Review the generated report, then use the normal importer::

    python tools/hosted_migrate.py apply \
      --plan /review/trial-plan.json --state-dir /srv/tator/state \
      --name "Example workflow trial" --admin administrator --mode incoming

The trial receives new dataset, image, class and object IDs. It reuses stored
media by content hash, but its annotations and workflow are independent. All
images start in Incoming, including background images; mark a background image
as **No objects to label** during the trial before submitting it. Configure the
trial's detector and any class-dependent model associations explicitly against
its new class map.

The plan contains absolute input paths. If staging on a different machine,
regenerate the plan there from the same frozen snapshot, exact image IDs and
namespace; compare its media hashes, geometry and provenance before applying.
Do not edit plan paths or its digest by hand.

To resume an interrupted import, repeat the exact plan, administrator, name and
mode. Keep the staged input and plan until trial and recovery checks finish.
Nothing in this procedure deletes or alters the canonical dataset.
