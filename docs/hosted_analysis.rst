Hosted analysis and training
============================

Administrators open **Data Quality Explorer**, **Dataset pruning** or
**Data ingestion** from the top navigation in either the dataset workspace or
annotation view. **Train models** lists **Class predictor** and **SALAD
descriptor**. Each entry shows that tool's server-configured tasks and saved results. Leaving the
canvas saves the current image and releases its editing reservation first.
**Quality & compute** remains the advanced launcher for all job types.
On a server with the `admin workbench <hosted_workbench.rst>`_, these entries
open the full workbench tabs instead, except **Class predictor**, which always
opens this launcher, as **Server jobs** does. YOLO, RF-DETR and Qwen training
are no longer offered; their saved results stay readable.
Review the parameters and select **Start task** to run the selected operation.
If no compute recipes are configured, saved results remain readable; an operator
must configure the available tasks before a new run can start. A dataset without
confirmed images cannot start a task. **Open results** shows a saved result
below the list and scrolls to it. Dataset statistics list the splits set on the
dataset, and a training result says how many images it trained and validated on.

A run that fails says why when the reason is known: the trainer's licence was
not accepted, the task needs a GPU that is not available, training has no
validation images, or the class predictor has fewer than two classes. Other
failures keep their details in the server log of that run. When every confirmed
image is set to Train, a training task is refused at once: set some images to
Validation, or leave them unsplit and the run holds out about a tenth itself.
A Data Quality Explorer server job reviews all classes of the confirmed dataset
unless its configuration names a class.

A completed **Train YOLO** or **Train RF-DETR** result offers **Install as
detector**. Name the model (the default is the dataset name, the model type
and the day the run finished) and confirm. The server installs the exact
weights that run published, taken from its verified artifact store, as an
installed tool model. **Set as this dataset's detector…** then opens **Tools &
models** with the new model proposed and each of its labels linked to the
class it was trained on, or else to a class of the same name. The dataset
keeps its current detector until an administrator checks those links and
selects **Set dataset detector**. Segmentation runs cannot be installed as a
detector. See `Hosted inference runtime <hosted_runtime.rst>`_ for the files
used and the refusals.

**Class predictor** trains the model behind annotators' Auto Class. A server
can offer two recipes: **Standard** (CLIP ViT-B/32) is quick and light;
**Stronger** (CLIP ViT-L/14 with an MLP head) usually tells similar classes
apart better, trains longer and needs more GPU memory for each annotator. While
it runs, the launcher shows the current step and a progress bar; reopen it with
**Follow this task**.

A completed class predictor result says how many validation boxes it
named correctly, and per class how many validation boxes there were, the share
named correctly (recall) and the share correct when it named that class
(precision). Validation boxes come from the run's validation images only, so
no box of a validation image was trained on. The trainer also learns
"empty ground" from areas sampled away from the boxes (``__bg_*`` classes);
the result says so, and Auto Class still always proposes a dataset class.
**Install as class predictor** works like **Install as detector**, and
**Set as this dataset's class predictor…** opens **Tools & models** with the
labels linked to the classes it was trained on. Classes with fewer than two
boxes are left out of the head. Annotators' Auto Class uses it once the
administrator selects **Set dataset class predictor**. To turn Auto Class off
for a dataset, choose **No class predictor** there and select the same button.
**Remove from server…** deletes an installed predictor that no dataset uses.
The trainer runs on the
task's device (``cuda:N``, ``mps`` or ``cpu``), and the result names it; an
``mps`` setting no longer falls back to the CPU silently.

For Incoming diversity analysis, first select unassigned images in **Incoming**
and attach a whole-image SALAD descriptor in **Analysis presets**. To compare
the objects in those images as well, the dataset also needs a detector (see
`Comparing detected objects as well`_). For pruning,
start a configured pruning task here, then open its completed review page.
Changing that hosted review's producer recipe requires a new analysis; the page
links back here with **Start a new pruning analysis**.

See `Hosted workflow <hosted_workflow.rst>`_ for dataset approval and review,
`SALAD profiles <hosted_salad_profiles.rst>`_ for descriptor management, and
`Hosted inference runtime <hosted_runtime.rst>`_ for task configuration and
scheduling. All guides are listed in the `documentation index <index.rst>`_.

Canonical inputs
----------------

Hosted analysis starts from a saved, approved-only snapshot. The snapshot fixes
image membership, annotation versions, stable class IDs, split membership and
dataset settings. Incoming drafts and submitted work are never discovered by a
folder scan. Incoming diversity analysis adds a separately captured candidate
population; it does not promote those images into the confirmed snapshot.
Administrators alone can capture, inspect, export or apply results.

``CanonicalAnalysis.capture`` creates the job and, when needed, a new snapshot
in one SQLite transaction; it can also bind an existing immutable snapshot.
Its receipt identifies that exact capture. ``prepare`` materializes
the snapshot in a private directory and verifies every file before reuse.
``dqe_request`` translates this into the existing DQE active-workspace request;
client-supplied source paths and dataset IDs cannot override its binding.

The identity map connects each legacy numeric label row to its stable hosted
image ID, annotation version, object ID and class ID. It also records original
split membership. Explicit capture, sequence, video, flight, source and duplicate
group metadata is preserved through native analysis and grouped export, using
the same fields as the hosted split editor. Whole-image negative examples remain in the snapshot even
though they supply no object crops to DQE.

Before DQE or its review runs, the private native annotation sidecar is seeded
with the snapshot's existing image/object identities and exact label rows.
Legacy row-number migration must not replace these identities: object zero in
two images represents two distinct objects. The bridge verifies that every
identity remains unique and binds to the same row, without changing labels.
Unavailable held-out class metrics remain null in saved results; they are not
reported as measured zeros.

Recipes, caches and results
---------------------------

This boundary does not change DINOv3, SAM3, C-RADIO, SALAD, correction strengths or
fusion weights. Request parameters and frozen dataset model/recipe settings are
captured verbatim. Native engines remain responsible for recipe normalization,
model qualification and their established content/geometry/preprocessing cache
identities. Relabeling must not require new pixel descriptors; a changed fit
population must not silently reuse an incompatible fitted transform.

``publish_result`` retains engine output and its declared immutable artifacts
under the job. Engines must include exact resolved recipes, producer receipts,
cache provenance and fit-population identity. Register model/fit/result files as
artifacts so recovery includes them; a reference to an arbitrary external path
does not make that file recoverable.

Historical results remain readable after dataset edits. ``status`` marks them
stale. Historical image reads resolve the retained job's confirmed snapshot or
its separately captured Incoming candidates, so later archiving does not break
the saved result gallery. The administrator-only route is
``/api/hosted/analysis/jobs/{job_id}/images/{image_id}/media``; an image outside
that job's captured populations is rejected. ``apply_annotations`` permits an explicit human edit only when the entire
snapshot revision and targeted image version still match, and the administrator
holds the current editor lease. It calls the same transactional save mechanism
as the canvas. A successful exact retry recovers its receipt. A first correction
changes the population revision, so this generic application route requires a
fresh capture for another edit. The DQE review workflow described below instead
tracks its own corrections explicitly to support continued review. No legacy
annotation writer may bypass either admission boundary.

On Apple Silicon, the native child can bind ``MLX_DINOV3_MODEL_ROOT`` and
``CRADIO_MLX_ROOT`` to private model directories. Every file in either directory
must come from a hash-verified ``cache_inputs`` entry; source roots are never
inherited from the operator's home directory. SAM3's MLX package travels through
the same verified, offline Hugging Face cache mechanism. These bindings retain
the existing encoder implementations and do not substitute a different recipe.

Heavy-worker transport
----------------------

Large snapshots travel through a pinned manifest file, not through the worker's
bounded JSON IPC message. ``read_canonical_snapshot`` checks the manifest hash,
schema, snapshot/dataset/revision fields, private-directory containment and every
media hash/size. The short IPC reference contains only identity fields and the
manifest path/hash. The helper reads the manifest into memory after validation;
it is not a streaming numerical-analysis implementation.

Caption training export
-----------------------

In the annotation view, open **Caption whole dataset… → Export confirmed captions for training**, or choose
**Caption training export** in **Quality & compute**. This CPU task freezes the
confirmed dataset and calls the existing ``export_captions``, readiness checks,
instruction-bundle writer and checksum validator inside a private child. It
does not call a caption model or a paid service.

The export retains primary and alternate captions, generated questions and
answers, their validation/review states and original provider evidence. Equal
caption text does not discard distinct provenance. Known hosted model sources
are translated to the native generated-caption marker for downstream rules;
the exact original record remains in ``metadata.hosted_source``. Missing quality
or approval evidence is never filled in. Original train, validation, test and
unsplit membership is retained in the exported records and archive.

Inactive caption history remains inactive in native exports. A deleted hosted
record maps to the native ``superseded`` state; its original state remains in
``metadata.hosted_source``. Questions attached to an inactive caption cannot
become training examples independently of that caption.

An active current primary is matched only to active records. If the same text
exists solely in inactive history, review and export represent the current text
separately; accepting it adds a new active record without reviving a tombstone.
For imported dictionaries, a present ``caption`` field takes precedence, even
when null or empty. ``text`` is used only when ``caption`` is absent. Effective
text is trimmed for display, review and export while the original record remains
unchanged. The editor preserves both caption collections and writes an explicit
edit back to the record and text field it came from.

Exported image, caption and QA identities come from the server's current export
context. Extra metadata cannot replace those structural fields. The original
metadata remains available under ``hosted_source`` or ``hosted_caption_source``;
review and validation requirements still apply.

Import and annotation saves validate the known caption and question/answer
structures before recording a version. Optional null fields and legacy
string-only captions are supported; extra metadata and evidence are preserved
unchanged. Submission and approval repeat this check for older drafts. An
invalid field is reported by its location so it can be corrected; it is never
silently discarded or omitted from a canonical analysis.

Bulk approval records one actor-bound receipt per image. Retrying the same
per-image command returns its original outcome even after the image or dataset
is archived. That response describes the original approval, not current
visibility. A changed payload or a different dataset cannot reuse the receipt.

By default a failed readiness check produces a report without a training ZIP.
An administrator can explicitly turn off the readiness requirement to produce
a **diagnostic** bundle. The failure report remains included and the UI labels
that bundle as not ready. Downloads resolve only registered artifacts belonging
to the selected analysis; arbitrary file paths and annotator access are rejected.
Reports, bundles and frozen source identities are part of server recovery.

**Start task** first asks for confirmation and states how many confirmed images
the run covers. Before any compute starts, the server freezes those images and
prepares a private copy of each one. On a large dataset this preparation takes
minutes; the dialog shows its progress and **Cancel this compute task** stops it
cleanly, with no job created. Image loading and annotation continue meanwhile.
A run is refused before preparation when the analysis disk lacks room for the
copied images and model inputs, with the space it needs in the message.

Saved analysis history is paginated. An administrator can reopen a task they
started to follow its progress or request cancellation after navigating away.
Completed results remain available when their originating snapshot becomes old.
Other administrators can inspect the retained analysis history; control of the
underlying runtime request remains with its initiating administrator.

Native execution
----------------

The following existing entrypoints implement the actual numerical work:

* DQE: ``localinferenceapi.create_class_analysis_job`` normalizes the recipe and
  queues ``_run_class_analysis_job``. Its active-workspace source accepts the
  explicit label manifest. Crop collection, cached embeddings, multi-backbone
  fusion, fitted size correction, neighbor search and selector remain there.
* Data Ingestion: ``create_data_ingestion_analysis_job`` uses the existing
  whole-image SALAD encoding, reference novelty and farthest-first selection.
  ``get_data_ingestion_distribution`` supplies the existing reference-fitted
  projection. The adapter adds stable hosted identities without changing scores.
* Whole-image SALAD: ``create_local_salad_training_job`` trains its gathering
  head on the confirmed snapshot using the existing augmentations and losses.
  The learned head is retained and can be attached in Analysis presets.
* Pruning: ``services.dataset_pruning_jobs.PruningService`` owns analysis and
  review. ``TatorPruningAdapter`` currently resolves legacy source authority;
  ``dataset_pruning_components`` reuses DQE/SAM/SALAD/C-RADIO producers and
  ``dataset_pruning_correction`` owns population-bound adjustment reuse.
* Statistics uses the existing YOLO image iterator and pruning label parser
  against the exact snapshot, including negative and unsplit images.
* YOLO, RF-DETR and Qwen training launch through their respective
  ``localinferenceapi.create_*_training_job`` functions. YOLO's dataset resolver
  is already independently reusable; the launchers still depend on process-local
  registries and job state. CLIP/classifier training calls
  ``tools.clip_training.train_clip_from_yolo`` with the run's train/validation
  membership. Its native feature construction, correction and fitting remain
  unchanged; the adapter replaces only random split selection.

``services.hosted.native_analysis:NativeAnalysisAdapter`` is a trusted heavy-job
factory. It launches a fresh child with private working directory, storage,
registry, HOME, temporary files and offline model cache. Only this child imports
the legacy API; it exposes no HTTP listener. The control process and ordinary
user inference workers still prohibit that import. Native mutations cannot
reach the hosted database; applying an edit uses hosted admission above.

Server configuration supplies ``native_root``, verified ``cache_inputs`` and
their allowlisted roots, optional model environment paths, and the permitted
request fields. Each cache input declares namespace, relative destination,
SHA-256 and size. Inputs are copied and verified; original files are never
hard-linked into a writable native cache. Descriptor SQLite references are
rebound only to matching attested copies. Missing or stale dependencies become
cache misses; they never fall back to the original filesystem. Raw vectors,
keys, dimensions and native recipe qualification remain unchanged. Fitted
transforms still require the original population and native validity checks.

Native pruning substitutes only source authority with the frozen manifest and
uses the existing component producers and planner. Datasets do not need splits
for training. Splits set on the dataset are kept; unsplit images get a train or
validation place for that run only (``_run_split``), and nothing is written back
to the dataset. Unsplit members of a capture group follow their group. Wholly
unsplit groups are ordered by a stable hash of the dataset and group, and the
groups join validation in that order while they fit about a tenth of those images (the smallest group when none fits), so the same groups
tend to validate on every run. A class seen only in validation moves back to
training. The run result records the split it used under ``run_split``. A later
version is meant to choose these splits with the diversity scoring engine. A
separate polygon view is created for segmentation, leaving canonical box labels
untouched. Classifier training requires every validation class to be represented
in training. Supervised training rejects capture groups crossing declared splits.
Self-supervised SALAD training uses the confirmed images and does not require
an artificial train/validation split.
Qwen conversion restores explicit negative images omitted by the legacy
converter, and checks the resulting membership.

The split rule lives in ``utils/run_split.py`` and the legacy workbench trainers
use it too. A workbench dataset without validation images, such as a hosted
copy, which is one pool under ``train/``, gets validation images chosen for
each YOLO, YOLO head-graft, RF-DETR or Qwen run. The rule reads capture
groups from the copy's per-image annotation files; with none, each image is its
own group. Those files also record the split set on the hosted dataset
(``hosted_split``): images placed in training or validation there keep that
place, test images are left out of the run, and only the unsplit rest is split,
as on the server. This applies to YOLO, YOLO head-graft and RF-DETR runs;
Qwen's converted dataset does not carry the annotation files, so a Qwen run
still splits the whole pool. The run's lists live in its own directory (``run_split_train.txt``
and ``run_split_val.txt`` for YOLO, ``dataset/`` for RF-DETR, the job's split
directory for Qwen). The training log says how many images went to
training and to validation, and the run's configuration or split metadata keeps
the ``run_split`` record. Dataset files are not changed. Datasets that have
validation images keep them. Qwen's **Random split** option keeps
its own split. The class predictor holds out its own share of images, so it is
unchanged. If the pool is a single capture group, nothing can be held out, and
the log says so.

YOLO and YOLO head-graft runs name their optimizer instead of leaving it to
Ultralytics' ``optimizer=auto``, whose choice for long runs changed in
Ultralytics 8.4 (MuSGD instead of SGD). Tator applies the 8.3 rule: a run of
more than 10,000 optimizer iterations, counted as Ultralytics counts them
(training images divided by the larger of the batch size and 64, rounded up,
times the epochs), trains with SGD at learning rate 0.01; a shorter run trains
with AdamW at Ultralytics' class-count-fitted learning rate. The training log
names the choice and its iteration count. A run of 10,000 images with batch 16
and 100 epochs counts 15,700 iterations and trains with SGD under either
version. Head grafting builds its two-head model with the installed
Ultralytics' own model parser and works with 8.3 and 8.4.

The child waits for native job finalization. After it exits, the parent seals
SQLite WAL state and hashes the final output files. A small hashed receipt
crosses IPC. ``publish_native_result`` validates it, retains all
declared result/fit/cache/model files in the artifact store and records their
relative paths. Exact publication retries survive temporary-tree removal.
``mark_terminal`` records failed, interrupted or cancelled compute attempts;
these cannot later masquerade as a successful result.

Incoming diversity analysis
---------------------------

Administrators select unassigned Incoming images before starting Data Ingestion.
Those candidates are captured separately, with exact image, annotation-version
and media identities. Assigned, submitted and confirmed images cannot enter the
candidate capture. The reference population remains the confirmed snapshot.
Both manifests and their media hashes are checked in the worker; durable media
references and the candidate record survive backup and restore.

The selected whole-image SALAD head must be attached to this dataset and match
the captured head hash. This hosted association replaces the legacy source-ID
check, which cannot recognize a migrated dataset. Original training metadata,
head scope and native numerical validation remain intact. Result rows and the
distribution graph carry stable image identities. No image is automatically
assigned, annotated, approved, archived or removed by the analysis.

Each Incoming image gets two distances, from 0 (same whole-image features)
upward: to its nearest confirmed image, and to the nearest of the confirmed
images plus the suggestions made before it. Images are suggested farthest
first. A hosted run stops suggesting when the best remaining image is closer
than the cutoff, so it may suggest every image or none. The default cutoff
(``novelty_cutoff: "auto"``) is the median distance from a confirmed image to
its nearest confirmed neighbour, measured from at most 2,000 evenly spaced
confirmed images; it needs two confirmed images. A number sets a fixed cutoff
and ``"off"`` returns to suggesting a fixed share (``keep_fraction``). An image
whose descriptor is empty or not finite is reported as not measured and is
never suggested. The result names the rule and cutoff it used.

**Select the suggested images in Incoming** opens Incoming with the
suggestions that are still not assigned selected, ready for **Create tranche
from selection**. The graph draws suggested and other Incoming images in
different colours; its two axes are fitted on confirmed and Incoming images
together, each set weighted equally. Result cards also give each whole-image
distance as a count of typical spacings between confirmed images.

Comparing detected objects as well
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A whole-image descriptor describes the scene. It cannot tell a familiar scene
that contains a new kind of object from one that does not. In the start form,
**Compare** offers **Whole image and detected objects**. The choice is disabled,
with the reason shown, when the dataset has no detector, when the task's server
configuration lacks the DINOv3 files that describe boxes, or when fewer than two
images are confirmed. A request for objects that cannot run is refused before
anything starts; it never becomes a whole-image run.

What the run does:

1. The dataset's detector (the one chosen in **Tools & models**) runs once over
   each selected Incoming image, at full image size. Boxes at or above
   **Detection confidence** (default 0.5) are kept, the 50 most confident per
   image, with boxes under 2 pixels on a side dropped. Labels the dataset
   ignores are dropped as in annotation. A wrong detection still counts: using
   it or correcting it both add to the dataset.
2. Every kept box, and every confirmed human box, is described with the DINOv3
   crop part of the dataset's pruning object recipe (by default the tight and
   context views of ``thorough_quality_v1``, 1,536 numbers, no size correction).
   The SAM3 mask, crop SALAD and C-RADIO parts of that recipe are left out of
   this first version, on both sides alike. The result lists what was used.
3. Each detected box is compared with the confirmed boxes of every class. The
   predicted class is shown on the result but never narrows the search, so a
   familiar object under a wrong label does not look new.
4. Both distances are counted in their own typical spacing. The scene spacing
   is the median distance from a confirmed image to its nearest confirmed
   image. The object spacing is the median distance from a confirmed box to
   its nearest confirmed box in a different image (from at most 2,000 evenly
   spaced boxes). 1.0 therefore means "as far as a typical confirmed item is
   from its nearest neighbour" for scenes and objects alike.
5. An image's object score is the mean of its three most novel boxes, so one
   new object among many familiar ones still counts. Its mixed score is
   ``(1 - w) x scene + w x object``, with ``w`` the **Whole image ↔ Objects**
   balance (default 0.5). An image with no confident detection is scored on its
   scene alone and the result says so: no detection is not proof of no objects.
6. Images are suggested highest mixed score first. A suggested image's scene
   and boxes then count as covered, and the scores of the remaining images
   shrink accordingly, so ten pictures of the same new object are not all
   suggested. Suggesting stops when the best remaining mixed score is below
   1.0. In this mode a numeric ``novelty_cutoff`` is a mixed score in typical
   spacings (0 to 100), and ``"off"`` suggests the ``keep_fraction`` share with
   the highest mixed scores. Local Vendi is not mixed in.

The request fields are ``object_aware`` (true), ``object_weight`` (0 to 1) and
``detector_confidence`` (0.05 to 0.99). Every Incoming diversity task accepts
them, and ``candidate_image_ids`` and ``salad_head_id``, without listing them in
``allowed_parameters``.

Result cards show the whole-image, object and mixed scores, why an image was
suggested (new scene, new objects or both), and the detected boxes over the
thumbnail, with the boxes that set the object score in orange. The detections,
their classes, confidences and per-box distances are stored in the job result
only. They are not written to annotations or drafts, and the dataset's detector
setting is only read. The summary records the detector's model ID, identity
and weights hash, the confidence threshold, the object recipe and how many
descriptors were reused or encoded.

Object descriptors are cached by image content, producer recipe and box
geometry. Each completed object-aware run retains that cache, and the next run
for the same dataset starts from the newest one, so only new images and changed
boxes are encoded again. Descriptors cached by a pruning or Data Quality
Explorer job are not reused by this version.

One measured run, on an Apple M-series machine with MLX DINOv3 and a YOLOv8n
detector on the CPU (400 confirmed images with 6,491 boxes, 120 Incoming
images, 1,293 kept detections): detection took 28 s (0.24 s per image) and
describing 7,778 boxes took 46 s (about 170 boxes per second). A second run
reused every descriptor and spent 0.3 s on that step. These figures do not
predict a CUDA server, a larger detector or a larger dataset. Per
box the comparison holds one 1,536-number descriptor in memory, and briefly a
second copy while the table is assembled: about 1.2 GB at the peak per 100,000
boxes, confirmed and detected together. 5,000 candidates carrying 50 boxes each
are 250,000 boxes. Distances are computed in blocks of at most 256 MB.

Result views and pruning review
-------------------------------

``AnalysisViews`` reads retained DQE session databases through the existing
graph, queue, point and evidence queries. Object thumbnails use frozen media
and source-pixel geometry. The graph remains readable when its snapshot is
stale; applying an annotation correction requires the current hosted lease and
population revision.

``DqeReview`` reuses the annotation-entity transformer for relabel/delete and
the hosted geometry validator for box corrections. It saves complete immutable
image versions, preserving captions and unrelated objects. Deleting the last
object requires an explicit negative-image confirmation. A review tracks its
own successful edits, including several edits to the same image; an unrelated
canonical change stops further corrections against that analysis. Graph
coordinates and measured features remain the original frozen measurements.
Point responses distinguish the original version from this review's current
object class, box and version.
The correction recovery button stays disabled while the original request is in
flight. After a lost reply, it checks the same saved command before allowing a
new correction.

Bulk corrections group actions by image. Each image commits atomically with
an exact operation receipt; the batch records successful and conflicting
images separately. Processing can resume after interruption without repeating
successful writes. Cancel prevents subsequent writes; earlier successful
images remain saved. An expired lease or changed image must be reopened and
reviewed before submitting a new correction. This is not an all-or-nothing
dataset transaction.

The ``dqe_review`` heavy operation pins the retained parent session and its
exact confirmed snapshot, then runs the existing native Qwen review loop in
an isolated child. The selected registered Qwen package supplies the model;
browser paths and automatic model fallback are not used. The full native
response, model trace and generated evidence are retained as result artifacts.
The output is a proposal. Applying a correction still uses the hosted image
lease, version and population checks above. This adapter does not itself
claim browser parity or measured model effectiveness on the deployed GPU.

``HostedPruning`` mounts the existing pruning HTTP contract under one hosted
analysis ID. Its private review tree contains verified immutable results and
the exact fitted object rows retained by native analysis. Weight changes, loss
budgets, direct family comparisons, Apply, approval, Undo and grouped variant
exports use the existing pruning service. Applying a plan does not approve it.
The hosted writer fence rechecks the session and dataset revision immediately
before each native review-ledger commit. Numerical previews run outside it.

The ledger, immutable inputs and completed exports are checkpointed as immutable
artifacts referenced by the hosted database. Unchanged files are reused. Live
planning scratch directories are excluded. A
restored private tree preserves Keep choices, history and receipts; old approval
proofs are superseded because filesystem-bound accounting must be recomputed
and reviewed. Dataset source files and confirmed annotations are never deleted.
Frozen setup capabilities describe the measured recipe. Starting a different
producer recipe uses hosted heavy-job admission. Dataset SALAD-profile
management registers trained heads as retained immutable artifacts and saves
dataset-scoped labels, associations and preferred recipes. A frozen snapshot
keeps its exact head identities even after current preferences change.
The original recipe lab is available when the completed analysis contains all
four required object components and their saved correction fits. Native jobs
retain raw component rows and exact crop geometry beside the final fused rows.
Comparisons reuse the original correction, fusion, matching and calibration
functions. They do not encode images, train a head or fit new geometry. The
diagnostic calibration's final commit rechecks hosted authority; it cannot
approve a removal.

Older hosted publications can recover inline descriptor-cache rows and producer
matrices whose recorded SHA matches an artifact retained by that same job.
Recovery never follows an old absolute file path. If the required rows or fits
are absent, the lab explains that limitation while ordinary fitted-row review
remains usable. Completed comparisons and diagnostic records survive review
checkpoint recovery.

Local tests exercise a real CPU child, the actual image/label parsers, descriptor
reference reuse with unchanged numerical values and untouched original files,
durable result publication, snapshot identity, stale-edit rejection, and the
actual pruning preview/approval/export/recovery sequence. Local browser checks
exercise DQE point and bulk corrections, pruning preview/Apply, and saved-result
views against disposable fixtures. DQE tests also cover resumable corrections
and same-image continuation. Incoming capture and recovery
are tested with real SQLite and files. Ingestion/training dispatch and the VLM
adapter call use job/model doubles; these checks do not measure trained quality
or Qwen reasoning. Full
DQE/pruning GPU execution, model training, production crash recovery and the full
deployed browser workflow require separate qualification on the intended runtime.


Durable heavy-job publication
-----------------------------

Administrator-admitted heavy analyses use the scoped job authority described in
`Hosted inference runtime <hosted_runtime.rst>`_. Canonical capture, its job
grant and request binding commit
in one authenticated admission transaction. A crash before dispatch leaves a
recoverable binding; failed binding creation rolls back the capture. Logging out
after that admission commit does not cancel the job, including before the initial
request acknowledgement. All later reads still require a current login. The
native worker response is retained before publication; verified artifacts, the
canonical completed state, publication receipt and request binding commit in
one authority-checked database transaction. Account revocation or explicit
cancellation before this transaction prevents publication and records a terminal
state in both job views. A later cancellation does not undo a committed result.
Frozen dataset settings and snapshot provenance remain unchanged by subsequent
settings edits or archival; historical results report staleness separately.

After restart, only retained output may finish publication. Missing output is
interrupted and never silently recomputed. Recovery first checks an exact
already committed publication receipt, including owner, operation, payload hash,
canonical job and result identity. This repairs older failed or pending request
bindings without rerunning the numerical job. Legacy unfinished jobs with no
durable grant are interrupted; recovery does not invent authority for them.
Restoring a backup invalidates unfinished grants while retaining completed
historical analyses. A fresh authenticated login is required to inspect results.

Native materialization uses the encoded-coordinate working media recorded in
``hosted-media.json``. Its per-image map preserves the original source SHA and
size alongside the actual worker SHA, size, format and policy. Legacy engine
input manifests use the actual bytes for ``image_sha256`` and retain original
provenance in ``source_image_sha256``. Snapshot source identities never change.

Direct paid-caption preparation
-------------------------------

The direct paid-caption endpoint accepts JPEG, PNG and WebP sources; a TIFF
working PNG does not change that source-format policy. Source inspection,
working-image preparation and payload construction share the pre-dispatch
cleanup boundary. Any definite preparation refusal releases only an unsent
reservation with a zero-charge audit entry. Automation pause keeps the same
reservation for an exact retry; completed results replay without another send.
Dispatched and unknown outcomes are never refunded or resent by this cleanup.
New reservations capture the exact working-media descriptor in their audit
record and fingerprint. An exact completed older request replays before current
media preparation, subject to current session, image-version and editor
authority. An older unsent reservation without a frozen descriptor is
released only if it is still reserved, then returns ``media_policy_upgrade_required``:
start a new operation after reviewing the new pixels. If dispatch won that race,
the old request remains unresolved. These rules do not refund requests already
sent or silently change their inputs.
