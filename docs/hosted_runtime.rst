Hosted inference runtime
========================

This is the technical reference for the authenticated hosted application.
For sign-in, annotation and review, start with the
`Hosted workflow <hosted_workflow.rst>`_. Operators should read
`Hosted deployment <hosted_deployment.rst>`_ before configuring models or
workers. The `documentation index <index.rst>`_ separates hosted and local
workflows.

``services.hosted.runtime`` supervises private child processes without loading
models in the API process. A user owns one worker containing their SAM predictor
pool and class predictor. A dataset owns a separate detector worker. Each worker
executes one complete request at a time, so detector tiling, postprocessing and
other pipeline stages cannot overlap on that dataset's instance.

This is the execution boundary, not the permission or annotation store. The API
must authorize image membership and editing authority, and use the original
version, ownership generation and editor identity when applying a result. A
completed inference is not a saved annotation.

Integration interface
---------------------

Create one ``RuntimeSupervisor`` in the hosted control process, with an exclusive
state directory on local disk. Its file lock rejects a second supervisor using
the same directory. Do not run multiple API workers with independent supervisors.

``RequestContext`` captures:

* ``actor_id``, ``dataset_id`` and ``image_id``;
* ``annotation_version`` as a string and ``ownership_generation`` as an integer;
* ``editor_id`` for the editing lease, plus optional ``workspace_id``;
* ``session_id`` for an opaque or hashed session identity, never its bearer token,
  and ``instance_id`` for the authentication store's server instance;
* a frozen copy of the model configuration.

``AdapterSpec(factory, config, device)`` is registered by trusted server code.
``factory`` is a Python ``module:attribute`` path. Neither that path nor arbitrary
adapter configuration may come directly from an inference request. Its identity
hash includes factory, configuration and device. Configuration changes invalidate
queued requests and completed results from the old configuration. A running old
request can finish its computation, but its result becomes stale.

The main methods are::

    supervisor.register_user(user_id, user_adapter)
    supervisor.register_dataset(dataset_id, detector_adapter)
    request_id = supervisor.submit(context, operation, payload, owner="user")
    request_id = supervisor.submit(context, operation, payload, owner="dataset")
    supervisor.request_status(request_id, actor_id=user_id)
    supervisor.result(request_id, actor_id=user_id)
    supervisor.cancel(request_id, actor_id=user_id)

Status, results and cancellation require the originating actor. The caller must
derive that actor from the authenticated session. ``snapshot()`` includes all
owners and is administrative; do not expose it unchanged to annotators.

The ``authorize(context, phase)`` callback raises or returns ``False`` to reject.
It runs at ordinary request admission (``admit``), immediately before dispatch
(``dispatch``), after computation and whenever a result is retrieved (``result``).
Check the live account, dataset membership, image version, assignment generation
and editor lease each time, including revocation of the captured session. Heavy
jobs use ``heavy`` at admission and dispatch, then ``heavy_result`` at completion
and retrieval. Admin ``/tools/heavy`` admission mints a durable internal job grant
under the current authenticated login. Its request, owner, required admin role,
account authority epoch, installation, dataset, snapshot, operation and adapter
identity (factory, device and frozen configuration) are immutable. The context
contains only an internal grant reference; clients cannot supply it.

An admitted heavy job continues after logout or session expiry. Account disable,
role changes and credential reset revoke unfinished work permanently, including
a disable/re-enable or demote/re-promote before the next worker poll. No-op account
updates and logout do not advance the authority epoch. Admission, dispatch,
loading completion, computation completion and publication validate the grant;
the reaper cancels workers whose grant was revoked. Restore changes the
installation identity and interrupts unfinished grants. Runtime request status,
cancellation and result reads require a current login, original ownership and
admin access. Retained analyses are also available through the separate
administrator analysis-history API described in
`Hosted analysis and training <hosted_analysis.rst>`_.

This durable grant applies only to the admin heavy-job endpoint. Interactive
image assistance and per-image captions retain their captured-session, image
version and editor fences. Confirmed-snapshot caption batches use their captured
admin session and frozen membership; running a batch does not require an editor
lease on every snapshot image. Applying a proposal still requires the current
image editor and version. These caption coordinators do not gain a durable
heavy-job grant merely by using the heavy scheduler.

Keep these callbacks short and bound their database waits. They execute outside
the scheduler lock. They cannot replace the final annotation compare-and-swap:
authority can change after a callback returns. The API must also bind any
temporary media path or artifact reference to the authorized request and keep
it alive through worker consumption. Do not allow clients to choose filesystem
paths or resolve an image through a global current-image variable.

Worker budget, reloads and preloading
-------------------------------------

Each annotator who uses assistance gets one private worker process (plus a
tiny guardian process with no model). It holds one SAM network and, when the
dataset has one, the class predictor. A dataset's detector is one more worker.
Nothing else starts per request. At most ``runtime.max_workers`` workers
are loaded at once: by default five per GPU in ``runtime.gpus`` (five when
workers use one indexed device). A worker with native SAM3 and a CLIP class
predictor needs roughly 7 GB of GPU memory; this is an estimate from the model
sizes, not a measurement. Qwen is loaded per user on first use and is much
larger; count it separately. A request that needs a new worker evicts the
least recently used idle one; when every loaded worker is busy, the request
waits in its queue and the canvas says that all assistance workers are in use.
An idle worker unloads after ``runtime.idle_seconds`` (default 900). A
returning annotator's worker loads again when the canvas shows an image, because
showing an image starts a SAM preload.

With ``user_sam.device`` or ``detector_device`` set to plain ``cuda``, each new
worker is placed on the least loaded GPU of ``runtime.gpus`` (default: every GPU
the service can see, counted with ``nvidia-smi`` without initialising CUDA in
the API process). An indexed device such as ``cuda:0`` keeps every worker on
that GPU::

    "runtime": {"max_workers": 10, "idle_seconds": 900, "gpus": ["cuda:0", "cuda:1"]}

Models load only at these points: a worker's first request (or the first after
it was unloaded, evicted or crashed), a change of the user's SAM model, the end
of an administrator's heavy job (workers that were loaded before it are loaded
again without user action), and the first use of Qwen or a SAM3 recipe chain.
Opening another dataset, editing class links or changing a dataset's recipes
changes only settings; the worker applies them in place
(``reconfigure``) and keeps its SAM weights. A changed classifier loads that
classifier only. An invalid prompt or a request the worker answers with an
error leaves the worker loaded.

Interactive requests (SAM prompts, preloads, slot status, the class predictor,
full and region detection) are cancelled cooperatively: the running computation
finishes (about a second) and its result is discarded, but the worker and its
models stay loaded. Long requests (Qwen, recipe chains, windowed detection,
heavy jobs) are still stopped by killing the worker. A new ``sam_preload`` for a
slot replaces this user's preload for that slot that is still waiting, so quick
stepping through images runs at most the preload already in progress and the
newest one.

The SAM current, next and previous slots share the worker's one network and
keep only their image features. When the canvas moves to the preloaded next
image, its preload reuses those features instead of encoding the image again.

A worker that crashes is restarted for the next request; repeated crashes wait
2, 4, 8 ... up to 60 seconds before the next start, and the canvas says that
the worker is restarting. A worker found dead while idle is replaced for the
next request without failing it.

Adapter contract
----------------

The trusted factory runs inside the child::

    adapter = factory(config=config_dict, device=device_string)
    result = adapter.execute(operation, payload_dict, context_dict)

The result must be JSON serializable. The child rejects nonfinite JSON values.
An optional ``close()`` method handles normal shutdown, but adapters must tolerate
forced process termination: cancelled, timed-out and idle workers may be killed.
Persist training artifacts atomically in an approved job directory; inference
workers must not save annotations. Adapters must whitelist operations and retain
no implicit cross-user context.

The user adapter should own instantiated SAM current/previous/next slots and a
classifier, with pixel caches keyed by dataset, image and media digest. Version,
editor and session authority are checked separately on every request. A dataset
adapter should own its loaded detector and execute the entire
sequential pipeline in ``execute``. Standalone SAM3 text/visual helpers, caption
and Qwen adapters must use the same captured context and process boundary.

Workers communicate through size-bounded binary JSON frames over private pipes.
Python and native stdout logs are redirected to a bounded private stderr buffer;
they cannot corrupt the protocol or become another user's result. When a model
fails, the last part of that output (including the Python traceback) is written
to the server log with the request ID; the user only sees the error code. The worker
actively rejects imports of ``localinferenceapi`` and ``app``. Existing model
logic runs in dependency-light adapters. The native analysis adapter is a
deliberate compatibility exception: it launches a fresh, isolated child that
imports the legacy numerical engines with a private snapshot registry and
private working directories. It does not start an HTTP service or relax the
ordinary worker's import guard. See
`Hosted analysis and training <hosted_analysis.rst>`_ for that boundary.
Plugins are trusted server code, not a sandbox for arbitrary code.

The supervisor never changes the parent's CUDA environment or invokes a global
model unload. Supply explicit devices to adapters. Workers have their own process
groups, and cancellation only signals a group created by this supervisor. A tiny
independent guardian, with no model or protocol pipes, remains in the worker's
process group and kills that group if the worker or control process dies, even
when a native model call holds the worker's Python interpreter. An additional
parent watcher handles ordinary parent loss. Workers deliberately avoid Linux's
parent-death signal: it follows the spawning thread, so it would kill healthy
workers when the thread that restores tools after analysis finishes. This covers inherited
children used by an isolated training/analysis adapter. Adapters must not launch
detached children; this module does not provide cgroup containment.

Native adapter coverage
-----------------------

``ModelRegistry`` in ``services.hosted.config`` validates trusted definitions
under approved model roots and binds checkpoints (and SAM3 BPE data) by SHA-256.
It creates fixed ``UserToolAdapter`` or ``DatasetDetectorAdapter`` specifications;
dataset/user selections still belong in canonical server settings. Updating a
checkpoint changes the runtime identity and invalidates old work. Device choices
are explicit, with no silent CPU fallback or global CUDA change.

The current native adapters implement SAM1 and SAM3 point, multipoint and bbox
prompts, local bbox refinement, and bounded current/next/previous preload slots.
They emit the existing normalized bbox and packed-mask formats. SAM image caches
key pixels by dataset, image and media digest within the private model instance.
Saving annotations or switching editor tabs does not recompute unchanged pixels.
Every cache hit still passes the complete session/version/editing authorization
at admission, dispatch and result; a cached image never authorizes access. The
model loads once at worker startup; additional slots hold only image features
over the same network. Restoring
a worker restores its selected current model; old image features are recomputed.
The read-only ``sam_state`` operation reports actual actor-private slot names,
loaded state, image identities and tokens within the requested dataset. It does
not set an image or compute its features. The legacy ``/sam_slots`` viewer uses
this authenticated operation rather than a fabricated capability response.

YOLO and RF-DETR bounding-box models support full, region and windowed detection.
The implementation reuses the existing extraction, parameter clamps, SAHI slicing
and class-aware NMS. A complete request runs sequentially in the dataset worker.
RF-DETR definitions must supply explicit native ``class_ids`` in label order;
unknown native outputs fail instead of guessing an index offset. Custom YOLO
head-graft compatibility, segmentation detector modes and exact model versions
still require qualification with the real selected artifacts.

The API injects ``media_path``, ``media_sha256``, ``source_media_hash`` and the
frozen ``working_media`` descriptor after membership authorization.
Workers require a regular file under their configured media root, verify one
immutable byte snapshot, then decode it without resizing. Limits are 256 MiB
compressed media, 64 million pixels and 1,024 tiles per detector request. A
preload is read-only preparation of that exact image; the API must authorize a
neighbor image separately without borrowing the current image's editing lease.

The user worker also owns a trained classifier when one is attached to the
dataset. ``classify_bbox`` and the three ``sam_*_auto`` operations use
``ClassifierRuntime`` with the saved classifier head and mandatory recipe
metadata. Automatic SAM classification crops the predicted mask's bounding box,
preserves calibrated probabilities and applies the existing foreground guard.
See `Hosted annotation assistance <hosted_assistance.rst>`_ for supported encoder
and recipe details.

Check the actual saved head when preparing a new server. A pickle produced with
NumPy 2 can fail under NumPy 1.26.0 with ``No module named numpy._core``. NumPy
`1.26.1 added compatibility stubs
<https://numpy.org/doc/stable/release/1.26.1-notes.html>`_; the CUDA rehearsal used
1.26.4 to load the existing CLIP head without changing its weights or recipe.
Install the compatible version in the service environment, then check its
dependencies and run an actual classification. A successful import alone does
not qualify the saved model.

The native SAM3 descriptor bridge participates in the producer identity even
for the MLX route. Upgrading to this release therefore invalidates older MLX
SAM3 component caches: expect one recomputation, including when using the
schema-2 release on a Mac recovery host. This does not change saved annotations
or permit reuse across incompatible producer identities.

SAM3 text, windowed text and visual prompts reuse the current user's existing
SAM3 network through a private ``Sam3PromptRuntime``. ``sam3_text_auto`` adds
the dataset's trained classifier to each mask's bounding box. No second SAM3
model is loaded for this helper.

``qwen_infer`` and ``qwen_caption`` lazily create the user's local Qwen runtime.
Detection keeps bbox, point and bbox-plus-SAM modes; the SAM hook uses only that
user's current predictor. Captioning retains the existing multi-stage/windowed
pipeline, configured model choices and loop recovery. Its bounded evidence
contains actual model inputs/outputs and progress at completion. Live status
reports the scheduler phase; it does not pretend to stream tokens or know a
percentage complete. Models load only from registered local file manifests.
Trusted worker payloads carry ``media_sha256`` for the verified encoded working
bytes and ``source_media_hash`` for original provenance. Qwen accepts that
server-owned provenance as an internal field, validates its digest and excludes
it from the model request. Browser parameters cannot supply either identity.
These CPU component proofs still require real-weight tool qualification.

Authenticated API and model installation
----------------------------------------

``install_tool_api`` adds the controller to the hosted application's lifespan.
The supervisor starts lazily. API requests provide image/dataset IDs, expected
annotation version, ownership generation and editing-tab ID. They cannot supply
media paths, checkpoints, worker factories or model overrides. The controller
captures the authenticated session and installation identity, validates live
authority at every runtime phase, and pins the authorized immutable media until
execution ends. A neighbor preload checks read access and the exact image
version without taking its editing lease.

An administrator supplies ``TATOR_HOSTED_MODEL_CONFIG`` with approved source
roots, model definitions, a default SAM choice and explicit devices::

    {
      "allowed_model_roots": ["/srv/tator-model-source"],
      "models": {
        "sam-base": {"kind": "sam1", "model_type": "vit_b",
                     "checkpoint": "/srv/tator-model-source/sam.pt"},
        "dataset-detector": {"kind": "yolo", "labels": ["car", "bus"],
                             "checkpoint": "/srv/tator-model-source/detector.pt"}
      },
      "user_sam": {"default_model_id": "sam-base",
                   "device": "cuda:0", "capacity": 3},
      "detector_device": "cuda:1"
    }

``kind: yolo`` takes an Ultralytics checkpoint. End-to-end checkpoints
(YOLO26, YOLOv10) carry a one-to-one, NMS-free head beside the one-to-many
training head; Tator runs the one-to-one head (Ultralytics ``nms=False``), as
the published scores of such models come from it, so the detector's IoU
setting does not apply to them. YOLO26 checkpoints need Ultralytics 8.4 or
later: Ultralytics 8.3 loads them without an error but computes different
boxes, so an end-to-end checkpoint written by a newer Ultralytics minor
release than the installed one is refused when the detector starts
(``yolo_checkpoint_needs_newer_ultralytics`` in the service log). A checkpoint
that is not an Ultralytics model file (for example a plain state dictionary
that needs its own model code) cannot be loaded; install its Ultralytics
export instead.

These devices are an explicit configuration example, not a measured capacity
recommendation. Classifier definitions use ``kind: classifier``, foreground
``labels``, a checkpoint and ``metadata_path``. Native PyTorch SAM3 additionally
requires ``bpe_path``. SHA-256 fields may pin expected bytes. Installation copies these
files into immutable artifact storage, registers every required file for full
recovery, and publishes a portable model definition only after registration.
Installed models and selections survive loss of the original source directory.
If a configured file is missing, is a link, lies outside ``allowed_model_roots``
or does not match its SHA-256, installation is refused with
``tool_model_source_invalid`` and a message naming the model and the problem;
nothing is installed.

If an installed model's stored files fail verification when the service
starts, that model is left unloaded and logged; the service, manual annotation
and the other models keep working. The administrator catalog lists it under
``unavailable_models`` and Tools & models shows it at the top. Annotators see
that the dataset's selected detector or class predictor cannot be used right
now, rather than "no model yet". Repairing the files needs the artifact store
restored from a backup; installing over a damaged stored copy is refused.

A detector trained by a server job is installed from its result instead of
from the configuration (``install_trained_model``). The weights, labelmap and
run record are the job's own published artifacts, already content-addressed
and SHA-256 verified; the browser supplies only the analysis job ID and a new
model name, and the native work directory is never read again. For
``yolo_training`` these are ``yolo_runs/<run>/best.pt``, ``labelmap.txt`` and
``run.json``. For ``rfdetr_training`` the checkpoint is the first of
``checkpoint_best_total.pth``, ``checkpoint_best_ema.pth`` and
``checkpoint_best_regular.pth`` in ``rfdetr_runs/<run>/``, the trainer's own
order, and it must be the one ``run.json`` recorded. The variant comes from the
run's configuration (``rfdetr-medium`` when none was set). Native ``class_ids``
are ``0..n-1`` in labelmap order: the trainer remaps COCO categories to that
order and a fine-tuned RF-DETR reports that index. The labelmap must equal the
snapshot's classes. The definition records its ``source`` (analysis job,
snapshot, dataset, finish time and the snapshot's class IDs in label order);
administrators see it in the catalog, and Tools & models uses those class IDs
to propose the class links. The checkpoint is registered as a ``tool_model``
artifact and the definition saved in ``hosted_tool_models``, so it loads
through the same registry path as configured models, also after a restart. The
command is idempotent on its ``operation_id``. It refuses other job types,
unfinished runs, segmentation runs and unsupported variants, missing or
ambiguous weights, a labelmap that differs from the trained classes, and a
name that is already installed or configured; each refusal carries a sentence
for the administrator. Installing a configured model under the name of a
trained one is refused as well. Selecting the new model as a dataset's
detector is the separate ``POST /datasets/{id}/detector`` call.

A class predictor trained by a **Train class predictor** server job
(``clip_training``) is installed the same way, as ``kind: classifier``. The
head is ``classifier-output/classifier.pkl``, its saved recipe
``classifier-output/classifier.meta.pkl``, and its classes come from
``classifier-output/classes.json``, plain JSON the training child writes from
the head it just saved, so the server never unpickles anything to install it;
only the user's private worker loads the head. The labels are the head's
classes that are not ``__bg_*`` background classes, in the snapshot's class
order, and each must be one of the snapshot's classes (refused otherwise). The
``source`` records the snapshot class IDs in label order and the background
classes. Results from before this version have no ``classes.json`` and are
refused with a sentence asking for a new run. Selecting it is the separate
``POST /datasets/{id}/classifier`` call; Tools & models proposes the class
links. Auto Class never proposes a background class: when the head's best
answer is background, the worker returns the best dataset class instead.

``POST /datasets/{id}/classifier/clear`` leaves a dataset without a class
predictor. ``POST /models/{model_id}/remove`` takes an installed class predictor
off the server. It is refused with the names of the datasets that use it,
archived ones included, and while an installed recipe contains it. The training
result is kept, so the predictor can be installed again.

Image encoders of class predictors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A class predictor works only with the image encoder it was trained on.
``classes.json`` names the encoder files the run loaded, the run publishes them
with its result, and installing the predictor installs those same files with it.
Annotators' workers check their checksums and load them, with the loader and
image preparation that training used, so they need no download and no model
folder of their own. The files are stored once, however many predictors share
them. Predictors installed before this version load their encoder by its public
name, as before.

What a ``clip_training`` task needs in ``cache_inputs``:

* CLIP: namespace ``clip`` and the file name ``clip.load`` uses. The Standard
  task (``clip_training`` in the model example) needs ``ViT-B-32.pt`` (about
  354 MB); the Stronger task (``clip_training_strong``: ViT-L/14 with an MLP
  head) needs ``ViT-L-14.pt`` (about 933 MB). Without the entry ``clip.load``
  tries to download the file. Every annotator who uses Auto Class loads a copy
  of the encoder on the GPU, so allow more memory per person for Stronger.
* DINOv3: every file of the model's package under namespace ``models``, and
  ``DINOV3_TORCH_MODEL_ROOT`` in ``model_environment``, as in the Incoming
  diversity example below. The package folder is the model name with ``/``
  written as ``--``, and it needs ``config.json`` and ``model.safetensors``.
* C-RADIO: the same with ``CRADIO_TORCH_MODEL_ROOT``, and also
  ``preprocessor_config.json`` and the package's Python sources.

A DINOv3 or C-RADIO task without those files is shown as unavailable and cannot
start, because annotators could not load its result. Class predictors always
train in Torch, as annotators' workers do, so an MLX package does not count.
A server may list only one of the tasks; each entry is independent.

Models trained in the workbench
-------------------------------

Models trained in the ``/workbench`` training tabs are not installed
automatically, and there is no button for them in Tools & models. The operator
installs one through the model configuration, which keeps the same root, file
and SHA-256 checks as any configured model:

1. Find the files in the workbench storage root
   (``/var/lib/tator-workbench`` in the packaged service). A YOLO run keeps
   ``uploads/yolo_runs/<run>/best.pt`` and ``labelmap.txt``. A CLIP/DINOv3
   class predictor keeps ``uploads/classifiers/<name>.pkl`` and
   ``<name>.meta.pkl``, and its class list in ``uploads/labelmaps/``.
2. Copy them into a directory listed in ``allowed_model_roots`` (copy, do not
   link; links are refused), and record their SHA-256.
3. Add a definition to the model configuration, for example::

       "workbench-yolo": {"kind": "yolo", "labels": ["car", "bus"],
                          "checkpoint": "/srv/tator-model-source/wb/best.pt",
                          "checkpoint_sha256": "<sha256>"},
       "workbench-head": {"kind": "classifier", "labels": ["car", "bus"],
                          "checkpoint": "/srv/tator-model-source/wb/head.pkl",
                          "metadata_path": "/srv/tator-model-source/wb/head.meta.pkl",
                          "checkpoint_sha256": "<sha256>", "metadata_sha256": "<sha256>"}

   ``labels`` is the run's labelmap in its own order for YOLO, and every
   non-``__bg_*`` class of the head for a class predictor.
4. Restart the hosted service so it reads the configuration, install the model
   from Tools & models, then select it as the dataset's detector or class
   predictor and check the class links.

Every installed SAM1 or SAM3 model is a personal choice for every dataset; there
is no second SAM allowlist. With no explicit default, the controller picks an
installed SAM1 first. A saved personal choice and an explicit server default
remain authoritative. While no SAM model is installed, the catalog reports no
selection rather than an unavailable saved choice. An explicit default that is
not installed yet is reported as such; a saved choice that cannot run keeps its
own warning. Dataset detector and class-predictor selection still belong to the
administrator.

The class predictor and local Qwen run in the same private worker as the
user's SAM model. With no SAM model installed that worker starts without SAM:
the class predictor and Qwen work, and SAM requests fail with
``hosted_sam_not_configured``. ``user_sam.device`` remains the device for this
worker.

On Apple Silicon, a SAM3 definition can use ``backend: mlx`` with ``model_path``
and a SHA-256 ``files`` manifest instead of a PyTorch checkpoint. The package
must include the supported SAM3 detector-and-tracker configuration, safetensors
weights and processor/tokenizer files. Installation pins the entire manifest;
the worker checks it before loading and uses the existing MLX predictor.
Predictor slots share fixed model weights inside one user's process but retain
separate image features. Point, box and positive/negative point prompts are
supported. The MLX bridge reports text/PCS prompts as unsupported; these need
the native SAM3 runtime. The annotation controls show that limitation explicitly.

Never accept executable classifier pickle/joblib files from inference payloads.

Local Qwen definitions use ``kind: qwen``, ``model_path`` and a ``files`` mapping
from relative names to SHA-256 digests. Optional ``adapter_path`` and
``adapter_files`` register a PEFT adapter. Installation builds an immutable
directory containing only declared files, registers each file plus a canonical
descriptor, and stores their digests for full recovery. Paths containing links
or escaping the model directory are rejected. ``user_qwen`` supplies
``allowed_model_ids``, ``default_model_id`` and an explicit ``device``, with
optional ``refinement_model_id``, ``fallback_model_id`` and pixel limits.
Caption model controls may choose only installed permitted IDs. Native loading
uses local files and disables remote model code. Paid providers use a separate
authorization and spending boundary; local Qwen configuration grants no provider
credentials or permission to make paid calls.

The catalog's ``parameters`` map supplies the exact allowed Qwen request fields
to the legacy canvas bridge. Image bytes, tokens, dimensions, model paths and
global unload switches are server-owned. Existing caption prompt, sampling,
windowing and refinement controls stay available. Server ``request_timeouts``
may set per-operation execution deadlines; a client cannot extend its own limit.

The API exposes:

* ``GET /api/hosted/tools/catalog?dataset_id=...`` for permitted models and current
  selections; ``POST /models/{id}/install`` is administrator-only.
* ``POST /models/from-analysis`` with ``analysis_job_id``, ``model_id`` and
  ``operation_id`` (administrator-only) installs the weights a completed YOLO
  or RF-DETR server training job published.
* ``POST /sam`` for the user's installed SAM choice with a preference revision.
* ``POST /datasets/{id}/detector`` and ``/classifier`` for administrator model
  attachment with the expected dataset revision and an operation ID.
* ``POST /request`` followed by ``GET /requests/{id}``, ``/result`` or
  ``POST /requests/{id}/cancel``. Only the originating actor can inspect the job.
* ``GET /state?dataset_id=...`` for the global pause phase, the current actor's
  worker state and configured capabilities. It exposes no other user's worker
  identities, queues or process IDs. ``GET /runtime`` is administrator-only.
* ``POST /heavy`` for an administrator-selected server-configured heavy adapter.

Dataset attachments freeze model-label to stable dataset-class IDs. Initial
attachment matches class names, or accepts an explicit admin ``class_mapping``.
Unknown or retired classes are rejected rather than using a model's numeric
class index as a dataset label. A label mapped to ``null`` is ignored: results
for it are dropped. Retiring a class moves its labels to the merge target, or
sets them to ``null`` when its boxes are deleted. At execution, IDs resolve to the dataset's
current names and positions; rename/retirement makes old captured results stale.
Results include ``stable_class_id`` alongside the legacy numeric/name fields.

Heavy submissions first reserve a durable actor-bound operation receipt, then
capture and pin a confirmed-only dataset snapshot. Retrying the same command
recovers its original request ID and never launches the computation twice. If
the process dies between reservation and admission, the retry reports that the
request is unavailable and requires a new explicit command. Heavy factories and
parameter allowlists come exclusively from trusted server configuration. This
dispatch seam connects the native adapter described in
`Hosted analysis and training <hosted_analysis.rst>`_.
Admin catalogs expose each named job's operation, allowed parameters and public
defaults; factories, devices and private roots remain server-owned.

Native jobs also capture a durable ``analysis_job_id``. After computation, their
public status remains ``publishing`` until the hashed receipt and every output
artifact have been verified and retained by ``CanonicalAnalysis``. The small
worker response is persisted before publication; restarting can finish that
publication without rerunning compute. Completed results and command retries
survive removal of private working files. Publication failures remain failures
and retain private evidence. A crash before the worker response is recorded can
still lose that response; the command is never silently executed again.

Heavy IPC carries a ``canonical_snapshot`` reference containing ``snapshot_id``,
``dataset_id``, ``revision``, ``class_version``, ``settings_version``,
``manifest_path`` and ``manifest_sha256``. The immutable JSON manifest preserves
the frozen snapshot fields and adds verified pinned ``media_path`` values for
its images. It lives under the server-injected ``config.canonical_root`` until
execution and native publication finish. Adapters must verify its path, digest and identities before
reading it. Transporting a reference keeps a large dataset's annotations out of
the size-bounded IPC frame; it does not make the model's own memory use bounded.

Saved EDR pipelines
-------------------

An ``edr`` model is a portable, hashed directory package containing the saved
recipe and its ensemble, metadata and feature-contract files when applicable.
Its ``components`` map names installed YOLO, RFDETR, SAM3, classifier and optional
Qwen models. Installation freezes each component's identity. Updating a component
requires an explicit recipe reinstall and dataset selection; the runtime cannot
quietly replace it beneath a trained ensemble.

``POST /datasets/{dataset_id}/edr`` uses the same revision, operation receipt and
stable-class mapping rules as detector selection. ``edr_prepass`` accepts only
the selected ``recipe_id``. The server supplies current annotation objects after
checking the actor, editor lease, image version and ownership generation.

Direct detection and EDR share one dataset queue and a stable pipeline identity.
Their native adapters load lazily. Recipe label semantics differ from direct
dataset label mappings, so their native detector instances are currently
separate even when weights match. A recipe can own a fixed Qwen component for
synonym/caption stages; that component uses request-scoped image/prompt state in
the serialized dataset pipeline. Interactive Qwen remains user-private. These
optional instances increase GPU residency and must be measured on the target
host; no memory-fit claim follows from the CPU composition checks.

Durable caption jobs
--------------------

``POST /caption-jobs`` accepts one canonical image context (dataset, image,
version, generation, editor and optional workspace), an ``operation_id``,
``caption_request`` and ``settings``. The catalog lists the exact accepted
caption and job settings. Current-image jobs belong to their authorized editor;
administrator batches use the separate confirmed-snapshot interface below.
``provider`` defaults to ``local_qwen``. ``openai`` uses the same native caption
and QA orchestration through the metered gateway described below.

Each attempt uses the private Qwen worker's actual prompt preview, caption
pipeline and, when requested, the existing instruction-QA generation, top-up and
verification helpers. Existing caption quality checks and degraded-rate checks
decide whether a result passes. Raw output from unsuccessful attempts is
retained as well as successful output. A usable caption can still fail the
configured recovery-rate gate; the status retains that caption and explains the
gate failure instead of presenting the run as healthy.

``GET /caption-jobs`` lists the actor's own jobs. ``GET /caption-jobs/{id}`` and
``/result`` return the status and frozen context. ``POST /{id}/cancel`` takes an
operation ID; ``POST /{id}/resume`` takes the original request with a new
operation ID and a currently authorized editor/session. Resume preserves the
image/version/generation, caption settings, model identity and previous attempt
history. Repeating either command is idempotent.

A server restart ends the job as ``interrupted``: it records the interrupted
attempt, keeps the finished ones and does not start again by itself. A person
resumes it, also from a newly opened editing session on the same unchanged
image version. After a worker crash, with ``set_and_forget`` enabled, at most
``max_auto_resumes`` (default two) automatic resumptions may occur. A valid
original session and editor lease are checked again. An expired lease puts the
job in ``waiting_for_editor``; the ordinary editor-acquisition endpoint can
resume it after granting a fresh lease for the same unchanged image version.
Only the exact generation transition checked by that acquisition is accepted;
assignment or annotation changes cannot be skipped. Recovery never acquires a
lease itself, and failure to resume does not undo a successful editor acquire.

A job that ran all of its attempts has a verdict (``caption_attempts_failed`` or
``caption_health_gate_failed``). It is not resumed by request: resume returns
``caption_job_attempts_exhausted`` and the person starts a new caption. Worker
crashes are still resumed automatically, within ``max_auto_resumes``. A failed
job's status carries a plain ``message`` naming the last attempt's problem; the
code stays in ``error`` and the attempts keep their model output. The canvas no
longer re-submits such a job on its own.

Jobs wait while admin compute suspends new automation. Loss of image authority,
session validity, model selection or class-map identity stops a job. Result
publication repeats the guarded image check while recording artifact references.
There are no annotation or filesystem label writes: the canvas applies a chosen
caption through the ordinary human-controlled save. The default queue permits
eight pending caption jobs per user (server setting
``caption_jobs.pending_per_user``); the runtime's global request limits still
apply. Legacy MLX-specific image-size retry policies are not applied to this
registered Transformers runtime.

Confirmed-snapshot caption batches
----------------------------------

Administrators start ``POST /caption-batches`` with ``dataset_id``, an existing
``snapshot_id``, an operation ID, the same caption/settings dictionaries,
``sample_size`` (zero means all confirmed members), and ``sample_seed``.
Native stress-plus-random selection preserves dense, varied and empty examples
when sampling. Incoming records and unapproved edits are excluded. One heavy
worker executes the same caption/QA helper sequentially over pinned pixels and
frozen label hints. Annotators' manual editing and saving continue during the
automation pause. No inference result saves annotations automatically.

Every attempt writes one atomic evidence file. The controller verifies its
case identity and retains its raw output in the artifact store before recording
the attempt in SQLite. A server restart ends the run as ``interrupted``; it does
not start again by itself. Resuming it reuses successful retained cases, records
an interrupted attempt and does not regenerate already successful captions.
Retries after a worker crash have both a per-image attempt limit and a bounded automatic-resume
count. Expired admin authority requires an explicit resume from a valid admin
session. Cancellation and per-image timeout terminate only the owned heavy
worker group. Complete evidence survives removal of the private working files.

``GET /caption-batches`` lists the actor's jobs; ``GET /{id}`` and ``/result``
return status and the snapshot/recipe identities. ``GET /{id}/captions`` pages
through retained proposals (``offset``, ``limit`` up to 100). Cancel and resume
take a new operation ID. The admin catalog supplies exact request defaults.

Optional pilot checks reuse the existing native degraded-rate, elapsed-time,
stress-sampling and one-sided Wilson calculations. They require a generated
sample, actual prompt-budget events, bounded runtime projection and acceptable
recovery rates. Their scope is the hosted sequential local-Qwen runner; they do
not claim certification of the legacy parallel/MLX launcher. A completed batch
can have ``certification.status=not_certified``. In particular, a positive
confidence bound cannot certify an exact zero true recovery rate from a finite
sample: that combination stays visibly unmet. ``certified_pilot_id`` permits a
subsequent run only when the pilot passed for the same snapshot, recipe and
immutable model identities. No synthetic generation result is GPU qualification.

Metered provider caption recipes
--------------------------------

Current-image jobs and confirmed-snapshot batches also accept
``provider="openai"`` with ``provider_options`` containing a permitted ``model``,
``detail`` (low/high/auto, plus original only when explicitly allowed by the
operator's model metadata), ``max_output_tokens``, optional ``reasoning_effort``,
and ``service_tier`` (default, or its standard alias). An administrator must
configure the provider credential, permitted dataset/models, current prices,
token limits and spending limits first. Catalog responses expose permitted
models and option names; credentials remain inside the gateway.

The paid runner changes only the visual/text generation primitive. The existing
caption pipeline still selects windows, builds each prompt, merges descriptions,
performs requested refinement and recovery, and generates/verifies instruction
QA. Each crop call, text-only merge and QA call goes through the spending ledger.
Caption and QA stages read the same encoded-coordinate working image, including
when a source TIFF would normally rotate on opening. Ledger provenance keeps
the original source hash while each visual call records the pixels it sends.
Local sampling knobs (temperature, top-p/top-k and presence penalty) are rejected
when explicitly populated. The remote model's generation policy and the
separate provider options apply. One permitted provider model is used for every
stage; a local model ID cannot silently select a different paid model.

Paid runs use CPU orchestration without loading a local neural model. The
gateway sends requests to the fixed Responses endpoint with image inputs where
needed and ``store=false``. Exact prompts, options, derived pixels, raw results
and reported token usage are retained. The API's image-input structure is
documented at https://developers.openai.com/api/docs/guides/images-vision.

Every stage has a stable identifier derived from the job, image, attempt and
stage number. After interruption, the same attempt replays settled stages from
their retained results. An uncertain dispatched call is never automatically
sent again. A failed transport cannot become a new paid attempt through the
native caption or QA recovery loop. Cancel and the gateway's dispatch admission
serialize in SQLite: cancellation committed first prevents the next external
call. A request already sent may finish and be billed; its result cannot bypass
the current image/session or snapshot authority checks. Unfinished paid attempts
do not consume a new attempt number merely because the controller restarted.
During a GPU-heavy window, future paid stages pause too. A reservation caught
between preparation and dispatch remains undispatched until restoration; resume
uses that same stage ID. Cancellation while paused releases its reservation.
The per-image timeout excludes this waiting period. Already dispatched provider
requests may settle while the local GPU job runs.

The direct ``POST /api/hosted/providers/caption`` route uses the same dispatch
pause check. While automation is paused it returns ``409`` with
``runtime_automation_paused`` without contacting the provider. Its reservation
remains available for a retry with the exact same operation ID and request
after restoration; this does not create a second reservation. A retained,
completed result can still be replayed during the pause without a provider call.

Paid jobs under ``/caption-batches`` are sequential Responses workflows. The
separate asynchronous Batch workflow described below uses ``/paid-batches``.
Pilot results identify their scope as ``hosted_sequential_metered_responses``.
They certify only the measured recipe and frozen snapshot, never unmeasured
provider quality, live charges, throughput or GPU capacity. Local verification
uses a transport double with the real pipeline, authorization, artifact store
and spending ledger; it makes no external requests.

Asynchronous provider Batch jobs
--------------------------------

``POST /tools/paid-batches`` accepts either the current assigned image's exact
editor/version/generation context, or an administrator's confirmed snapshot
and optional image subset. The Remote Batch jobs dialog freezes and previews
that input before submission. It uses the existing combined caption-and-QA
Batch prompt builder and collector in ``run_openai_caption_batch_smoke.py``:
one structured response per image, including the configured QA requirements,
glossary, label hints, grounding rules and catch-up questions. This is a
different recipe from sequential window captions, merging and QA generation.
The preview displays the exact first-image prompt and reservation ceiling.
Job status adds ``cost``: images, the summed reservation, the charges settled
from reported usage and how many images are settled (microdollars). The dialog
shows the reported cost and, while images are unsettled, the reservation; the
saved-jobs list shows each job's reported cost. The canvas offers **Remote
dataset captions…** only for datasets with a permitted Batch model, or with
earlier batches still to review.

Only models with an explicit operator-supplied ``batch`` price and token-limit
record are offered. No discount or live price is guessed. Images are uploaded
to the fixed provider Files API using their shared encoded-coordinate working
view, followed by the frozen JSONL. New prepared rows freeze both original
source identity and working-view identity in the reservation fingerprint. Upload
audit records retain both hashes, and filenames match the actual image encoding.
An older unsent reservation keeps its original immutable request and fingerprint;
missing or incompatible working-media descriptors, or a different saved upload
hash, stop it with ``media_policy_upgrade_required``. Review the current image
and start a new operation; the old upload and JSONL are not rewritten. Dispatched
or unknown submissions are never rewritten or resent. Batch creation
uses ``/v1/responses`` and the documented 24-hour completion window
(https://developers.openai.com/api/docs/guides/batch). Every image has a stable
ledger entry. One transaction checks every source version, current authority,
provider revision, cancellation flag and automation phase before marking those
entries dispatched. A heavy local job pauses future submission; an already
accepted remote Batch continues and may incur usage.
The eight-pending-job limit includes remote running jobs and unknown submissions;
archiving a running job does not release that slot. Prompt preparation spills to
disk and checks the 200 MiB JSONL bound before reserving budget or uploading.
Submission reads retained rows in bounded pages and streams the frozen JSONL
artifact. Per-image reservation checks and the final whole-batch dispatch check
avoid revalidating the entire population for each individual upload.

The controller retains the exact JSONL, remote status, raw output/error files,
parsed captions, QA and reported usage. It rejects unexpected or duplicate
output IDs before the native collector runs. Each row settles only from actual
reported usage; missing usage remains unresolved. A lost Batch-creation reply
becomes ``submission_unknown`` and is never resubmitted automatically. Recovery
requires the provider Batch ID to match the recorded input file and job metadata.
Restart recovery also finishes collection after provider completion, including
the interval before local results and usage were committed.

Recording a verified terminal provider response also makes its outstanding
ledger rows unresolved in the same transaction, before downloading or parsing
output. Malformed output therefore cannot strand a dispatched reservation.
A local transport error alone does not prove that a remote Batch has finished.
Startup repairs older stranded rows only from retained terminal evidence bound
to the same remote Batch and input file; this repair makes no provider calls.

``GET /api/hosted/providers/calls?unresolved_only=true`` shows whether each
unresolved call can be reconciled. After checking the provider's records, an
administrator records the confirmed charge, including zero, with an explanation
through ``POST /api/hosted/providers/calls/{id}/reconcile``. The workspace has no
**Paid services** entry while paid captioning is not offered. Linked Batch calls
require verified terminal evidence, including after backup restoration. Active batches remain
unavailable for this action. The list pages unresolved calls so older unfinished
bills are not hidden behind completed calls.

Collection and manual reconciliation serialize in the ledger. Later collection
retains captions and usage without overwriting an already confirmed charge; a
different reported charge is retained as an audit discrepancy. Repeated
collection cannot bill the same row twice. Billing status is returned separately
from the immutable proposal digest, so confirming a bill does not invalidate a
caption awaiting review.

Outputs remain proposals. ``/captions`` pages them; ``/verify`` checks captured
image versions and classes; ``/apply`` requires the normal current editor and
proposal digest. Applying preserves objects and previous captions. Archive and
restore change list visibility without deleting data. Backup restoration checks
the frozen sources, billing links and every retained artifact reference.

Local evidence exercises the real prompt/collector, ledger, restart recovery,
backup closure and browser preview-to-explicit-save flow with the fixed-host
transport replaced by a test double. It does not qualify live provider limits,
quality, latency, charging or remote service behavior.

Applying a retained proposal
----------------------------

``GET /{id}/images/{image_id}/proposal`` returns the caption, optional generated
QA, original annotation version, evidence digest and quality findings.
An administrator explicitly accepts it with ``POST .../apply`` and the normal
editor/version/generation context plus ``proposal_sha256``. The transaction
keeps objects, preserves existing ``alternate_captions`` and records provenance;
replacing the primary caption also preserves its previous text as an alternate.
The image must still be confirmed at the captured version and class-map version.
Accepting another image's proposal may advance the dataset revision without
invalidating this image. Exact command retries recover their original receipt.

Admin compute priority
----------------------

Native DQE and pruning admissions pin SALAD heads attached to the captured
dataset snapshot. Pruning inherits its saved scene/object recipes as defaults;
explicit request fields take precedence. Cache aliases may merge only when
their content hashes and byte counts match. A conflicting same-name head is an
admission error, never an implicit replacement.

Native ``dqe_review`` uses a retained, current DQE parent and its exact snapshot.
The parent session artifacts and the administrator-configured registered Qwen
package are pinned and copied to the isolated worker. The browser supplies a
parent analysis ID and point ID, never a model directory. Capture history keeps
the parent job and registered model identity even if review fails. The original
native VLM review entrypoint runs in the confined child; no deterministic
substitute declares a review successful. Parent freshness and administrator
authority are checked at admission, dispatch and result retrieval.

``begin_heavy(context, spec, operation, payload, drain_timeout=30)`` opens one
exclusive window:

1. ``pausing`` closes new automation admission and emits a pause event.
2. ``draining`` lets active requests finish; queued requests stay suspended.
   At the deadline, remaining active requests are cancelled and their workers
   terminated. Heavy computation never starts while ordinary work remains active.
3. ``unloading`` stops ordinary workers, then ``heavy`` runs the job in a separate
   child process.
4. ``restoring`` reloads owners that were loaded or loading at the pause boundary
   and are still marked active, then returns
   to ``available``. Queued work is authorized again before dispatch.

An owner already unloaded by the idle timeout stays unloaded. Its next request
loads it normally; a heavy job does not resurrect every historical user/model.
Restoration initializes the ordinary SAM/classifier adapter. Optional Qwen
models and neighbor SAM slots remain lazy, so ``ready`` is adapter readiness,
not proof that every optional model is resident in GPU memory.

Success, model failure and cancellation all enter restoration. Cancelling a
heavy job before unloading leaves the original workers intact. An individual
reload failure is visible on that owner and retried on its next request. If a
worker cannot be stopped or an active request cannot drain, automation remains
failed instead of running heavy and ordinary work together. Manual editing and
annotation storage must remain outside this supervisor throughout.

``wait()`` waits for a request's computation, not for the entire restore phase.
Show the global phase until restoration finishes. A bounded event callback
provides best-effort notifications; missed events must be reconciled from status.
The integrating event stream must filter private actor/owner details. Notification
delivery is not a prerequisite for the pause barrier or a proof of UI acceptance.

Bounds, unloading and restart
-----------------------------

Defaults are 32 queued requests per owner, 128 total pending requests, 128
registered owners, 1,024 retained request records, 128 MiB of queued payloads and
64 MiB of retained results. One protocol frame is at most 64 MiB. Old terminal
records and result bodies can be evicted; clients must handle
``runtime_result_not_retained`` by requesting fresh authorized work. Oversized
results fail explicitly. These are host-memory bounds, not a GPU admission
policy or a claim that 128 model instances fit in memory.

Idle workers unload after 15 minutes by default. The next request reloads them.
Cancelling a running request or detecting a crash drops that owner's worker;
the next request receives a fresh instance. State from a dead SAM predictor is
never assumed to survive. Pending dataset requests are interleaved between
actors while preserving each actor's order.

An atomic, fsynced journal records request identities and terminal states, without
pixels, payloads, model configuration or results. On restart, unfinished requests
become ``interrupted`` and are never replayed. Requests that a normal stop ends
are ``interrupted`` too (``supervisor_closed``), also when the service manager
signals the workers directly; only a person's cancellation is ``cancelled``. Even previously completed results
must be recomputed if their bodies were lost. Register active owner configurations
again from the canonical server settings after restart.

A journal write failure closes automation admission and kills active workers;
manual storage remains independent. Repair the storage problem before recreating
the supervisor. If shutdown cannot join an outstanding callback, the exclusive
lock stays held and ``runtime_shutdown_incomplete`` is raised, preventing a
second manager from competing with it.

Evidence and remaining acceptance
---------------------------------

Installed SAM3 recipes and private presets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An administrator installs a ``sam3_recipe`` package with its recipe file,
retained crops and classifier artifacts, then attaches exact model identities
to a dataset. Its SAM3 and optional extra classifier are installed components.
The registry, preset endpoints and canvas bridge support dispatching
``sam3_recipe_chain`` to the user's private worker. The default ``tator.html``
does not include the saved-package ``sam3Cascade*`` controls. Its visible
**Start cascade** control belongs to the separate SAM3 text-prompt workflow;
it is not a saved-package selector. The installed recipe API and executor are
described in `Hosted saved SAM3 recipes <hosted_sam3_chain.rst>`_. The old
per-recipe executor was incomplete, so numerical GPU equivalence has not been
established.

Cascade presets are scoped to an account and dataset, with revision checks and
idempotent save/delete receipts. Downloaded ZIPs contain settings and installed
recipe identities. Import requires those same attached versions; it cannot
install model code or weights. Existing local full-model ZIP packages must be
installed by an administrator before a hosted preset can reference them.

Qwen requests inherit dataset ``context`` and ``labelmap_glossary`` only when
the corresponding request field is absent. Explicit empty values override the
defaults. Current-image jobs freeze these fields in their durable input; batch
jobs use the confirmed snapshot's settings. Retries and reconnects reuse that
input even after guidance changes. The caption controls initialize untouched
fields with the guidance and preserve subsequent edits. Saved EDR recipes keep
their own glossary and prompts.

Native ingestion receives two separate immutable inputs: the confirmed dataset
snapshot and an explicitly selected set of unassigned Incoming images. Candidate
media and annotation versions are captured before compute and pinned for the
worker; analysis history retains the candidate-set identity. Assigned images
are rejected. Ingestion does not approve candidates or save annotations.
Its selected whole-image SALAD head must belong to the frozen dataset settings,
with matching retained bytes. Native SALAD training uses the confirmed snapshot
and does not consume Incoming candidates.

An Incoming diversity task is one ``heavy_jobs`` entry with ``operation``
``ingestion``. Its inputs (``candidate_image_ids``, ``salad_head_id``) and the
object comparison settings (``object_aware``, ``object_weight``,
``detector_confidence``) are accepted without being listed in
``allowed_parameters``. The task needs the base model of the attached SALAD
head among its verified ``cache_inputs``. To compare detected objects it also
needs DINOv3 ViT-B/16 there, named by ``model_environment``
(``DINOV3_TORCH_MODEL_ROOT`` on a CUDA server, ``MLX_DINOV3_MODEL_ROOT`` on
Apple Silicon); without that entry the launcher shows the object choice as
unavailable. A CUDA example, reusing the DINOv3 files a pruning task already
lists::

    "ingestion": {
      "label": "Incoming diversity",
      "factory": "services.hosted.native_analysis:NativeAnalysisAdapter",
      "operation": "ingestion", "device": "cuda:0", "timeout": 90000,
      "allowed_parameters": [],
      "config": {
        "native_root": "/var/lib/tator-hosted/native-heavy", "timeout": 90000,
        "cache_input_roots": ["/srv/tator-models"],
        "cache_inputs": [
          {"namespace": "models",
           "relative_path": "native-dinov3/facebook--dinov3-vitb16-pretrain-lvd1689m/config.json",
           "path": "/srv/tator-models/native-dinov3/facebook--dinov3-vitb16-pretrain-lvd1689m/config.json",
           "sha256": "<sha256 of the file>", "size_bytes": 0},
          {"namespace": "models",
           "relative_path": "native-dinov3/facebook--dinov3-vitb16-pretrain-lvd1689m/model.safetensors",
           "path": "/srv/tator-models/native-dinov3/facebook--dinov3-vitb16-pretrain-lvd1689m/model.safetensors",
           "sha256": "<sha256 of the file>", "size_bytes": 0}
        ],
        "model_environment": {"DINOV3_TORCH_MODEL_ROOT": "models/native-dinov3"}
      }
    }

The `model example <../deployment/hosted/models.example.json>`_ holds this task
together with ``dqe`` and ``pruning`` tasks for the thorough recipe (DINOv3,
C-RADIO and SAM3), and the Standard and Stronger class predictor tasks, each
with its CLIP backbone as a ``clip`` cache input. A task's ``description`` is
shown in the launcher. Replace every ``sha256`` and ``size_bytes`` with the real
values (``sha256sum`` and ``stat -c %s``). A directory named in
``model_environment`` must contain exactly the listed files: list every file of
the C-RADIO package, including its Python sources, not only the three the
example shows. The SALAD heads attached to the dataset and the dataset detector
are added at admission; they are not listed here. A start that finds a listed
file missing, outside ``cache_input_roots`` or different from its recorded
checksum is refused with that reason, before any compute.

The detector is not configured here. At admission the server pins the weights
of the dataset's current detector from its artifact store, copies them into the
job's private directory under ``models/object-detector/`` and records the model
ID, identity and weights hash with the job. The child refuses to run object
comparison without those exact weights. Detection runs inside the job on the
task's ``device``, in the heavy window, not through the per-dataset detection
queue. The newest completed Incoming diversity result of the dataset supplies
its retained object-descriptor cache as a further verified input, when one
exists. A dataset whose detector is an RF-DETR model needs the ``rfdetr``
package in the server environment, as interactive detection does.

Human review of saved captions and QA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Administrators can open an image and choose ``Review captions and QA``. The
dialog shows the saved primary/alternate captions and each question and answer,
including migrated ``captions`` records. Each entry can be accepted, rejected,
marked for correction, or returned to unreviewed, with an optional note.
Proposal dialogs also disclose generated QA before it is saved.
Inactive historical records do not suppress the current primary or expose their
questions as active review targets. Imported ``text`` aliases are displayed and
hashed using the same effective wording as export; an empty legacy hash does not
qualify nonempty alias text. Untouched raw aliases and metadata survive canvas
saves and reloads.

Review uses the same editor lease, image version, generation and durable command
receipt as annotation saves. The server records the reviewer and time; the
original model output, validation, quality, provider and provenance fields remain
in the annotation history. A content hash binds the decision to the exact
question and answer. Editing that text makes the decision ineffective until it
is reviewed again. A subsequent box edit preserves both the language annotations
and their evidence.

Ordinary annotator saves cannot create or alter human review stamps. Existing
digest-bound decisions can remain as historical evidence after a text edit;
older imported decisions without that binding require administrator editing to
change the reviewed wording. The protection applies to both imported captions
and current alternates, including QA stored in their metadata.

An annotator also cannot qualify new QA by supplying ``machine_validated`` in a
save request. The stored caption's ``backend_job_id`` must identify a completed
server job for that same account, image, annotation version and editor generation.
The question, answer, verifier evidence, quality report and retained result
reference must match its durable output. Verified server-side proposal application
uses the exact retained proposal instead. Ordinary later saves preserve this
evidence. A text correction can be saved, but a content digest prevents the old
machine qualification from applying to the new wording. The native exporter then
checks it again and requires human review where appropriate.

The first-pane ``Caption image + Q&A`` action carries the original QA, quality,
job identity and evidence through its existing canvas save path. Local browser
coverage verifies a subsequent box edit and page reload preserve those fields;
the model output in that test is a fixture, not a measurement of model quality.

Create a new confirmed snapshot to export newly reviewed data. Existing snapshots
remain frozen. Human acceptance does not waive the native exporter's machine
validation or corpus checks: for example, its class-coverage requirement can
still require structured metadata QA. The local integration check exercises the
actual CPU exporter before and after explicit review, including changed-text
invalidation; it does not qualify generated language from real model weights.

``tests/test_hosted_runtime.py`` uses real child processes and the production
protocol/scheduler/journal with a small non-ML adapter. It covers user and dataset
isolation, serialization, queue limits, immutable inputs, authority changes,
admin pause/drain/restore, failure/cancellation, idle unload, configuration
changes, controller death, restart recovery and journal failure. It does not
prove model extraction, annotation saves during GPU work, tool parity, VRAM fit,
latency or throughput.

The model adapters and canonical API now have focused CPU composition checks,
including the real native statistics child and durable publication. These checks
use model doubles for neural inference and do not qualify real model weights.
Before hosted rollout, measure two annotators plus an admin using the complete
first-pane workflow on the target CUDA machine. Verify image navigation, preloads, SAM prompting,
class prediction, detector pipelines, Qwen/caption paths, stale-result rejection,
manual saves during a heavy window and recovery after failure. Record actual GPU
peak memory and latency before choosing device placement or admission limits.
