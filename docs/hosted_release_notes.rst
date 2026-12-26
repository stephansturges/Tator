Release notes
=============

2026-12-26: version 1.3.1
-------------------------

* An image returned for changes is at the front of its annotator's queue.
  **Continue annotation** opens it first. In a tab that is already open it follows
  **Submit & next**; for someone who moves on without submitting it can come one
  image later. Before, it went back to its old place in upload order. A returned
  image in another tranche does not interrupt the open one.
* **My tranches** lists tranches with returned images first.
* An annotation page left open during this update must be reloaded before its
  image list can load more.
* The workflow guide says where approved images go and how to check it.

2026-12-23: version 1.3.0
-------------------------

* **Jackpot**: switched on per annotator in People. Every so many handed-in boxes
  earn a spin on a slot machine; a win makes boxes count more for some minutes.
  Boxes per spin, chance, minutes and factor are set for each person. Wins during
  a boost add time and never raise the factor. Extra boxes are paid.

2026-12-23: version 1.2.0
-------------------------

* The full Data Quality Explorer page takes one correction after another. Before,
  it refused every correction after the first, and bulk class changes were saved
  but not shown. Deleting one box of an overlapping pair works, also when the
  server's answer is lost.
* Pruning: bulk approval works for **All analysis families** after a plan was
  applied. Cards, buttons and the export manifest show the original file names.
  The hosted page shows only what works there and links to a new analysis. A
  review with **Keep** choices still opens after the dataset changed.
* **Class predictor** always opens the hosted training, whose result annotators
  can use. It offers a second recipe, **Stronger**, on servers that configure it,
  shows progress, and installs its encoder files with the predictor.
* The Standard recipe's solver works in longer rounds: training takes less time
  and depends less on where it happened to stop.
* A pruning preview or export that finished while its status was read is no
  longer reported as interrupted by a restart.
* **Tools & models** can set **No class predictor** for a dataset and remove a
  predictor that no dataset uses.
* The menu no longer lists YOLO, RF-DETR and Qwen training, SAM3 recipe mining,
  the vocabulary explorer and detection recipes. Installed detectors still work.

2026-12-23: version 1.1.0
-------------------------

* The administrator bar shows the version, the commit and its date. The deploy
  script refuses a new release that does not raise the number in ``VERSION``.
* When the server runs another version than an open page, the page says so and
  offers **Reload**. On the annotation page the image is saved first; nothing
  reloads by itself.
* A server restart stops caption work and nothing resumes by itself.
  Administrators see failed and stopped jobs under **Failed jobs**. Remote
  batches a provider already has are still collected.
* SAM3 training is removed. SAM3 for annotation, and saved SAM3 checkpoints,
  are not affected.

2026-12-14: YOLO26 detectors, Ultralytics 8.4 and annotation fixes
-------------------------------------------------------------------

It follows ``81b6977``. Deployed to a CUDA server with the deploy script; the
checks below were run on that server unless they say otherwise.

Detectors and training
~~~~~~~~~~~~~~~~~~~~~~

* End-to-end YOLO checkpoints (YOLO26) run their one-to-one head as published
  (Ultralytics ``nms=False``); the NMS setting does not apply to them. They
  need Ultralytics 8.4 or later, because 8.3 loads them without an error but
  computes different boxes; such a checkpoint is refused under an older
  Ultralytics (``yolo_checkpoint_needs_newer_ultralytics``). See
  :doc:`hosted_runtime`.
* The CUDA constraints pin Ultralytics 8.4.218. Servers built from an earlier
  release need the new wheel before a YOLO26 detector is used.
* YOLO and head-graft training name their optimizer with the Ultralytics 8.3
  rule, so the same run trains the same way under 8.3 and 8.4, and the log names
  the choice. Head grafting builds its model with the installed Ultralytics'
  parser and works again under 8.4. See :doc:`hosted_analysis`.

Annotation canvas
~~~~~~~~~~~~~~~~~

* The keyboard shortcuts are back at the bottom of the left panel, and the
  shortcut settings list no longer sits in its own inner scroll box, so the
  panel is no longer cut off.
* ``W`` (magic tweak) gains a triple-tap: every box of every class on the image,
  after one batch confirmation. A single tap still refines the current box and a
  double-tap the selected boxes or every box of the current class.
* The selected-box line reads in whole pixels and wraps instead of running over
  the image information.

Workspace and tranches
~~~~~~~~~~~~~~~~~~~~~~

* Review: **Mark a problem** draws red numbered boxes on a submitted image;
  each number starts a line of the feedback, and the marks go back with
  **Return for changes**. The annotator sees them over the returned image and
  can hide them. See :doc:`hosted_workflow`.
* People: a blocked **Remove** looks disabled and says which open work stops it.
* Administrators archive an image from its grid tile (**Archive**), several with
  **Archive selected**, or from the canvas. See :doc:`hosted_workflow`.
* The image tiles of an opened tranche draw each image's boxes, as the workspace
  grid does, so pre-labelled images can be checked before they are assigned.
  See :doc:`hosted_tranches`.

Verified
~~~~~~~~

* The tranche, workspace and training suites touched by these changes pass on a
  development Mac; the tranche view was also walked in a browser against a
  disposable instance.
* On the CUDA server the deploy script's checks passed after each release, with
  Ultralytics 8.4.218 installed.
* Detection with a YOLO26 detector, a training run, the grid **Archive**
  buttons and the triple-tap were not exercised through the deployed app; check
  them after updating.

2026-12-12: speed, scale, a new look and a deploy script
--------------------------------------------------------

.. warning::

   **This release has not run on a CUDA server.** It was exercised on a
   development Mac: the automated tests, scripted browser walks against
   disposable instances, real SAM1 on an Apple GPU, small real training runs,
   and a full-size rehearsal on a copy of a production database
   together with many of its images. Native SAM3, GPU placement,
   RF-DETR and training on a CUDA device were checked by reading only. The
   deploy script makes a database backup before it switches; keep the previous
   release for rollback and check the main workflows yourself after updating.

It follows ``f908644``.

Look
~~~~

* The workspace, the canvas, the tranche pages, the workbench and the pruning
  page share one look: a dark ground with sand text by default, a light
  variant, and Pip-Boy as before. Corners are nearly square, rules are
  hairlines, the one main action of a view is filled, destructive buttons are
  outlined in red and disabled buttons are dashed. Text, muted text, links and
  placeholders measure at least 4.5:1 against their ground in both variants.
* The page opens in the dark variant whatever the operating system prefers; a
  choice made earlier is kept. The theme button works as before.
* The two typefaces are served by the server itself (``/fonts/``); nothing is
  fetched from another site.

Annotation canvas
~~~~~~~~~~~~~~~~~

* Submit and next, Approve and next and Return no longer reload the page.
  The next image is painted from bytes and a record read ahead of time, and
  editing opens as soon as the server grants the image. Measured in a browser
  with network delay added (40 ms round trip): Next painted in about 20 ms
  instead of 160 ms, Submit and next in 150 ms instead of 950 ms, Approve and
  next in 100 ms instead of 1.8 s. On a copy of a large dataset a step
  took a median 110 ms.
* A canvas left open for hours stays light: only the last four images stay
  decoded, and an idle canvas uses about 3% of a processor core instead of 47%.
* Classes 2 to 10 have the keys ``2`` to ``9`` and ``0`` unless you set your
  own (``1`` keeps its existing meaning). ``C`` ticks **Annotations checked**,
  so an image can be finished with the keyboard alone.
* After a reload with unsaved edits the draft is restored at once when that is
  safe. When the session ends, **Sign in again** returns to the same image.
* From 1100 pixels wide the panel sits beside the image.
* A tool that cannot run says why in one line instead of showing controls.
* Direct assignments are named after their date and size instead of an
  internal identifier.
* An image that was recalled or handed on while the canvas was about to move
  to it no longer takes the place of the current image.

Assistance models
~~~~~~~~~~~~~~~~~

* Each person's worker holds one SAM network. Preloading the next image no
  longer builds a second one, and stepping quickly no longer restarts the
  worker. With real SAM1 on an Apple GPU: a first box took 0.4 s on a
  preloaded image and 1.0 s without preloading, later boxes about 70 ms, and
  ten quick steps ran three encodes instead of eleven. Box, point and
  multi-point prompts on one image reuse the same features.
* At most five workers per GPU are loaded (``runtime.max_workers``); the least
  recently used idle one makes room, otherwise the request waits and says so.
  With ``user_sam.device: "cuda"`` workers are spread over the GPUs.
* A crashed worker restarts after a pause that grows from 2 s to 60 s.
  Changing dataset or class links no longer reloads models. After an
  administrator job the open image is preloaded again.
* The status line asks the server only while something is changing.

Server under load
~~~~~~~~~~~~~~~~~

* Showing an image no longer takes the lock shared with uploads, backups and
  job preparation. With 20 simulated annotators and an administrator on 5,000
  images: 135 requests per second instead of 75, the slowest 5% of image
  requests 0.44 s instead of 6.1 s, the longest wait for that lock 0.45 s
  instead of 20 s.
* Database connections are reused. On the copy of the production database,
  measured back to back with the previous release: an image record took 2 ms
  instead of 17 ms, a grid page 8 ms instead of 24 ms (35 ms instead of 44 ms
  with box overlays), the tool status 3 ms instead of 135 ms and a dataset's
  details 2 ms instead of 39 ms (and no longer 4 to 6 s on the first request
  after a start).
* A maintenance thread checkpoints the database, removes expired sessions and
  leftover files, and keeps a disk reserve: see `Running for months
  <hosted_operations.rst>`_. ``/health`` reports ``ok``, ``degraded`` or
  ``unavailable``. Replies larger than 1 KiB are compressed.
* Thumbnails of imported images are made in the background after a start.
* Preparing a server job on a large dataset no longer syncs its folder once
  per image.
* Exports store images without compressing them again, write the archive once
  and start downloading at once with a known size.

Admin workspace and workbench
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Every administrator function and all fifteen tool entries were walked in a
  browser; none was unreachable.
* The workspace loads people, counts and filters alongside the grid.
* On a tranche page a selection made while the page refreshes is no longer
  lost, and tranche history reads a change of annotator as one line.
* Workbench: the last edits are saved before leaving, new copies open without
  a retry, older copies leave the dataset lists, Tab skips closed dialogs, and
  a dataset can be deleted after an autosave.
* A finished **Train class predictor** job shows its score per class and
  offers **Install as class predictor**, then **Set as this dataset's class
  predictor…**. Choosing it stays a manual step.

Algorithms
~~~~~~~~~~

* Cache and profile identities no longer change between restarts on Python
  3.10, where SALAD profiles and pruning descriptor caches could miss and be
  computed again.
* Incoming diversity compares in blocks: no candidates-by-references matrix
  is held in memory. Selections are unchanged.
* A pruning plan no longer stops when a box matches exactly at the threshold,
  and the split warning counts a removed image whose witness is in another
  split.
* The example configuration holds complete ``dqe``, ``pruning`` and
  ``ingestion`` tasks, and a missing or changed model file is refused in words
  when a job starts.

Deployment
~~~~~~~~~~

* ``deployment/hosted/build_release.sh`` builds a release from one commit;
  ``deployment/hosted/deploy.sh`` checks the server, backs up the database,
  switches the release, restarts both services, checks them and switches back
  if a check fails. ``tools/hosted_apply_selection.py`` archives and splits a
  dataset from a list and can undo it. See `Deploying and updating
  <hosted_deployment.rst>`_.
* A daily backup timer is included.

Second pass
~~~~~~~~~~~

Later the same day the first pass was gone over again: separate reviewers
read its changes, the open measurements were taken, and every help text was
compared with the code it describes.

Corrected:

* **Help texts.** About eighty tooltips and help lines in the hosted dialogs,
  the labeling panel, the Data Quality Explorer, the pruning and ingestion
  tabs and the training tabs were corrected or added. Among them: the
  detection-recipe overlap help had the merge direction backwards; the Data
  Quality Explorer named a 256-D SAM3 descriptor and a 2,432-D compact recipe
  where the code produces 768-D and 2,944-D; **Maximum plotted objects**
  limits the whole analysis and is now called **Maximum analyzed objects**;
  the RF-DETR resolution help gives the right multiple for each variant and
  library version; the dilate-crop fallback in Settings says that the server
  does not use it. They were checked by reading the code, not in a browser.
* **RF-DETR.** An installed RF-DETR detector failed to load when the inference
  device was given with an index, such as ``cuda:1``: the library accepts only
  ``cuda``. The index is selected separately and the plain name is passed.
* **Selection tool.** An interruption that is not a server refusal (Ctrl-C, a
  locked database) left the tool's own reservation on one image, and the next
  run was refused until it expired; it is released now. A run that stopped
  partway can be undone from its own unfinished report. A backup that cannot
  be written leaves no partial file behind.
* **Workbench.** Leaving through **← Admin workspace** after a failed save
  asks first instead of dropping the last edits.
* **Canvas.** The state line names the annotator who holds the image instead
  of the person looking at it. Closed dialogs are out of the Tab order. The
  page lets go of the annotations of saved images two steps behind and reads
  them again when one is reopened, so a long sitting no longer grows with
  every image.
* **Admin workspace.** Administrators see one line when the disk is nearly
  full. The review filter lists annotators only. A tool clicked before the
  session has loaded opens once it has. **Classes & requests** shows the open
  requests and the fifty most recently resolved ones.
* **Memory.** A failed thumbnail render no longer leaves its lock behind, and
  only the 200 most recent failed or cancelled server-job admissions are kept.
* **Exports.** The prepared archive is moved into the store instead of being
  written a second time.
* **Incoming diversity** refuses a confirmed set that is not a table of rows
  instead of scoring every candidate as new.
* **Look.** The progress bar animates only while it is shown; the encoder
  guide and the loading and task-queue notices follow the theme.
* **Documentation.** New: a `quick start <hosted_quickstart.rst>`_ for the
  first day of an administrator and the first hour of an annotator, and a
  `configuration reference <hosted_configuration.rst>`_ with every setting
  and its default. The operations guide has a troubleshooting section for the
  server's refusals, the assistance guide says when models load, and the
  example model configuration holds class predictor and YOLO training tasks.

Measured, with nothing to change:

* A worker's memory stays level. With real SAM1 on an Apple GPU over 120
  different images (preload, a box and a point on each) the worker held
  1.6 GB at image 10 and 0.8 GB at images 60 and 120 (the operating system
  took memory back in between), growing by about 0.2 MB per image at the
  end; the GPU memory in use stayed at 2.5 GB throughout.
* The rewritten Incoming diversity code selects the same images as the
  previous release on 300 random scene cases and 648 random object-aware
  cases, and as a brute-force reference on 50.
* Cache identities are the same under six different hash seeds.
* RF-DETR's training and inference calls match version 1.3.0 of its library
  when read against that version's source. No RF-DETR run was made.
* A reading of the first pass for security problems found none; the sign-in
  return address was tried with nine redirect forms and stays on the site.
* The Data Quality Explorer's map step does not hang. Timed outside the
  application with the same settings and import order: the map library took
  20 s to load, the first map of 288 objects 15 s and a map of 3,000 objects
  with 2,944-D descriptors 23 s. The library compiles itself on first use.
  In the first pass the step was tried only inside the workbench on a heavily
  loaded machine, where it did not finish in ten minutes; that walk was not
  repeated.
* A three-minute server run of mixed requests on 600 images showed no growth
  in the server's own code. It was a light run: about 430 requests, and the
  thumbnail and tool-status requests had to be left out of it.

Tried and left out:

* Keeping each class's rows in memory during a pruning plan gave identical
  plans on 25 random cases but was slower, so it was taken out again. The
  first plan of a large dataset stays slow.
* Running SAM and Auto Class clicks without saving the image first. The
  change pauses autosave while a tool runs; it passed the real-SAM check and
  the tool tests, but not with unsaved edits on the canvas, which is the one
  case it changes, and what a long wait for a worker means for unsaved edits
  was not tried.
* Skipping the hash of installed models at start when their files are
  unchanged: the hash is taken a second time elsewhere, so a start got only a
  quarter faster, and the refusal of a changed file was not exercised.
* A time limit on the Data Quality Explorer's map step with a fall back to
  PCA: its limit of five minutes would cut real maps short on a large
  dataset, and the step turned out not to hang (see above).

Updating
~~~~~~~~

* Restart the hosted and workbench services together (the deploy script does).
* The first start makes the missing thumbnails in the background
  (``TATOR_HOSTED_THUMBNAIL_WARMUP=0`` turns that off).
* SALAD heads and pruning descriptor caches are computed once more, because
  their identities are now stable.
* New automatic removals: recovery backup downloads after seven days, prepared
  export archives after fourteen days, heavy-job workspaces after three idle
  days. Each has a setting in `Running for months <hosted_operations.rst>`_.
* Class predictor training needs a ``clip`` cache input in its task, or
  internet access for the first download.

Automated checks run
~~~~~~~~~~~~~~~~~~~~

On the final commit, after the second pass:

* Hosted test suite: 451 passed, 1 skipped on Python 3.11, and the same under
  Python 3.10 with the server's library versions.
* Hosted browser tests: 51 passed.
* The legacy suites ``test_labeling_panel_layout_contract`` (152),
  ``test_dataset_linked_annotation_flows`` (156) and ``test_data_ingestion``
  (91) pass. After the first pass one colour check of the first of these was
  failing, left behind by the new look; it and two checks that today's help
  texts had broken are corrected.
* Two independent reviews, one after each pass, of the canvas, the server
  internals, the deploy tooling and the selection tool; what they found is
  fixed in this release.

Known limits
~~~~~~~~~~~~

* Workers are still one per person. Twenty active people on two GPUs means
  about ten loaded workers and a reload after each eviction.
* An assistance click made within two seconds of an edit saves the image
  first, which adds one request to that click.
* Class 1 has no default key.
* Preparing the export of a large dataset takes several minutes in one
  request.
* The first pruning plan of a large dataset is slow (about a minute for 600
  images in a small run); later plans are fast.
* Auto Class always proposes a dataset class, also on empty ground.
* Below 1100 pixels wide the panel still covers part of the image.
* RF-DETR training and installing its result remain unverified. Its calls
  were read against library version 1.3.0; ``requirements.txt`` asks for
  1.8.1 or later, so check which version the server has.
* The first use of the Data Quality Explorer's map after a start takes about
  40 s longer than later ones (the map library compiles itself), and much
  longer on a busy machine. The workbench walk of the first pass did not get
  past this step, so its pruning run was not completed; neither has been
  repeated in the application or tried on Linux.
* In the one small real training run of the class predictor, one of three
  classes was never recognised on held-out boxes. Class order, crop
  preparation and class weighting were read and are consistent between
  training and use; the experiment that would name the cause did not finish.
* Several people working at once at full size (three annotators on the
  keyboard, a tab going offline, two tabs on one image, a class retired under
  an open image) were covered only by the existing browser tests, not by a
  scripted run on a large dataset.
* Small inconsistencies found and left as they are: a map neighbor count of 0
  draws with 50 while the run summary reports all objects; the polygon detail
  slider works in opposite directions for one box and for a batch; a few
  status lines in the caption, paid batch and Data Quality dialogs show
  internal words; the look still has about 45 fixed blue values in the legacy
  pages.

2026-11-15: class retirement
----------------------------

.. warning::

   **This release is untested on a server.** Class retirement was exercised by
   the automated tests and by one browser walk against a disposable instance
   with test data on a development Mac. Nothing was run on the CUDA server or
   with the production datasets, and its timing was measured only on a
   synthetic dataset of 18,000 images. Retiring a class changes many images at
   once: make a backup first, keep the previous release available for
   rollback, and try it on a copy or a small dataset before a production one.

It follows ``b19464d``.

* **Retire…** on a class in **Classes & requests** first shows what would
  change: the boxes and images that use the class, split into confirmed, in
  progress and waiting for review, how many are open on a canvas, and the
  model settings that link a label to it. Nothing changes until you choose
  and confirm.
* Choose **Merge into another class** (every box takes the other class and
  keeps its position, identity and history) or **Delete the boxes**.
  Confirmed images that deleting would leave with no boxes are listed; they
  are saved as background images only if you tick the box, and otherwise the
  class is not retired.
* Confirmed images get a new confirmed version; images in Incoming, assigned,
  returned for changes or waiting for review change the same way and keep
  their state and annotator. Each image's **History** says what was changed,
  and every earlier version stays.
* A canvas that had an image open is told in a sentence what changed and
  reloads the saved result with the current class list. Boxes it saves with
  the retired class follow the same choice.
* A detector, classifier or detection-recipe label linked to the class
  follows a merge. After a delete the label is ignored; **Ignore this label**
  is also a choice when selecting a model.
* New snapshots, downloads, workbench copies and server jobs leave retired
  classes out and number the remaining classes from zero. Anything made
  earlier is not changed.
* **Restore class** in the **Retired classes** list puts a class back, at the
  end of the class list. It does not undo the merge or delete. Adding or approving a class whose name
  belongs to a retired class says to restore it instead.

The image grid, also untested on a server (one browser walk and timings on a
development Mac, against a synthetic dataset of 20,500 small images):

* Administrators can drag a rectangle over the grid to select images; Alt-drag
  (Option on a Mac) deselects, **Esc** cancels, and the page scrolls when the
  pointer nears the top or bottom edge. A click still opens the image and the
  checkboxes and Shift-click are unchanged. The selection bar stays at the top
  of the window.
* **Show boxes** draws each image's current boxes over its thumbnail in the
  canvas's class colours (on by default, remembered in the browser). The grid
  asks the server for them with the image list: about 1.5 times the bytes of
  the list without boxes on the test data, and at most 300 boxes per image.
* The next page of images loads as the end of the grid nears; **Load more
  images** and **Load all remaining** stay.
* Only the cards near the window hold their picture and text. With 18,000
  images loaded, a fast scroll went from a median 42 ms per frame with 35
  long tasks to 16 ms with none, and the page from 199,000 to 21,000 elements.
* Thumbnails are made in the background when an image is uploaded, and browsers
  no longer ask again for a thumbnail they hold. Returning to the tab redraws
  the grid only when its first page changed.

Automated checks run: the hosted test suite and the hosted browser tests.

Known limits
~~~~~~~~~~~~

* One selection can put at most 500 images into a tranche, and confirmed
  images cannot be handed to an annotator; the grid does not change either.
* The browser's find-in-page reaches only the cards near the window. **Find
  images** searches every filename.
* Drag selection is for the mouse. On a touch screen use the checkboxes.
* Images added by a migration import get their thumbnail on first view.
* Saved SAM3 recipes and cascade presets name their output class. One that
  names a retired class stops with a message until it is detached or the
  class is restored; it does not follow a merge. The remaining classes are
  renumbered without gaps, so a cascade preset that sets an output class
  listed after the retired one is refused until it is saved again.
* Dataset guidance and the class glossary are free text and are not edited.
* A workbench copy made before the retirement still lists the class. Edits
  there that use it are refused when reviewed; make a new copy.
* An image archived before the retirement changes when it is restored. If
  that would leave a confirmed image with no boxes, the restore is refused
  until the class is restored.
* The counts in the preview are read when it opens. Work saved between the
  preview and the confirmation is included in the change without a new
  preview.

2026-11-09: fifty-scenario walk
-------------------------------

.. warning::

   **This release is untested on a server.** Fifty user scenarios were walked
   in a browser against disposable instances with test data on a development
   Mac. SAM1, a class predictor and a YOLO model ran for
   real there; native SAM3, Qwen text generation and paid providers were
   stand-ins. Nothing was run on the CUDA server or with the production
   datasets. Keep the previous release available for rollback and check the
   main workflows yourself after updating.

It follows ``5f66d2b``.

Signing in and accounts
~~~~~~~~~~~~~~~~~~~~~~~

* Signing in from a link to the workbench, pruning or the canvas returns to
  that page. Browsers get a "Page not found" page instead of raw data.
* A new password set by an administrator ends the pause after failed
  attempts. A disabled account is told it can no longer sign in.
* An annotator with nothing assigned is told so, and one who opens an
  administrator link is told why their own work is shown.

Adding images and the admin workspace
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Stop import** and **Resume image import**, also after a reload. A bad
  file no longer blocks the selection: the good files are added and the
  others are listed with their reason. A labelmap naming classes the dataset
  lacks is refused before anything uploads.
* An import report under Incoming lists clipped, repeated and dropped label
  rows, images already in the dataset, and new images that share a file name
  with a different image.
* **History** on every image card and in the canvas panel.
* The Review and Incoming grids and the counts refresh when the window
  regains focus, unless a selection, dialog or typing is in progress.
* Returning an image clears "Annotations checked", so the annotator confirms
  again after fixing it.
* Readable muted text, field borders and a visible focus outline in every
  theme. Pip-Boy can be switched with Shift+Enter on the theme button. On a
  phone the tabs and actions wrap.

Tranches and review
~~~~~~~~~~~~~~~~~~~

* Cards show review notes and which images are open for editing. Changing
  the annotator asks first when images are open.
* An annotator whose tranche was handed on sees "No longer assigned to you",
  is told about work in other datasets, and a finished tranche offers the
  next one.
* Recall offers to make a tranche from the recalled images. **Select all
  waiting for review** selects up to 500 images.
* Tranche history reads in words. When another administrator changed the
  tranche first, the page reloads it and says so.

Annotation canvas
~~~~~~~~~~~~~~~~~

* **Undo**, **Redo**, **Delete box** and **Help & keys** (also ``?``).
  Ctrl/⌘+S saves, Ctrl/⌘+Enter submits or approves and goes to the next
  image, Ctrl/⌘+Z and Ctrl+Y undo and redo, Ctrl/⌘+0 fits the image.
* Tab now moves between controls; the left arrow still goes to the previous
  image. Wheel zoom follows how far the wheel turns.
* Touch: one finger draws and edits, two fingers zoom and pan the image.
* When the session ends, **Sign in again** keeps the draft. Leaving always
  works after an image was handed to someone else or recalled. A view-only
  canvas notices when the other person leaves.
* An image that needs a decision says why and offers **Compare imported
  labels**. SAM messages name the file.

Workbench and server jobs
~~~~~~~~~~~~~~~~~~~~~~~~~

* The Data Quality Explorer server job no longer fails when no class is
  named. Job failures are explained in words, and results show the run split
  and the training device.
* YOLO and RF-DETR server jobs show a licence box that must be ticked.
* A completed YOLO or RF-DETR training result offers **Install as detector**;
  the dataset switches to it only when an administrator sets it in **Tools &
  models**.
* Workbench training keeps the splits set on the hosted dataset for YOLO,
  RF-DETR and SAM3 and splits only the rest; test images stay out.
* **Hosted data** can open any copy. When the workbench service is stopped,
  the bar says so and offers **Reload**, and copies are refused at once.

Models and assistance
~~~~~~~~~~~~~~~~~~~~~

* The class predictor and Qwen tools no longer need a SAM model installed.
  A damaged installed model is flagged in **Tools & models** instead of
  stopping the service.
* Refusals while the server is busy read as sentences. Caption jobs stop
  after their attempts and say why; remote caption batches show the reported
  cost.

Updating
~~~~~~~~

* Restart the hosted and workbench services together.
* A YOLO or RF-DETR server job runs only when its task allows
  ``accept_tos`` in ``allowed_parameters``.
* Workbench copies made before this release do not carry the hosted splits;
  make a fresh copy before training in the workbench.

Automated checks run
~~~~~~~~~~~~~~~~~~~~

* Hosted test suite: 431 passed, 1 skipped.
* Hosted browser tests: 50 passed.
* The scenario walks for each area, against disposable instances with test
  data, and on the combined code the workbench flows (12 of 12), arriving in
  the workbench from the admin workspace (7 of 7) and the theme check
  (12 of 12).

The legacy suites ``test_labeling_panel_layout_contract`` and
``test_dataset_linked_annotation_flows`` still fail as before.

Known limits
~~~~~~~~~~~~

* Qwen runs in the workbench ignore the hosted splits. Training without a GPU
  falls back to the processor and only reports it.
* Views refresh when the window regains focus; there are no live updates.
* An image left open in a closed browser stays reserved until its
  reservation lapses.
* Exports run in one request; the time for a dataset of 18,000 images is not
  measured.

2026-11-08: workspace, canvas and workbench review
--------------------------------------------------

.. warning::

   **This release is untested.** It has not been deployed to a server, used
   by hand with real datasets, or run with real GPU training. Only the
   automated checks below have passed, on a development machine with test
   data. Keep the previous release available for rollback (see
   `Updates and rollback <hosted_deployment.rst>`_) and check the main
   workflows yourself after updating.

This release follows a review of the whole interface: the admin workspace, the
annotation canvas and the admin workbench. It follows ``b9e8be6``.

Admin workspace
~~~~~~~~~~~~~~~

* **Incoming** can be filtered to images that need a decision, images with
  labels and images without labels. **Approve selected** and **Confirm as
  background** confirm many images at once, after one confirmation that states
  the count. Each image still gets its own approval record.
* Each import keeps a report with its clipped, dropped and duplicate label
  rows, shown on the dataset.
* Each tool has one entry, the dataset name and counts stay visible, and image
  states use the same names everywhere: Incoming, Not assigned, Assigned to,
  Waiting for review, Returned for changes and Confirmed.
* Back and reload keep the open view. Returning from the canvas brings back
  the same image, filters and search.
* The Pip-Boy theme is back: double-click the theme button to switch it on or
  off, and click it to change between green and amber. The admin workspace, the
  canvas and the workbench share the choice.

Annotation canvas
~~~~~~~~~~~~~~~~~

* Submitting an image without objects no longer gets stuck, and a refused
  handoff reopens the image for editing.
* Boxes are clipped to the image while drawing, so what is shown is what is
  saved. The class of an existing box can be changed.
* The image list shows file names, and its search only filters the list.
* From 1360 pixels wide, the panel sits beside the image instead of over it.
  It can be minimised.
* Tools that have no installed model are hidden, with a one-line reason.
  Classifier and Qwen tools no longer need a SAM model to be selected.
* Back leaves the canvas. Space, Tab and the arrow keys no longer act on the
  image while a button or field has focus.

Workbench
~~~~~~~~~

* The Label Images canvas fits the screen below the bar.
* The bar follows the copy that is actually open and handles deleted copies,
  stale locks and the pending-edit count.
* Copy files are named after the original file followed by ``__`` and the
  hosted image ID.

Training
~~~~~~~~

* Datasets without split decisions can be trained, both as server jobs and in
  the workbench. Each run holds out about a tenth of the images for validation,
  keeping capture groups together, and records the split it used. The dataset
  itself is not changed. See `Analysis and dataset extension
  <hosted_analysis.rst>`_.

Import and export
~~~~~~~~~~~~~~~~~

* The importer format is now ``tator-hosted-migration-v5``. Identical boxes in
  one label file are removed. When two copies of an image have different
  labels, the removed copy's labels become an import conflict to choose from on
  the canvas. See `Migration <hosted_migration.rst>`_.
* Pruning results made on an earlier dataset version stay readable, and an
  already prepared pruned dataset can still be downloaded.
* Exports are named after the dataset, revision and date, and include
  ``filenames.csv``.

Updating
~~~~~~~~

* Restart the hosted and workbench services together.
* An inventory plan made with an earlier importer version that has not been
  applied is refused; make a new inventory. Finished imports are unaffected.
* Imports made before this release show a report derived from their stored
  run. Images they left for a decision do not show the reason, and copies they
  removed as duplicates are not offered as import conflicts.
* Workbench copies made before this release keep their earlier file names.

Automated checks run
~~~~~~~~~~~~~~~~~~~~

* Hosted test suite: 426 passed, 1 skipped.
* Hosted browser tests: 50 passed.
* Scripted browser walks against local test servers for the admin workspace,
  the canvas, the workbench and the theme.

The legacy test suites ``test_labeling_panel_layout_contract`` and
``test_dataset_linked_annotation_flows`` still fail as they did before this
release.

Known limits
~~~~~~~~~~~~

* There is no reviewer role; reviewing needs an administrator.
* Below 1360 pixels wide the canvas panel still covers part of the image.
* Changing a box's class from the keyboard needs class keys, which have no
  default bindings.
* Classifier and Qwen workers still need some SAM model installed to start.
* Opening a workbench copy can briefly report that the library is not ready;
  it retries by itself.

Related guides are listed in the `documentation index <index.rst>`_.
