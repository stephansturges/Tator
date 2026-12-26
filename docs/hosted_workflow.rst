Hosted dataset and annotation guide
===================================

Use this guide to create a hosted dataset, share annotation work, review it and
export the approved result. Images and saved annotation versions live on the
server. Users sign in to the same installation; they do not exchange working
folders. Existing source files are copied into immutable storage, never edited.
For a one-screen start, see :doc:`hosted_quickstart`.

.. contents:: On this page
   :local:
   :depth: 2

Where work lives
----------------

The workspace names the selected dataset above the view title, and its views
show their counts. An administrator's **Confirmed** view is the confirmed,
canonical dataset used by analysis, training and dataset exports. **Incoming**
shows all pending images, with their tranche and annotator where assigned.
**Tranches** groups reserved and assigned work; **Review** lists images waiting
for review, filtered by tranche or annotator. Uploading, assigning, saving or
submitting does not add an image to the canonical dataset. Confirmed background
images are valid members of the canonical dataset even when they contain no
boxes. Empty annotations alone do not make an image Incoming.

Every image state has one name throughout the workspace:

* **Incoming**: not yet confirmed.
* **Not assigned**: in Incoming and free, in no tranche.
* **Assigned to** a person: given to an annotator in a tranche.
* **Waiting for review**: submitted by its annotator.
* **Returned for changes**: sent back with feedback (shown in the warning colour).
* **Confirmed**: approved into the dataset. The action that does this is **Approve**.

**Show** in Incoming narrows the list on the server: **All Incoming**, **Not
assigned**, **Needs a decision** (an import marked the image for review, for
example duplicate copies with different labels, or an imported label conflict is
open), **With labels** and **Without labels**. Search, totals and **Select all
matching** use the same filter. When the dataset came from an import, a line
under the title summarises the newest import, and its link shows the images that
need a decision. To decide, open the image: **Imported labels** compares the two
label sets when the import kept both. When it kept only one (imports made before
importer v5), check and correct the boxes on the canvas and approve the image;
approving ends the decision.

**Select all matching** selects up to 5,000 eligible images, including those not
yet displayed; only Not assigned images can be selected in Incoming. The next
200 images load by themselves as the end of the grid nears. **Load more
images** adds 100 at a time and **Load all remaining** loads the rest, with a
warning above 2,000.

Administrators can also select by dragging. Press the mouse anywhere in the
grid, on a card or between cards, and drag: once the pointer has moved a few
pixels a rectangle appears, and every selectable image it touches is selected
in addition to what was selected before. Hold **Alt** (**Option** on a Mac)
while dragging to deselect instead. Near the top or bottom edge of the window
the page scrolls and the rectangle keeps growing, across everything loaded and
the pages that load on the way. **Esc** during the drag puts the selection back
as it was. A click without dragging still opens the image, and the checkboxes
and Shift-click work as before; Ctrl-, Cmd- and Shift-clicks on a card keep
their browser meaning. Dragging selects with the mouse only, so touch screens
scroll as usual. One selection holds at most 5,000 images. The selection bar
stays at the top of the window while scrolling.

What a selection can do depends on the view. In Incoming, **Create tranche from
selection** reserves the images in a new tranche and, with **Assign now**, gives
them to an annotator; one selection can put at most 500 images into a tranche,
and the bar says so when more are selected. In Confirmed, **Set training split**
works on the selection; confirmed images cannot be handed to an annotator. In
Review the selection can be approved.

**Show boxes** draws each image's boxes over its thumbnail, in the class
colours of the canvas. The boxes are those of the version the card describes:
the confirmed version in Confirmed, the current draft or submission elsewhere.
A polygon is drawn as its box, a box of a retired class is grey, and at most
300 boxes are drawn per image (the card says when there are more). The choice
is remembered in the browser and is on by default.

Only the cards near the visible part of the grid hold their picture and text;
the others are empty frames of the same size, filled as they come near. A long
grid therefore stays quick, and the browser's own find-in-page reaches only the
cards near the window; use **Find images** to search all filenames. When the
tab is opened again, the grid is redrawn only if its first page has changed.

Administrators can act on the selection from the Incoming grid, after one
confirmation that states the count:

* **Approve selected** approves the selected images that have labels, as they are.
* **Confirm as background** records the selected images without labels as having
  no target objects, then approves them.

Each image is checked like a single approval: the version and owner it had when
selected, no open editing tab, not in a tranche and no pending decision. Each
image has its own receipt, so a retry never approves twice. The selection is
sent in batches of 250; skipped images are reported by reason and left unchanged.
Use these only after checking the images.

The address keeps the dataset, view, tranche and filters, so **Back** and
**Forward** move between views and tranches and a reload returns to the same
place. Image cards open the canvas with ``image``, ``queue`` (except in
Incoming, where the server derives each image's tranche scope), ``dataset`` and
``view``, plus ``tranche``, ``q`` (search), ``filter`` (the Show value) and
``annotator`` when set. Returning with ``at=<image>`` loads pages until that
image's card is shown, up to 20 pages, and highlights it. Switching dataset
clears the search and filter; a tranche link for another dataset shows the
current dataset's tranches instead.

Annotators use **My tranches** to open their own assigned or returned images.
See `Named annotation tranches <hosted_tranches.rst>`_ for the complete group
workflow, progress definitions and ownership rules.
**Submitted work · all datasets** tracks images they have handed over, including
datasets where they have finished every assignment. That progress list does not
grant access to the submitted pixels or annotations.

While annotating, save and review controls sit in a floating panel at the bottom
right. On screens at least 1100 pixels wide the image is laid out beside the
expanded panel, never under it; on narrower tablets the panel floats over the
image until it is minimized. Use the minus button to minimize the panel to a
small pill that shows the save status; the choice is kept for the rest of the
browser tab, including after **Submit & next**. The canvas page fits the window
under the administrator navigation. Annotation needs a screen at least 768
pixels wide; on a phone the page shows a short notice and a way back instead.
The image list shows filenames, and its search box only narrows that list; it
never changes the open image. Back returns to the workspace view, search, filter
and annotator the image was opened from and scrolls to the last image you were
on. Workflow messages no longer push the canvas down. Administrators
also have a top navigation bar: **Datasets**, **Data Quality Explorer**,
**Dataset pruning**, **Data ingestion**, **Train models**, **Server jobs**,
**Tools & models** and **Analysis presets**. These are the only entries for those
tools; on a phone the bar folds behind **Administrator tools**. Leaving
annotation for an analysis saves the current image and releases its editing
reservation first; a failed save keeps you on the image. These destinations use
the hosted dataset and its versioned analysis results, and every dialog names
the dataset it opened for. **Train models** holds **Class predictor** and
**SALAD descriptor**. When the server runs the `admin workbench
<hosted_workbench.rst>`_, the tool entries except **Class predictor** open the
full original tools instead and **More tools** appears. The administrator navigation is never shown to
annotators. A link that opens a tool (``?tool=``) or a result (``?analysis=``)
opens it once and then leaves the address, which keeps the result's dataset.

Pages open in the Dark theme unless another one was chosen in this browser,
whatever the system setting. The theme button, in the workspace header and in
the annotation panel, switches between Dark and Light. Double-click it for the
Pip-Boy theme; a click then switches its green and amber colors, and another
double-click leaves it. In the workspace, Shift+click (Shift+Enter from the
keyboard) does the same as a double-click. The choice is kept in the browser and
applies to the workspace, the annotation canvas, the workbench and the short
pages that explain a refused or unknown link. Keyboard focus is outlined in the
theme's accent colour, and text fields keep a visible border in every theme.

Dark and Light share one set of parts (``ybat-master/tator_theme.css``): square
2px corners, 1px rules, Schibsted Grotesk for text and IBM Plex Mono for labels
and numbers (served from ``/fonts``, SIL Open Font License; without them the
system faces apply). The main action of a view is filled with the accent colour;
other buttons are outlined; buttons that remove or reject are outlined in red;
unavailable buttons keep a dashed edge and muted text. The colours of boxes and
classes drawn on the image do not change with the theme.

A link to the canvas, a pruning result or the workbench that is opened while
signed out leads to the sign-in form and, after signing in, to the page that
was asked for. Only those pages of the same server are followed this way. An
address that does not exist shows a short **Page not found** page with a link
to the workspace; programs calling the API still receive JSON.

**Admin workspace** returns to the selected dataset. **New dataset** sits beside
the dataset picker and **People** beside the account. The toolbar holds the
dataset's **Classes**, **Dataset guidance** and **Export & recovery**; **Add
images** and **Recall assigned work** appear in the views where they apply
(Incoming, and Incoming or Tranches). With no dataset yet, **New dataset** is the
primary action and dataset actions are disabled. **Server jobs** lists all
analysis and training jobs for the dataset and starts with the quick, read-only
tasks; a job opened for one tool is titled with the tool and dataset. It freezes
the confirmed input versions and schedules heavy work; it does not select which
annotation tools users are allowed to use. A training task states its split rule:
splits set on the dataset are used, and unsplit images are split for that run
only. Failed jobs show a readable reason; the full log stays on the server. A
named analysis page shows an explicit setup message if its runtime is not
configured on this server.

When you come back to the workspace tab, the view counts reload, and so do the
Confirmed, Incoming and Review grids unless you are in the middle of something
there: a selection, an open dialog, more than one page loaded, an import, typing
in a field, or a list loaded in the last ten seconds. The Tranches views follow
the same rule. On a phone, the view tabs and dataset actions wrap onto more
lines instead of running off the screen.

Large work lists load compact image identifiers and filenames in bounded pages
within the selected queue. Annotation versions and editing ownership are checked again when an
image is opened; faster navigation does not reuse an old permission to edit.
SAM preloading runs only when a SAM model is configured for the hosted account.
Image switching loads the latest review feedback with the image instead of
downloading every past annotation version. Every canvas request carries the
tab's session proof, so opening an image needs no separate account check. The
current image is saved first; the old image's editing reservation is then
handed back while the next image opens. The next image is painted as soon as
its record arrives, from bytes already downloaded, and editing stays blocked
until the server grants this tab its editing reservation. **Submit & next**,
**Approve & next** and **Return** continue on the same page when the next image
uses the same panel controls; otherwise the next image loads as a new page, as
before. After an image is shown the page dispatches a ``tator:image-shown``
event naming the image and the images being preloaded, nearest first.

Once the current image is ready, the browser downloads the next eight images in
the displayed list in the background, nearest first and three at a time. These
full-resolution bytes stay in a temporary, per-tab cache; annotations and
editing permissions are checked afresh when you open an image. Saving, approving
or changing images lets downloads already under way finish and holds back ones
not yet started; the cache clears when the account changes or the page closes.
It keeps at most 256 MiB of encoded image data, skipping images larger than
32 MiB until you open them. No extra model inference runs for prefetching.
The two nearest images (up to 12 MiB each) are also decoded ahead, and their
image records are read ahead so the next picture is painted at once. A record
read ahead is checked on arrival: the editing reservation is granted only for
the version it names, the image's version and queue membership are read
again, and if the version changed the image is opened afresh as a new page.

A canvas page can stay open through hundreds of images. It keeps only the last
four opened images decoded; an image further back is downloaded again when you
return to it. When there has been no mouse, key or tool activity for two
seconds, the canvas redraws four times a second instead of on every display
frame, and any input brings it straight back to full speed.

The hosted server compresses public JavaScript and CSS for browsers that support
gzip and lets browsers revalidate those files when reopening a page. JSON
replies under ``/api/hosted/`` larger than 1 KiB are gzip-compressed for such
browsers too; image bytes are sent unchanged. Updated
files receive new content validators. Dataset responses and authenticated pages
remain uncached. The annotation page loads its labeling tools; the larger graph
library and the dataset pruning module load separately, on the pages that use
them.

The normal route through the workspace is::

    Administrator: Add images -> Incoming (not assigned)
                                     |
                       Create tranche -> assign it
                                     |
    Annotator:              My tranches -> save drafts
                                     |
                                Submit & next
                                     |
    Administrator:                 Review
                              /               \
                  Return for changes       Approve & next
                         |                       |
                    Same tranche           Dataset (confirmed)
                                                 |
                                          Frozen snapshot
                                                 |
                                    Analysis / training / export

An administrator can also annotate unassigned Incoming images and approve them
directly. Archiving removes current membership while retaining saved history
and earlier snapshots.

.. list-table:: Who can work on an image?
   :header-rows: 1
   :widths: 22 30 30 18

   * - Image state
     - Administrator
     - Annotator
     - In canonical snapshots?
   * - Not assigned
     - Edit, assign or approve from Incoming
     - No access
     - No
   * - Assigned or returned
     - Inspect; explicitly recover ownership before editing
     - Assigned person edits it through My tranches
     - No
   * - Submitted
     - Edit, approve or return it in Review
     - Track submission status; no image editing or download
     - No
   * - Confirmed
     - Edit, analyze, split, export or archive
     - No annotation access
     - Yes, while active
   * - Archived
     - Inspect archive records and restore through Export & recovery
     - No active work access
     - Excluded from new snapshots; older snapshots stay intact

Assignments choose the responsible person; an editing reservation chooses that
person's active browser tab. A second tab cannot silently take over. Stale tabs
and late tool results cannot replace newer work. The same source image in two
datasets has separate assignments and annotation histories, even when its stored
image bytes are shared.

First day: administrator
------------------------

1. Choose **New dataset**, enter a name and **Classes, one per line**, then
   **Create dataset**. Classes can be added later through **Classes**.
2. Open **People** and add each person with a username, the name shown in
   Tator and a role. Either set their password yourself, or choose an invitation
   and copy the one-time link shown at the top of the dialog. Tator sends no
   email: send the link and the username privately yourself. The invitation page
   shows the username, and after the password is saved the sign-in form is
   filled in with it.
3. Select the dataset, open **Incoming**, then **Add images**. Images alone are
   enough to start. Existing YOLO labels can accompany image uploads; use the
   reviewed migration workflow for a dataset with caption history.
4. Select Not assigned images and create a named tranche. Add instructions and
   choose **Save as Draft** or **Assign now** with an annotator. A tranche may
   contain up to 10,000 unfinished images; add them in selections of at most 500.
   The annotator can submit completed images individually.
5. Open **Tools & models** to check installed assistance and the dataset's model
   selections. Manual annotation works when no models are configured.
6. As submissions arrive, open **Review**. Inspect an image, make any corrections,
   mark **Annotations checked** or **No objects to label**, then use
   **Approve & next**. To request more work, fill **Feedback for the annotator**
   and choose **Return for changes**.

**Approve selected images** in Review approves a selection without opening each
canvas. Use it only after reviewing those images. Outcomes are recorded per
image, so inspect reported conflicts or failures before assuming the whole
selection was approved.

In **People**, each account shows whether the person can sign in, has an
invitation link that is not used yet, or has no password yet. **Save changes** applies a name, role or
**Disable access** change. **Set password** replaces their password directly;
**New invitation link** or **Password reset link** creates a one-time link, and
an open link can be cancelled. Password, role and access changes sign out
existing sessions while preserving assignments and saved work.

Each annotator's row also shows **Accepted into datasets**: how many images an
administrator approved from their submissions (each image counted once), the
date of the last one, how often their work was returned for changes, and the
count per dataset. **Boxes** counts the boxes in those accepted images, taken
from the person's last approved submission of each, and splits their work
into boxes drawn (new), edited (moved, resized or given another class) and
removed, compared with what the image held when it was assigned, such as
pre-labels. Both counts run all time until **Reset count**, which starts them
again from zero at that moment; reviews and history are kept.

**Pay per box** sets an annotator's price per box and its currency; leave it
empty for no pay. Their row then shows **Handed in**: the images they
submitted since the last reset, the boxes in them and what those earned. An
image counts once, at its latest hand-in, as soon as it is submitted, so images
still waiting for review are included and listed. One returned for changes
stops counting until it is handed in again; one you withdraw keeps counting.
Every box in a handed-in image counts, including pre-labels they kept. The
annotator sees the same total roll up after each hand-in. **Reset count** also
starts the earnings again from zero, for example after paying them. If an image
that counted before the reset is handed in again later, only the boxes above
the number already counted are added. A reset made while no price was set paid
nothing, so it does not count here.

**Jackpot** is a game you switch on per annotator, with your own numbers for
each: **Boxes per spin** (how many handed-in boxes earn a spin), **Chance to
win**, **Boost** (minutes) and **Boxes count ×** (1.5, 2, 3 …). After a win,
every box handed in during the boost counts that many times, and with a price per
box the extra boxes are **paid**. Boosts never stack: a win during a boost only
adds its minutes. The server draws each spin and keeps it. An image's boxes count
towards spins once, so handing the same image in again adds only extra boxes. Spins already earned
stay when an image is returned. A
returned image loses its bonus until it is handed in again. The person's row shows
the bonus boxes, spins played and won, and a running boost.

After ten wrong passwords for one username, signing in is paused for 15
minutes. Setting a new password, by a link or by an administrator, ends that
pause for the account, so a reset works at once. A disabled account that enters
its correct password is told that it can no longer sign in and should ask an
administrator. Its open images stay assigned; People shows how many, and
**Recall assigned work** in Incoming hands them to someone else.

**Remove** hides an account permanently and stops it signing in; its past work
and review history stay attributed to it, and its username cannot be reused.
It is refused while the person still owns unfinished or submitted images, so
review, recall or move those first. You cannot change your own role or access,
or remove yourself, and the last active administrator stays protected.

The **Tranches** list shows open tranches, Draft and Active, by default. Closed
tranches remain available through **Status**. A Draft is private to
administrators until **Assign tranche** gives it to an annotator.

The version the server runs is at the right end of the administrator bar in the
workspace, for example *Version 1.1.0 · 9bc3980 · released 23 Dec 2026*: the
release number, the commit and the commit's date. A server started from a source
checkout shows *development*. When the server is updated, open workspace and
annotation pages show **New version available: please reload**.

First day: annotator
--------------------

1. Open the invitation, set your password, and **Sign in**.
2. Choose a dataset and open a group in **My tranches**. Continue into its canvas,
   which shows the dataset, tranche, filename and save status. The image list
   stays within that tranche.
3. Draw or correct annotations, edit captions, and use available assistance as
   needed. Changes save automatically; **Save now** requests an immediate save.
   Check the save status before handing work over or closing the tab.
   The server health pill above it is green when the server is answering and
   everything has reached it. Amber means assistance tools or the server need
   attention, or changes have waited 20 seconds. Red means work is at risk: the
   server is not answering or nothing has saved for a minute. Keep the tab open
   then, because unsaved edits stay in it. Click the pill for the reason.
   Blue, with **New version available: please reload**, means Tator was updated
   while the page was open. **Reload** in the note below the pill saves the open
   image first; if anything cannot be saved it says so and the page stays as it
   is. **Later** closes the note; the pill keeps saying it, and clicking the
   pill offers **Reload** again. The page never reloads by itself.
4. Inspect the complete image. Select **Annotations checked** for finished labels,
   or **No objects to label** for a reviewed negative image with no objects.
   An empty annotation alone is not a reviewed negative example. Drawing a box
   clears **No objects to label** automatically, with a note.
5. Choose **Submit & next** for this image. It leaves your editable work and goes
   to the administrator. Other assigned images stay editable; no whole-dataset
   submission is required. Submitting first checks what the server requires: an
   image without boxes needs **No objects to label**. If the server still refuses
   the handoff, the message says why and editing continues on your saved work;
   reopening the image does not retry the refused submission.
   Moving on with Space or → hands nothing over, but for three seconds a note at
   the top right asks **Submit previous image?**. **Yes** ticks that image
   **Annotations checked** (an image without boxes **No objects to label**) and
   submits it, while you carry on with the next image. If you do nothing, the note
   fades and the image stays with you. ← and Tab never offer it. An image with
   boxes that is also ticked **No objects to label** is not offered.

   When an administrator pays you per box, each hand-in plays a short slot
   machine at the top right: your total since the last reset rolls up to its new
   value, lands with a cash-register sound and a shower of coins, and on a phone
   vibrates. Handing in several images in a row adds a streak, and passing a
   round figure (1, 2, 5, 10, 20, 50 …) is celebrated. The coin chip under the
   save status keeps the total in view; click it to see it roll again. The
   speaker button on the toast turns sound and vibration off in this browser.

   If your administrator switched on the jackpot, a second chip counts your
   handed-in boxes towards the next spin. When it is full a slot machine opens:
   click **Spin**, or **Later** to keep the spin for the chip. Three of a kind
   starts a boost, and the banner at the top shows what each box you hand in
   counts and the time left. Another win during a boost adds time.
6. Follow **Submitted work · all datasets** in the workspace. A returned image
   reappears at the front of its tranche's queue with feedback. Its boxes are kept, but **Annotations
   checked** (or **No objects to label**) is cleared. Correct it, check it again
   and submit again.

**Classes & requests** in the workspace also shows the administrator's dataset
guidance and what each class means. Use it, or **Request a class** in the
canvas, when the existing list is insufficient. Choose **Send request** with a
reason. Continue with the existing classes until an administrator resolves it.

Annotation tools in the first pane
----------------------------------

The image opens in the **Label Images** canvas. Available assistance depends on
installed model packages, the dataset configuration and your current editing
permission. **Tools & models** shows what is selected. Auto Class, SAM, detector
and caption controls, and the Qwen detection and Detection Recipe panels, whose
model is not set up for the dataset are hidden behind one line that says what is
missing. A tool that fails after you draw a box keeps
the box as drawn, and a detector batch reports how many images ran and failed.
Folder-based Batch recovery (**Scan recoverable artifacts**, **Adopt artifact**)
does not exist in hosted mode, and the remote Batch manager appears only for a
dataset with a configured paid caption provider.

A box can also be drawn without clicking. Press **B** with the pointer at one
corner, move to the opposite corner and press **B** again, or click; or hold
**B** while moving and let go. It always starts a new box, even on top of
another one, and SAM and Auto Class treat it like a dragged box. You can zoom or
right-drag to pan before setting the second corner. **Esc**, clicking outside
the image or opening another image cancels it. The key is **Trace a box** in
**Customize keyboard shortcuts**.

Boxes are clipped to the image edge when you finish drawing, moving or resizing
them (never shifted). A box or polygon with no area inside the image is removed
from the canvas with a short note, so what you see is what is saved. Repeated
polygon corners are merged; a polygon needs three distinct corners around an
area. **Draw polygons (P)** switches to polygon drawing, and an image that
already has polygons opens in polygon mode. To change the class of an existing
box, click it, then pick the class in the list or press its class key. The
first ten classes have number keys by default (1-9, then 0), shown beside each
name in the class list and in the help sheet; a number another shortcut already
uses (1 runs SAM3 similarity) is left to that shortcut, so out of the box the
first class has no key and the second to tenth use 2-9 and 0. Keys set in
**Customize keyboard shortcuts** take precedence. Without a selected box, the
class applies to the next box. Space and → open the next image
and ← the previous one, only when focus is not on a button, checkbox, link,
menu, the annotation panel or a dialog. Tab also opens the previous image, even
after clicking a panel button (not while typing in a field or inside a dialog);
Shift+Tab moves between buttons and fields.

The top row of the annotation panel holds **Undo**, **Redo**, **Delete box** and
**Help & keys**. Undo and redo cover the open image's boxes and polygons (each
finished drag, deletion, class change or tool result is one step); the result
saves automatically like any other edit, and the history starts again on each
image. **Delete box** removes the selected box, which is how a touch screen
deletes. **Help & keys**, or the ``?`` key, opens a sheet with the mouse, touch
and keyboard basics and the full shortcut list. The list also stays at the
bottom of the left panel, as in the workbench, with **Customize keyboard
shortcuts** under it. Keys added by the
hosted canvas (⌘ on a Mac instead of Ctrl):

* Ctrl+Z undo; Ctrl+Y or Ctrl+Shift+Z redo (text fields keep their own undo).
* Ctrl+S saves at once instead of opening the browser's save dialog.
* Ctrl+Enter is **Submit & next** (annotators) or **Approve & next**
  (administrators). It follows the same checks as the button, so the image must
  be ticked **Annotations checked** or **No objects to label** first.
* Ctrl+0 fits the image to the canvas again.
* C (no modifier) ticks or clears **Annotations checked**, so C then Ctrl+Enter
  finishes an image without the mouse.

Reloading the page with unsaved edits restores them at once and saves them when
the saved version is unchanged and no other tab of yours holds the image; a
draft that involves a sent command, or another open tab, keeps the explicit
**Recover my draft** step.

The mouse wheel zooms by how far it turns, about a quarter per notch, so a
12-megapixel image reaches its smallest objects in a few notches; Shift + wheel
and right-drag pan. On a touch screen one finger draws, moves and resizes like
the mouse (a tap selects, a double tap closes a polygon) and two fingers pinch to
zoom and move to pan; the page itself does not zoom or scroll.

The image list also shows the images before the one you opened in the same
queue, so earlier work can be reopened from the list.

.. list-table:: Canvas assistance
   :header-rows: 1
   :widths: 27 45 28

   * - Controls
     - Use
     - Required configuration
   * - Manual boxes, polygons and classes
     - Draw and correct the image's annotations
     - Dataset classes; no model required
   * - Auto Class
     - Suggest a class for a new or selected object; optional clarity guard
     - Dataset class predictor with labels mapped to dataset classes
   * - SAM Mode; Point Mode; Multi-Point Mode
     - Interactive box or point segmentation, positive/negative points and SAM
       box refinement; Preload SAM prepares the current image
     - Your installed SAM model; classifier for combined Auto Class operations
   * - SAM3 Text Prompt; Run SAM3; Start cascade
     - Text-driven segmentation, optional windowing, or sequential text prompts
       through Run cascade
     - Installed SAM3 model with native prompt support
   * - SAM3 similarity prompt (use selected box(es))
     - Use selected positive/negative boxes as visual examples
     - Installed SAM3 model with native prompt support
   * - Run detector (current image); Detector mode
     - Region, Full image or Windowed (SAHI) detection; loaded-work batch controls
       operate on the images available in this canvas
     - Administrator-selected Dataset detector, YOLO or RF-DETR
   * - Detection Recipe; Run recipe on image; Run recipe on next N
     - Apply the dataset's saved multi-stage detection recipe
     - Administrator-selected Dataset detection recipe and its installed components
   * - Qwen 3 object detection; Run detection engine
     - Propose objects from the current image and supplied context
     - Permitted local Qwen model
   * - Qwen 3 captioning; Caption image; Caption image + Q&A
     - Generate image captions and questions/answers; Preview image prompts
       shows the request before generation
     - Permitted local Qwen model, or an enabled paid provider where offered

You can go on drawing, moving or resizing while SAM or Auto Class works on an
earlier box. If the tool fails, finds nothing, or is paused or switched off
meanwhile, that box stays as you drew it. The next image opens once the tool has
finished.

Running a tool can add or refine draft annotations. Inspect the result before
submitting or approving the image. A completed inference does not itself approve
an image or change canonical membership. Retained caption-batch results remain
proposals until explicitly applied. Dataset exports and dataset-wide analysis
are administrator workspace actions, rather than annotator downloads.

Your SAM selection and image cache belong to your account. Local Qwen requests
and class-predictor instances are also private to each user; selecting your SAM
model does not change another annotator's selection. The administrator selects
the dataset class-predictor package and its class mapping. Direct detector and
saved Detection Recipe requests share the dataset's inference queue and run one
at a time on that instance. Multiple users can therefore annotate independently
without sharing their interactive SAM state.

Administrators install server-configured packages and select **Dataset detector**,
**Dataset class predictor** and **Dataset detection recipe** in **Tools & models**.
Each model label must map to a dataset class. **No class predictor** turns Auto
Class off for the dataset, and **Remove from server…** deletes an installed
class predictor that no dataset uses. **Your segmentation model** lets
each user choose any installed SAM1 or SAM3 model with **Use this SAM model**.
SAM availability is installation-wide, not a dataset permission. Backend
capabilities still matter: the Apple MLX SAM3 bridge supports point and box
segmentation; text and find-similar prompts require the native SAM3 runtime.

**Saved SAM3 recipes** manages which installed recipe packages are attached to
the dataset. These packages are distinct from the visible **Text prompt cascade**.
Saved-package execution and account/dataset-scoped preset APIs are documented in
`Hosted inference runtime <hosted_runtime.rst>`_ and
`Hosted saved SAM3 recipes <hosted_sam3_chain.rst>`_; their legacy package-cascade
controls are absent from the default annotation layout.

During administrator heavy compute, the tool status can show that assistance
is paused or reloading. Manual annotation and saving remain available. A pause
does not approve drafts, hand work to someone else or discard their saved state.

Paid captioning is not offered in the workspace yet, so no **Paid services**
entry is shown. The server-side provider gateway and its API remain for
operators, with allowed datasets, models and spending limits; credentials stay on
the server. An interrupted provider reply can leave a reservation unresolved;
check the existing job or bill before starting another request. Confirming a
charge requires administrator confirmation of provider usage, and a linked remote
Batch must have a verified terminal status. Local verification uses provider
transport doubles; it does not establish live price, throughput or model quality.

Corrections, returns and ownership recovery
-------------------------------------------

In **Review**, an administrator can correct a submitted image before approving
it, or return it with feedback. The submission, corrections and feedback remain
in history. **Return for changes** restores the original annotator's editing
access and clears the image's checked (or no-objects) mark, keeping its objects,
captions and the review note, so the annotator confirms it again after fixing.
The submitted version stays in history.

Before returning an image, **Mark a problem** lets the administrator drag red,
numbered boxes on it: each mark adds its number on a new line of the feedback
(``1. ``, ``2. ``…) so the explanation for each place can be typed or dictated
there, with the computer's own dictation. While marking, a red banner sits on
the image and every drag draws a mark; it never adds or moves an annotation
box. **Undo mark** removes the last mark and its empty line; zoom and pan keep
working while marking. Marks and notes not yet sent are kept in the browser for
that image, so leaving it or reloading does not lose them, and **Approve** is
refused while marks are drafted. The marks travel with **Return for changes**
(at most 50, kept within the image) and stay in the image's review history.
When the annotator opens the returned image, the marks are drawn over it with
the numbered feedback beside it; the checkbox under the feedback, or the **H**
key, hides and shows them so the boxes underneath can be edited. Marks never
catch clicks. Marks are review guidance only: they are never annotations and
never reach exports or training.

**Where an approved image goes.** Approving makes the image **Confirmed** in the
dataset it was uploaded to, at once; nothing is copied to another dataset.
Analyses, training and exports started afterwards include it, and earlier
exports and snapshots stay as they were. To check one image, choose its dataset,
open **Confirmed** and type the filename in **Find images** (the grid is in
upload order, so a new approval is not at the top). To check a batch, open its
tranche and set **Show images** to **Confirmed**. The image's **History** says
"Approved into the confirmed dataset".

After approval, administrator edits saved on the confirmed image create
new canonical annotation versions; earlier snapshots keep their earlier versions.

**History**, on each image card in the workspace and in the canvas panel, lists
who changed an image and how, newest first: added, assigned, saved (with its
box count), submitted, returned with its feedback, approved, recalled, archived
and restored. It is read-only; every saved version stays in the server's
history.

An administrator cannot edit an annotator's active assignment without an
explicit handoff. **Recover from annotator** on the image removes that assignment
and preserves the saved draft. For several images, open **Recall assigned work**
in the dataset workspace, choose the annotator, select individual images or
**Select all in this list**, enter a reason, then confirm the recall. Images
return to Incoming as Not assigned for administrator editing or reassignment, and
leave their former tranche. Submitted and confirmed images are excluded from
ordinary recall. After a recall of up to 500 images, the dialog offers **Create a
tranche from these images**, which opens the new-tranche form with exactly those
images, so they can go straight to another annotator. An administrator can
explicitly withdraw a pending submission to Incoming with a reason, for example
when its author is no longer available.

Recall invalidates old editing tabs and automated results. If any selected image
changed after the list loaded, the entire recall is rejected; refresh and review
the selection again. **Check and retry saved recall** recovers an interrupted
reply without recalling work assigned after the original command.

Use **Take over my other editing tab** only to replace your own tab's reservation.
It is offered only when the image is open in another tab or window of yours,
including one closed in the last two minutes; taking over is then safe. It never
takes work from another person: when someone else is editing, the canvas names
them when it can (otherwise "someone else") and stays view-only. The tab that
was taken over says the image continued in another tab of yours; edits made
there afterwards stay in that tab only. If the editing reservation expires
while you are signed in, use **Reconnect editing**. A session lasts 12 hours
from sign-in; activity does not extend it. When the session ends, the
canvas offers **Sign in again**: it keeps the unsent draft in this tab, opens the
sign-in page without a leave-page warning and, after you sign in, opens the same
image again, where the draft is recovered (described below).

When an administrator gives an open image to someone else or recalls it, the
canvas says so as soon as the server refuses a save or the next half-minute check
notices, and the panel shows "No longer assigned to you". Back always leaves
then, without a leave-page warning; unsaved changes stay in this tab's retained
draft. A canvas that is view-only because someone else is editing checks every few
seconds whether they left: if the image is unchanged, editing starts there with a
short note; if it changed (for example it was approved), the panel shows its new
state and **Reload image**.

Importing labels and managing classes
-------------------------------------

Class IDs remain stable when their names change. Annotators request additions;
administrators manage the class list. Each frozen dataset snapshot records the
class names and export indices used with its annotations.
Names cannot contain internal line separators, including Unicode separators.
This keeps one class name equal to one line in exported labelmaps. Older invalid
names remain readable and can be renamed by an administrator; new exports of an
invalid frozen map report the class that needs correction. Existing completed
export receipts still return their original files. After renaming, capture a new
snapshot for export; the old snapshot retains its original class map.

Retiring a class
~~~~~~~~~~~~~~~~

An administrator retires a class in **Classes & requests** with **Retire…**.
The dialog first shows what would change and changes nothing:

* how many boxes and images use the class, split into **Confirmed**, in
  progress (Incoming, Assigned, Returned for changes) and **Waiting for
  review**, and how many of those images are open on a canvas right now;
* archived images that use it;
* the dataset's model settings (detector, classifier, detection recipe) that
  link one of their labels to it.

Then choose what happens to the existing boxes:

**Merge into another class**
   Every box takes the class you pick. Its position, its identity and its
   history are kept.

**Delete the boxes**
   The boxes are removed from the current annotations. Confirmed images that
   would be left with no boxes are counted and listed. They are saved as
   background images (no objects to label) only if you tick **Save them as
   background images**. Without the tick the class is not retired and nothing
   changes: give those images other boxes first, or tick the box. Images in
   progress or waiting for review that end up with no boxes stay where they
   are for the annotator or reviewer to decide.

Confirming is one change for the whole dataset:

* Confirmed images get a new confirmed version made by the administrator.
  Images in Incoming, assigned, returned for changes or waiting for review get
  a new draft and keep their state and annotator.
* **History** on each image says what happened, for example "Class “Car”
  retired: 3 boxes merged into “Vehicle”." Earlier versions are kept.
* An image open on a canvas is changed too. Its canvas is told in a sentence
  and reloads the saved result with the current class list, after saving any
  unsent edits. Boxes a canvas still saves with the retired class are merged
  or deleted the same way. New boxes cannot use a retired class.
* A model label linked to the class links to the merge target. After a delete
  the label is ignored and the model's results for it are dropped. In **Tools
  & models** such a label shows **Ignore this label**; you can link it to
  another class there.
* Saved SAM3 recipes and cascade presets that name the class are not changed.
  They stop with a message until they are detached or the class is restored.
  The remaining classes are renumbered without gaps, so a cascade preset that
  sets an output class listed after the retired one is refused until it is
  saved again. Dataset guidance text is not edited.

Each export stands alone. Snapshots, downloads, workbench copies and server
job inputs made after the retirement leave the class out and number the
remaining classes from zero. Anything made earlier keeps its own class list
and is never rewritten.

The **Retired classes** list in the same dialog offers **Restore class**. It
puts the class back at the end of the class list and in new exports. It does
not undo the merge or the delete; the earlier versions are in each image's
history, and model settings are not changed back. A
retired class keeps its name: adding a class with that name, or approving a
request for it, says to restore it instead. The last class of a dataset cannot
be retired, and a class cannot be merged into itself or into a retired class.

An image archived before the retirement changes the same way when it is
restored. If that would leave a confirmed image with no boxes, the restore is
refused until you restore the class.

Importing the same bytes into the same dataset finds the existing image. It does
not replace saved annotations. Select images and their same-stem YOLO ``.txt``
files together in the Incoming uploader. Include one ``labelmap.txt``,
``classes.txt`` or ``labels.txt`` to map numeric class indices by name; otherwise,
the uploader asks you to confirm the dataset's current class order. Class names
must already exist. Ambiguous filenames and changed class maps are rejected
rather than guessed. A labelmap that names a class the dataset does not have is
refused before anything is uploaded. Boxes and polygons that cross the image
edge are clipped to it (never shifted), and a row with no area inside the image
is dropped. Empty sidecar files are retained as empty imported annotations, not
approved negatives.

**Add images** shows its progress at the top of the page. **Stop import**
finishes the image being sent and stops; **Resume image import** continues
after you select the same files again, skipping the images already added. One
selection holds at most roughly 10,000 labelled images; a larger one is refused
before anything is uploaded, with a suggested batch size. A file
the server refuses, for example a damaged image or a label line whose class
number is not in the labelmap, is reported and the rest of the selection
continues. Files that are neither images nor ``.txt`` labels are left out and
listed. A ZIP archive is not unpacked in the browser: unzip it and select its
images with their labels, or use the `migration tool <hosted_migration.rst>`_
for a whole dataset tree. When the import ends, a report under the Incoming
actions lists the new images, images that were already in the dataset, new
images that share a file name with a different image, clipped, repeated and
dropped label rows, imported label conflicts and the files not added with their
reasons. It stays in that browser tab until **Dismiss**.

For labeled images with EXIF rotation or reflection, use **Imported label
coordinates** to declare **Original stored pixels** or **Rotated photo viewer
pixels**. No coordinate frame is assumed for an oriented labeled import. Viewer
coordinates are converted to the original encoded grid with provenance retained;
the original image bytes remain unchanged. The upload API uses
``label_coordinate_space=encoded`` or ``exif_display`` for this declaration.
Upload and migration fully decode admitted images within the shared limits of
256 MiB input and 64 million pixels. Unsupported, corrupt or oversized media is
rejected before image membership is created.

The current working-image policy preserves encoded dimensions. Where conversion
is required, transparency is displayed on white and unsigned 16-bit values use
their high byte without contrast stretching. Original downloads and historical
inputs remain separate from these working views. See
`Encoded media and immutable working views <hosted_operations.rst#encoded-media-and-immutable-working-views>`_
for format, conversion and upgrade rules.

Conflicting imported labels are retained separately. Open the image and choose
**Imported labels** to compare the current and imported boxes on the same image.
Choose **Keep current labels** or **Use imported objects**. This requires current
administrator editing authority and an unchanged saved version. Applying imported
objects preserves captions and other existing metadata, and both annotation
versions remain in history. Replacing objects with an empty list requires an
explicit negative confirmation. An image that needs a decision (an open import
conflict, or an import that marked it for review) says so at the top of the
canvas panel, with the reason and **Compare imported labels**; the button reads
**Imported labels · N to review** while versions are unresolved. Approving the
checked image is the decision for an import review. **Approve & next** follows
the Incoming queue the image belongs to, not the **Needs a decision** filter.
The reviewed migration workflow supports larger
existing labelled dataset trees, including caption records, splits and metadata.
See `Migrating a legacy YOLO dataset <hosted_migration.rst>`_ before importing an
existing dataset tree.


Reviewing captions and questions
--------------------------------

The caption controls offer **Save as new alternate**, **Update selected**,
**Set primary** and **Delete alternate**. A primary caption and its alternatives
belong to the current image; removing a record from the current annotations does
not remove its earlier saved versions. Imported text aliases, inactive records
and extra metadata survive unrelated canvas edits.

Human caption and generated-question review decisions belong to administrators.
Open **Review captions and QA** in the canvas to inspect and decide on individual
captions and answers, with an optional correction note.
Annotators can keep that evidence while editing other annotations. Editing text
with a hosted review stamp makes that text unreviewed again; the old decision
and model evidence remain in history. They cannot add, alter or copy a review
stamp. Imported historical decisions have no content binding, so changing their
reviewed wording requires an administrator. Removing a complete caption record
is allowed and preserves its earlier immutable versions.

Machine-validated generated answers must come from a completed server caption
job for the same user, image and annotation version, or from an explicitly
applied retained proposal. Ordinary saves cannot invent that status or change
its verifier evidence. Later wording edits keep the original evidence, but the
old validation no longer qualifies the edited text for training export.

Choosing training and validation images
---------------------------------------

Browser uploads start with no split assignment. After approval, select confirmed
images and choose **Set training split**. Choose **Training**, **Validation**,
**Test** or **Not assigned to a split**, then **Preview split change**. The preview
includes other confirmed images linked by explicit capture, sequence, video,
flight, source or duplicate groups, even when they were not selected. Review the
added images and before/after counts before **Apply this split change**. No random
redistribution takes place, and Incoming images are excluded.

The complete selection commits together. If a captured version, ownership
generation or dataset revision changed, or an image has an active editor, the
change is rejected. Existing annotation versions and older snapshots remain
intact. A lost reply can be recovered with **Check pending split change**, even
after navigating away or losing the original selection.

Setting splits is optional. Training keeps the splits set here and gives every
unsplit image a train or validation place for that run only, keeping capture
groups together and holding out about a tenth of the images; the run records
the split it used and the dataset is unchanged. Training rejects capture groups
spread across splits set here. Migration does not keep source split
assignments: every imported image starts unassigned.

Snapshots, analysis and dataset downloads
-----------------------------------------

Open **Export & recovery**, then **Export confirmed dataset** for a canonical
ZIP. The named administrator tabs open analysis and training tools;
**Server jobs** retains the complete job list. Dataset captioning starts
in the annotation pane: expand the Qwen caption controls and choose
**Caption whole dataset…**, beside **Caption image + Q&A**. The dialog contains
pilot runs, whole-dataset runs, retained proposals and caption-training export.
**Remote dataset captions…** beside it opens provider Batch runs; the price
preview and explicit submission step still apply.
The current image must be saved and its annotation tools idle before a new run
captures the confirmed dataset. Continuing a certified pilot intentionally reuses
that pilot's saved snapshot. Caption generation does not apply proposals
automatically. See `Canonical inputs for analysis and training
<hosted_analysis.rst>`_ for those workflows and their qualification limits.

A snapshot fixes the approved image list, annotation versions, class map and
dataset settings at one revision. Later saves, approvals and archives cannot
change that snapshot. Incoming and submitted work are excluded.

Canonical ZIP exports contain those images, YOLO bounding boxes, class names,
captions, polygon files where present, and full annotation/provenance JSON.
Existing train/validation splits are preserved; the exporter does not invent a
new split. Downloads are administrator-only. Retrying export returns the same
durable artifact rather than rebuilding it from the current dataset.
The download is named after the dataset, the snapshot revision and the export
date, for example ``Survey-r12-20261108.zip`` (letters, digits, ``.``, ``_``
and ``-`` only). Images in the ZIP are named by their hosted image ID;
``filenames.csv`` lists each image's ``path`` in the ZIP, its
``original_filename`` and its ``image_id``.

Dataset pruning reviews one frozen confirmed version. After a later approval or
edit, its page stays open for inspection: results, families and pairs remain
readable, the header shows the analysis revision and the current revision, and
each read response carries ``earlier_version``, ``analysis_revision`` and
``current_revision``. Changing, previewing or exporting its removal plan is
refused with a message to run a new pruning analysis. **Start a new pruning
analysis** opens that task for the same dataset. **← Dataset workspace**
returns to the same dataset and its analysis result.

The snapshot materializer produces the same fixed input in an isolated directory
for analysis or training adapters. Every adapter must explicitly use this
snapshot; a legacy consumer that scans a live source folder is not automatically
covered by the hosted access rules.

When a connection or save fails
-------------------------------

If another tab logs out or editing authority expires, the canvas first retains
its latest unsent draft in this tab's browser storage, then disables editing.
The retained draft belongs to the original account and image. Sign in again in
the same tab; the image opens again and the draft is restored, or **Recover my
draft** is offered when a command was still on its way. Recovery checks
the original command's receipt and the current server version before restoring;
it cannot automatically overwrite a newer saved version. Keep this browser tab
open until recovery is complete. If browser storage cannot retain the draft, an
error says so and leaving the page still prompts about unsaved work.

The version 2 recovery journal records pending, unsent and rejected drafts
separately. Older journals remain conservatively unresolved until the original
receipt and current version can be checked. A storage failure retains the draft
in memory and keeps the unsaved-work warning active.
If you undo all changes back to the last acknowledged version, saving or leaving
the page clears an obsolete unsent or rejected draft. An unresolved server
command is still checked first, even when the canvas looks unchanged. Failure to
clear browser storage shows an error and keeps the unsaved-work warning active.
If no receipt exists after reload, recovery first retries the exact original
command. Another unknown response leaves it intact. If a replaced or expired
editing lease rejects that retry, explicit draft restoration requires an
unchanged server version and a newer editing generation. Restoring an invalid
draft still resumes retention of subsequent edits while the user corrects it.
A submit, approval or return that the server refuses with an error code, and for
which no receipt exists, never committed. The canvas then ends the handoff, keeps
editing open on the saved draft and shows a readable reason; recovery restores
the draft for correction instead of retrying the refused command again. A lost
connection shows that the work is kept and saves when the connection returns.

Archive and storage cleanup
---------------------------

Archiving removes an image or dataset from current work and current canonical
snapshots. It keeps the bytes, annotations and historical snapshots. Restoring an
archive preserves the captured annotation version: confirmed images return to
the canonical dataset; other images return to Incoming as Not assigned. Old tranche
ownership and pending submissions are not reopened. Dataset archive requires the
exact current member list and cannot bypass active annotator ownership.

Administrators archive single images from the workspace grid (**Archive** beside
**History** on each image, in Incoming, Confirmed and Review), several at once
with **Archive selected**, or from the annotation canvas (**Archive image…**).
One confirmation, with an optional reason, covers the whole selection. Each image
is archived by its own command under a short editing reservation, so an image
that is open for editing or changed since the grid loaded is left unchanged and
reported; the grid and view counts then refresh. An image in a Draft tranche can
be archived: it leaves the tranche, whose counts follow. An image assigned to an
annotator, or returned to them, must be recalled first.

Physical purge is separate and manual. The minimum retention period is 30 days.
An archived image still referenced by history, another dataset or a snapshot
cannot be physically purged. The current service preserves those references and
reports why purge is blocked. Truly unreferenced artifacts have a separate
preview and retention check; interrupted deletion can be reconciled by retrying
the same command. Reported removed bytes are logical file sizes, not necessarily
disk space reclaimed while backup pins exist.
Open **Export & recovery → Unused storage** to inspect unreferenced files and
preview eligible cleanup. Deletion requires confirmation, and every reference
is checked again before removal. A saved cleanup command can be retried after
an interrupted reply. Archiving alone does not reclaim disk space.

Technical contracts and server recovery
---------------------------------------

The following details are for integrations and operators. Everyday editing uses
the controls above; clients must preserve these rules when retrying commands or
restoring an installation.

Command identity and disclosure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Expired sessions and disabled accounts are checked again when a change commits.
Each command has an operation ID. Retrying the same command recovers its committed
outcome, including after a lost response. Reusing that ID for different content
is rejected. A version conflict requires reloading and reconciling changes;
retrying with a new ID does not bypass it.

Receipts disclose saved results only while the signed-in account has current
permission to read them. A committed save or submission can become inaccessible
after handoff, recall, reassignment or archive. In that case the server confirms
that the operation committed without returning annotation, dataset, model or
editor details. The client stops retrying that operation and keeps newer unsent
edits available for recovery. It does not apply the inaccessible saved version.
Administrator command results require current administrator authority. Unknown
legacy operation types receive the same restricted acknowledgment. The stored
command, fingerprint and original receipt remain unchanged.
An administrator-only endpoint can reject a demoted user's POST with an ordinary
403 before inspecting the command. Use the authenticated receipt endpoint to
check whether that earlier command committed; the restricted acknowledgment
does not grant access to its administrative result.

A known annotation-validation error can be corrected and saved under a new
operation ID only when the server certifies that this exact save rolled back.
The certification includes ``commit_outcome: rejected`` and its ``operation_id``.
Transport failures, incomplete responses and server errors leave the outcome
unknown: the browser retains the exact original command for retry. Authentication,
version and identity conflicts require reconnecting or reconciling first.
Rejected saves preserve the latest draft and the last acknowledged version;
unchanged invalid content is not repeatedly submitted by autosave.

Language validation and mutation preconditions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Known language fields are validated on import, save, submit and approval. QA
``validated_against`` and ``source_fields`` values must be lists or null at the
pair, metadata and validation locations, including locations shadowed by another
value. Legacy null fields, plain caption strings and unknown extension data are
preserved. Invalid input creates no annotation version. Instruction export also
checks historical snapshots before starting native processing and reports the
image ID and precise invalid field; it does not repair or omit that content.

Assignment and dataset-archive commands require a nested exact precondition for
each image: a nonempty ``expected_version`` (or legacy ``version_id``), a strict
nonnegative integer ``generation``, and an optional nonempty ``editor_id``.
Malformed entries return 422. Supplied legacy aliases and extension keys remain
part of the fingerprint; omitted defaults are not inserted. Store validation
runs only for new commands, after checking for an exact committed receipt.

Full server backup and restore
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A dataset ZIP is not a server backup. Full recovery uses an age-encrypted archive
of the SQLite authority and every registered immutable artifact, including
server-saved drafts and model files. Unsent edits and recovery journals in a
user's browser are not included. Supply only the public age recipient to the
server; keep the private identity on a separate trusted recovery machine.
Download backups and verify a restore before relying on them.

The `storage and recovery guide <hosted_operations.rst>`_ provides the setup,
backup and restore commands, external configuration checklist, and service-user
permissions. The recovery CLI uses the hosted reference enumerator and restore
validator by default.

Restore into an absent or empty destination while that destination server is
stopped. Validation checks hashes, required media and registered model files
before publishing the restored root. Sessions, invitation/reset links and editor
leases are revoked; the installation identity changes. Users log in again and
resume preserved assignments and drafts. Running inference is not resumed as a
successful annotation change. Previous backup-download files are not recursively
included in new backups.

Local component and HTTP tests do not establish deployment, GPU capacity,
complete integration of legacy consumers or a successful remote recovery drill;
those are separate acceptance steps.
