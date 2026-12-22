Hosted quick start
==================

Two short walk-throughs of the hosted workspace. Each step names the button or
view as the interface shows it. The full guide is :doc:`hosted_workflow`; tranches
are described in :doc:`hosted_tranches` and the assistance tools in
:doc:`hosted_assistance`.

.. contents:: On this page
   :local:
   :depth: 1

Administrator: the first day
----------------------------

1. Sign in with the administrator account. The workspace opens on the selected
   dataset; when a dataset was imported, it is already listed in the dataset
   picker.
2. With no dataset yet, choose **New dataset**, enter a name and **Classes, one
   per line**, then **Create dataset**. Classes can be added later through
   **Classes**.
3. Open **People** and use **Add person** for each annotator. Give them the
   one-time invitation link (valid for 24 hours; a password reset link for one
   hour), or set a password with **Set password**.
4. Open **Incoming** and choose **Add images**, or work with the images an
   import already placed there. Existing YOLO labels can accompany the images.
5. In Incoming, select **Not assigned** images (checkboxes, Shift-click, drag a
   rectangle, or **Select all matching**), then **Create tranche from
   selection**. Name it, add instructions and choose **Assign now** with an
   annotator, or **Save as Draft** to assign later. One selection puts at most
   500 images into a tranche.
6. As work arrives, open **Review**. Open an image, correct it if needed, tick
   **Annotations checked** (or **No objects to label**) and choose **Approve &
   next**. To send it back, fill **Feedback for the annotator** and choose
   **Return for changes**. Approved images move to **Confirmed**.
7. Open **Export & recovery**, then **Export confirmed dataset**, to download the
   confirmed dataset.

**Tools & models** in the canvas shows the installed assistance tools (SAM, Auto
Class, detectors, captions) and the dataset's model selections; manual
annotation works without any of them.
The theme button in the header switches between Dark and Light; a double-click
gives the Pip-Boy theme.

Annotator: your first hour
--------------------------

1. Open the invitation link, set your password and **Sign in**.
2. Choose the dataset and open your tranche under **My tranches**. The canvas
   shows the dataset, tranche, filename and save status; the image list stays
   within your tranche.
3. Draw a box by dragging on the image. Click a box to select it; drag it or its
   corners to correct it. **Delete box** (or Delete) removes the selected box.
   **Draw polygons (P)** switches to polygons.
4. Pick the class in the class list before drawing, or select a box and pick its
   class. The second to tenth classes have the keys 2-9 and 0, shown beside each
   name in the class list; 1 runs SAM3 similarity, so the first class has no
   key unless you set one in **Customize keyboard shortcuts**.
5. When SAM is set up, turn on **SAM Mode** and a box you draw is refined by
   SAM. When **Auto Class** is set up and on, it suggests the class of a new or
   selected box. A tool that fails leaves the box as you drew it. Tools that are
   not set up are hidden behind one line that says what is missing; **Tools &
   models** shows what is selected.
6. Changes save on their own; **Save now** (Ctrl+S) saves at once.
7. Inspect the whole image, then tick **Annotations checked** (key C), or
   **No objects to label** for an image with nothing to label.
8. Choose **Submit & next** (Ctrl+Enter). The image goes to review and the next
   one opens.
9. A **returned** image comes back to your tranche with the reviewer's feedback.
   Its boxes are kept, but **Annotations checked** is cleared: correct it, tick
   it again and submit again. **Submitted work · all datasets** in the workspace
   shows where your images are.
10. A session lasts 12 hours from sign-in. When it ends, the canvas offers
    **Sign in again**. Your unsent
    edits stay in the tab and you return to the same image. If a reload finds
    unsaved edits that cannot be saved at once, use **Recover my draft**.

Keys worth knowing (⌘ instead of Ctrl on a Mac):

* Space or → next image, ← previous image.
* B traces a box without clicking: press it at one corner, move, then press it
  again or click. Holding B while you move and letting go works too; Esc
  cancels.
* Ctrl+Z undo, Ctrl+Y or Ctrl+Shift+Z redo.
* Ctrl+S save now; Ctrl+0 fit the image to the canvas.
* C ticks or clears **Annotations checked**; Ctrl+Enter submits and opens the
  next image.
* W (magic tweak, when SAM is installed) refines the current box with SAM; a
  double-tap refines the selected boxes, or every box of the current class,
  and a triple-tap every box of every class on the image (you confirm a batch
  first).
* ``?`` or **Help & keys** shows every shortcut. The same list is at the bottom
  of the left panel, where **Customize keyboard shortcuts** changes them.
