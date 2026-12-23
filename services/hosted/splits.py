"""Explicit capture grouping shared by split changes and training admission."""

from utils.run_split import annotation_capture_groups

SPLITS = ('train', 'val', 'test', 'unsplit')


def capture_groups(annotations):
    # One reading of capture identities for hosted splits and every training run.
    return annotation_capture_groups(annotations)
