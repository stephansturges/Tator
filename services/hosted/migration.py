"""Explicit, source-preserving migration from a reviewed YOLO inventory.

Inventory does not open a hosted database. Apply only consumes the exact
inventory, records new attribution, and can resume using durable receipts.
Unknown sidecars must be mapped for preservation before any dataset is created.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import threading
import time
from typing import Any

from .artifacts import ArtifactStore, open_regular
from .errors import DomainError
from .caption_semantics import caption_lifecycle, caption_text
from .class_names import parse_class_lines
from .media import HostedMedia, inspect_media, prepare_yolo_objects
from .operations import HostedOperations
from .store import HostedStore, _json
from .types import Actor, MutationContext


# v4: always clipped, empty rows dropped, duplicate copies resolved, unsplit.
# v5: also drops exact duplicate rows, records clipped rows, and imports the
# labels of a removed duplicate copy as an import conflict for a person to pick.
FORMAT = "tator-hosted-migration-v5"
LEGACY_FORMAT = "tator-hosted-migration-v1"
LEGACY_FORMATS = {LEGACY_FORMAT, "tator-hosted-migration-v2", "tator-hosted-migration-v3", "tator-hosted-migration-v4"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ROLES = {"metadata", "groups", "recipe", "salad_weights", "salad_metadata", "caption_records"}


def digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _safe_path(path: str | Path) -> Path:
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise DomainError("migration_symlink_rejected", 422, {"path": str(path)})
    return path


def _relative(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise DomainError("migration_path_invalid", 422)
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise DomainError("migration_path_invalid", 422, {"path": value})
    return value


def _file(path: Path) -> dict[str, Any]:
    path = _safe_path(path)
    before = path.stat()
    hasher = hashlib.sha256()
    with open_regular(path) as stream:
        descriptor = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino) != (descriptor.st_dev, descriptor.st_ino):
            raise DomainError("migration_source_changed", 409)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise DomainError("migration_source_changed", 409, {"path": str(path)})
    return {"sha256": hasher.hexdigest(), "size_bytes": before.st_size}


def _walk(root: Path) -> dict[str, Path]:
    root = _safe_path(root)
    if not root.is_dir():
        raise DomainError("migration_root_invalid", 422)
    result = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = _safe_path(Path(directory) / name)
            mode = path.stat().st_mode
            if name in files and not stat.S_ISREG(mode):
                raise DomainError("migration_special_file_rejected", 422)
            if name in files:
                result[path.relative_to(root).as_posix()] = path
    return result


def _read(path: Path, maximum=16 * 1024 * 1024) -> str:
    with open_regular(_safe_path(path)) as stream:
        value = stream.read(maximum + 1)
    if len(value) > maximum:
        raise DomainError("migration_metadata_too_large", 413, {"path": str(path)})
    return value.decode("utf-8-sig")


def _objects(text: str, width: int, height: int, classes: list[str], *, clip: bool = True, key: str,
             dropped: list | None = None, clipped: list | None = None,
             duplicates: list | None = None) -> list[dict]:
    """YOLO rows to pixel boxes. Boxes are always clipped to the image (``clip``
    is kept for older callers and plans). Line numbers are recorded in the
    optional lists: ``dropped`` for a row left with no area inside the image,
    such as a zero-size box; ``duplicates`` for a row with the same class and
    the same clipped geometry as an earlier row (only the first is kept); and
    ``clipped`` for a kept row that crossed the image edge."""
    result = []
    seen = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            label = int(fields[0])
            values = [float(value) for value in fields[1:]]
            if not 0 <= label < len(classes) or any(not math.isfinite(value) for value in values):
                raise ValueError("class or coordinate")
            polygon = None
            if len(values) == 4:
                cx, cy, w, h = values
                xmin, ymin, xmax, ymax = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            elif len(values) >= 6 and len(values) % 2 == 0:
                polygon = list(zip(values[::2], values[1::2]))
                xmin, ymin = min(values[::2]), min(values[1::2])
                xmax, ymax = max(values[::2]), max(values[1::2])
            else:
                raise ValueError("unsupported YOLO row")
            edges = (xmin, ymin, xmax, ymax)
            xmin, ymin, xmax, ymax = [min(1.0, max(0.0, value)) for value in edges]
            # Count a row as clipped when it really crossed the edge, not when
            # centre/size arithmetic lands one float step past a touching edge.
            crossed = any(value < -1e-9 or value > 1 + 1e-9 for value in (values if polygon else edges))
            if xmin >= xmax or ymin >= ymax:
                if dropped is not None:
                    dropped.append(line_number)
                continue
            # Convert endpoints first. Multiplying a normalized span separately
            # can reconstruct an edge just outside the image (e.g. 640 + 1 ulp).
            # Keep the store's strict pixel bounds; only round this conversion
            # inward when floating-point subtraction/addition crosses the edge.
            x, y, right, bottom = xmin * width, ymin * height, xmax * width, ymax * height
            w, h = right - x, bottom - y
            if x + w > width:
                w = math.nextafter(w, 0.0)
            if y + h > height:
                h = math.nextafter(h, 0.0)
            if w <= 0 or h <= 0:
                if dropped is not None:
                    dropped.append(line_number)
                continue
            points = ([[min(1.0, max(0.0, x)) * width, min(1.0, max(0.0, y)) * height] for x, y in polygon]
                      if polygon else None)
            identity = (label, x, y, w, h, tuple(map(tuple, points)) if points else None)
            if identity in seen:
                if duplicates is not None:
                    duplicates.append(line_number)
                continue
            seen.add(identity)
            if crossed and clipped is not None:
                clipped.append(line_number)
            item = {"id": "legacy-" + digest([key, line_number, fields])[:24], "class_index": label,
                    "bbox": [x, y, w, h]}
            if points:
                item["polygon"] = points
            result.append(item)
        except (ValueError, OverflowError) as error:
            raise DomainError("migration_label_invalid", 422, {"image": key, "line": line_number, "reason": str(error)}) from error
    return result


def inventory(source_root: str | Path, *, mapping: dict | None = None, clip_boxes=True) -> dict:
    """Hash all declared inputs; return a reviewable plan without creating state.

    mapping.files assigns an explicit role/association to otherwise unknown
    sidecars. mapping.image_metadata preserves per-image group IDs and other
    reviewed metadata. External model/recipe files require individual paths in
    mapping.external_artifacts. An external annotation overlay may be supplied
    explicitly as mapping.overlay_root; no global registry is scanned.
    """
    root = _safe_path(source_root)
    mapping = json.loads(_json(mapping or {}))
    if set(mapping) - {"files", "image_metadata", "external_artifacts", "overlay_root", "label_coordinate_space", "image_coordinate_spaces"}:
        raise DomainError("migration_mapping_unknown_fields", 422)
    coordinate_spaces = mapping.get("image_coordinate_spaces", {})
    if (not isinstance(coordinate_spaces, dict)
            or any(value not in ("encoded", "exif_display") for value in coordinate_spaces.values())
            or mapping.get("label_coordinate_space") not in (None, "encoded", "exif_display")):
        raise DomainError("label_coordinate_space_invalid", 422)
    paths = _walk(root)
    if mapping.get("overlay_root"):
        overlay = _safe_path(mapping["overlay_root"])
        if overlay == root or overlay.is_relative_to(root):
            raise DomainError("migration_overlay_must_be_external", 422)
        paths.update({"@overlay/" + name: path for name, path in _walk(overlay).items()})
    files = {name: {"path": str(path), **_file(path), "role": "unknown"} for name, path in sorted(paths.items())}
    explicit = mapping.get("files", {})
    if not isinstance(explicit, dict):
        raise DomainError("migration_mapping_invalid", 422)
    for name, definition in explicit.items():
        _relative(name)
        if name not in files or not isinstance(definition, dict) or definition.get("role") not in ROLES:
            raise DomainError("migration_mapping_invalid", 422, {"path": name})
        files[name].update({"role": definition["role"], "association": definition.get("association", {})})
    for number, definition in enumerate(mapping.get("external_artifacts", [])):
        if not isinstance(definition, dict) or definition.get("role") not in ROLES:
            raise DomainError("migration_mapping_invalid", 422)
        path = _safe_path(definition["path"])
        if path.is_relative_to(root):
            raise DomainError("migration_external_artifact_inside_source", 422)
        files[f"@external/{number}"] = {"path": str(path), **_file(path), "role": definition["role"], "association": definition.get("association", {})}
    labelmaps = [name for name in ("labelmap.txt", "classes.txt", "labels.txt") if name in files]
    if not labelmaps:
        raise DomainError("migration_labelmap_missing", 422)
    lists = [parse_class_lines(_read(paths[name])) for name in labelmaps]
    classes = lists[0]
    if any(value != classes for value in lists) or len({name.casefold() for name in classes}) != len(classes):
        raise DomainError("migration_labelmap_ambiguous", 422)
    for name in labelmaps:
        files[name]["role"] = "labelmap"
    for name in ("data.yaml", "data.yml"):
        if name in files:
            # Preserve arbitrary training config, but do not execute or follow
            # its paths. Actual membership is the explicitly inventoried tree.
            files[name]["role"] = "metadata"
    flat = any(name.startswith("images/") for name in files)
    split = any(name.startswith(prefix + "/images/") for name in files for prefix in ("train", "val", "test"))
    if flat == split:
        raise DomainError("migration_layout_ambiguous", 422)
    layout = "flat" if flat else "split"
    active_overlay = "@overlay/" if mapping.get("overlay_root") else ".annotation_overlay/"
    images = []
    coordinate_blockers = []
    # A basename sidecar can be selected only if its image association is
    # unique in that scope. Mirrored paths remain available for collisions.
    image_names = [name for name in files if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                   and (name.startswith("images/") if flat else
                        any(name.startswith(split + "/images/") for split in ("train", "val", "test")))]
    # Count both global and split-local associations once. Caption aliases must
    # use the same ambiguity rules without rescanning every image per candidate.
    caption_relative_counts = {scope: Counter() for scope in ("", "train", "val", "test")}
    caption_stem_counts = {scope: Counter() for scope in caption_relative_counts}
    for image_name in image_names:
        image_path = PurePosixPath(image_name)
        relative_label = PurePosixPath(*image_path.parts[1 if flat else 2:]).with_suffix(".txt")
        for scope in (("",) if flat else ("", image_path.parts[0])):
            caption_relative_counts[scope][relative_label] += 1
            caption_stem_counts[scope][image_path.stem] += 1
    consumed_labels = set()
    for name, entry in files.items():
        parts = PurePosixPath(name).parts
        if PurePosixPath(name).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if flat and parts[0] == "images":
            split_name, relative = "unsplit", PurePosixPath(*parts[1:])
        elif not flat and len(parts) > 2 and parts[0] in {"train", "val", "test"} and parts[1] == "images":
            split_name, relative = parts[0], PurePosixPath(*parts[2:])
        else:
            continue
        entry["role"] = "image"
        media_info = inspect_media(paths[name])
        if media_info.source_sha256 != entry["sha256"]:
            raise DomainError("migration_source_changed", 409)
        width, height = media_info.width, media_info.height
        key = relative.as_posix() if flat else f"{split_name}/{relative}"
        source_label = (PurePosixPath("labels") if flat else PurePosixPath(split_name, "labels")) / relative.with_suffix(".txt")
        # Flat legacy DQE overlays use the normalized split token 'train'.
        overlay_split = "train" if flat else split_name
        candidates = [f"@overlay/labels/{overlay_split}/{relative.with_suffix('.txt')}", f".annotation_overlay/labels/{overlay_split}/{relative.with_suffix('.txt')}", source_label.as_posix()]
        found = [candidate for candidate in candidates if candidate in files]
        for candidate in found:
            if candidate in consumed_labels:
                raise DomainError("migration_label_collision", 422, {"path": candidate})
            consumed_labels.add(candidate)
            files[candidate]["role"] = "labels"
        current_label = next((candidate for candidate in found if candidate.startswith(active_overlay) or candidate == source_label.as_posix()), None)
        label_text = _read(Path(files[current_label]["path"])) if current_label else ""
        coordinate_space = coordinate_spaces.get(key, mapping.get("label_coordinate_space"))
        dropped_rows, clipped_rows, duplicate_rows = [], [], []
        if label_text.strip() and media_info.orientation != 1 and coordinate_space is None:
            coordinate_blockers.append({"kind": "label_coordinate_space_required", "images": [key], "orientation": media_info.orientation})
            objects, coordinate_provenance = [], None
        else:
            objects, coordinate_provenance = prepare_yolo_objects(label_text, classes, media_info,
                key=key, label_coordinate_space=coordinate_space, dropped=dropped_rows,
                clipped=clipped_rows, duplicates=duplicate_rows)
        captions = []
        caption_paths = []
        relative_label = relative.with_suffix(".txt")
        # Only the selected overlay is current. Keep other overlay bytes as
        # history, but do not resurrect them when the selected one has no text.
        for prefix in (active_overlay, "", *(p for p in ("@overlay/", ".annotation_overlay/") if p != active_overlay)):
            for alias in ("text_labels", "captions", "caption_labels"):
                scopes = ([prefix + f"{alias}/{overlay_split}/", prefix + f"{alias}/"] if prefix
                          else ([f"{split_name}/{alias}/", f"{alias}/{split_name}/", f"{alias}/"] if not flat else [f"{alias}/"]))
                # All qualified candidates beat a basename fallback, within
                # each alias. Source split roots use split-local uniqueness.
                for scope in scopes:
                    count_scope = split_name if (not flat and (scope.startswith(split_name + "/") or f"/{split_name}/" in scope)) else ""
                    if caption_relative_counts[count_scope][relative_label] == 1:
                        caption_paths.append(scope + relative_label.as_posix())
                for scope in scopes:
                    count_scope = split_name if (not flat and (scope.startswith(split_name + "/") or f"/{split_name}/" in scope)) else ""
                    if caption_stem_counts[count_scope][relative.stem] == 1:
                        caption_paths.append(scope + relative.stem + ".txt")
        effective_caption = None
        effective_caption_file = None
        for candidate in dict.fromkeys(caption_paths):
            if candidate in files:
                files[candidate]["role"] = "caption_text"
                value = _read(paths[candidate])
                selected = not candidate.startswith(("@overlay/", ".annotation_overlay/")) or candidate.startswith(active_overlay)
                current = selected and effective_caption is None
                captions.append({"caption": value, "source_file": candidate, "source": "legacy_import",
                                 "lifecycle_status": "active" if current else "superseded", "is_primary": current and bool(value.strip())})
                if current:
                    effective_caption = value.strip()  # Empty overlay deliberately clears the source caption.
                    effective_caption_file = candidate
        images.append({"key": key, "file": name, "media_hash": entry["sha256"], "size_bytes": entry["size_bytes"], "width": width, "height": height,
                       # Source split folders are provenance only (in the key): splits are decided later.
                       "split": "unsplit", "label_file": current_label, "objects": objects, "captions": captions,
                       # Line numbers: rows with no area and exact duplicate rows
                       # (both dropped), and kept rows clipped to the image.
                       "dropped_label_rows": dropped_rows, "duplicate_label_rows": duplicate_rows,
                       "clipped_label_rows": clipped_rows,
                       "media": media_info.as_dict(), "media_coordinate_provenance": coordinate_provenance,
                       "effective_caption": effective_caption,
                       "effective_caption_file": effective_caption_file,
                       "metadata": mapping.get("image_metadata", {}).get(key, {})})
    if not images:
        raise DomainError("migration_no_images", 422)
    keys = {row["key"]: row for row in images}
    unmatched_metadata = (set(mapping.get("image_metadata", {})) | set(coordinate_spaces)) - set(keys)
    if unmatched_metadata:
        raise DomainError("migration_image_metadata_unmatched", 422, sorted(unmatched_metadata))
    caption_names = {"captions.jsonl", "text_labels/captions.jsonl", ".annotation_overlay/captions/captions.jsonl", "@overlay/captions/captions.jsonl"}
    caption_files = {name for name, entry in files.items() if name in caption_names or entry["role"] == "caption_records"}
    if mapping.get("overlay_root"):
        # An external overlay is a complete record store, not an incremental
        # patch. An empty/missing file or omitted ID must not revive old records.
        current_caption_files = {name for name in caption_files if name.startswith("@overlay/")}
    else:
        current_caption_files = {name for name in caption_files if name.startswith(".annotation_overlay/")}
        if not (root / ".annotation_overlay").is_dir():
            current_caption_files = set(caption_files)
    caption_ids = {}
    for name, entry in files.items():
        if name not in caption_files:
            continue
        entry["role"] = "caption_records"
        entry["current_caption_source"] = name in current_caption_files
        # Shadowed files remain hashed, copied and registered as artifacts.
        # Their records are history, not additional active caption alternatives.
        if name not in current_caption_files:
            continue
        for line in _read(Path(entry["path"])).splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise DomainError("migration_caption_invalid", 422, {"path": name})
            # Match the native _caption_lifecycle_status normalizer, including
            # null/empty/unknown values defaulting to active. An explicit
            # deletion tombstone must remain inactive rather than be revived.
            record["lifecycle_status"] = caption_lifecycle(record)
            key = record.get("image_key") or record.get("image_name") or record.get("image")
            aliases = {key} if key in keys else set()
            if flat and isinstance(key, str) and key.startswith("train/") and key[6:] in keys:
                aliases.add(key[6:])
            if len(aliases) > 1:
                raise DomainError("migration_caption_ambiguous", 422, {"path": name, "image_key": key})
            if aliases:
                key = next(iter(aliases))
            if key not in keys:
                raise DomainError("migration_caption_unmatched", 422, {"path": name, "image_key": key})
            caption_id = record.get("id")
            if caption_id:
                identity = (key, str(caption_id))
                if identity in caption_ids:
                    if caption_ids[identity] != record:
                        raise DomainError("migration_caption_id_conflict", 422, {"path": name, "image_key": key, "caption_id": caption_id})
                    continue
                caption_ids[identity] = record
            keys[key]["captions"].append({**record, "migration_source_file": name})
    for row in images:
        active = [record for record in row["captions"] if record.get("lifecycle_status", "active") == "active"]
        # Text sidecars define the primary caption independently of alternate
        # records. An explicitly empty text file must also clear primary flags.
        if row["effective_caption"] is not None:
            primary = next((record for record in active if record.get("source_file") == row["effective_caption_file"] and "migration_source_file" not in record and record.get("is_primary")), None)
        else:
            # Match the native record reader's primary/creation/ID ordering.
            primary = min(active, key=lambda record: (not bool(record.get("is_primary")), str(record.get("created_at") or ""), str(record.get("id") or "")), default=None)
        for record in row["captions"]:
            record["is_primary"] = record is primary
    images, duplicates_removed = _resolve_duplicates(images)
    blockers = list(coordinate_blockers)
    blockers.extend({"kind": "unmapped_file", "path": name} for name, entry in files.items() if entry["role"] == "unknown")
    plan = {"format": FORMAT, "source_root": str(root), "mapping": mapping, "clip_boxes": True, "layout": layout,
            "classes": classes, "images": images, "files": files, "blockers": blockers, "duplicates_removed": duplicates_removed,
            "missing_labels": [row["key"] for row in images if row["label_file"] is None]}
    plan["plan_sha256"] = digest(plan)
    return plan


def _resolve_duplicates(images: list[dict]) -> tuple[list[dict], list[dict]]:
    """Identical pixels are one image: keep one copy of each.

    Copies with the same labels need no review and the first path is kept.
    When their labels differ, the copy with the most objects (then the first
    path) is kept and marked for review. Each other copy keeps its own objects
    in the plan; apply imports them as an import conflict on the kept image,
    so a person compares the copies and picks one.
    """
    groups: dict[str, list[dict]] = {}
    for row in images:
        groups.setdefault(row["media_hash"], []).append(row)
    geometry = lambda row: sorted((obj["class_index"], *(round(value, 3) for value in obj["bbox"])) for obj in row["objects"])
    kept, removed = [], []
    for row in images:
        group = groups[row["media_hash"]]
        if len(group) == 1:
            kept.append(row)
            continue
        ordered = sorted(group, key=lambda item: item["key"])
        same = all(geometry(item) == geometry(ordered[0]) and (item["label_file"] is None) == (ordered[0]["label_file"] is None) for item in ordered)
        keep = ordered[0] if same else max(ordered, key=lambda item: (len(item["objects"]), -ordered.index(item)))
        if row is not keep:
            continue
        others = [item for item in ordered if item is not keep]
        if not same:
            row["review_required"] = "duplicate_labels_differ"
        row["duplicate_keys"] = [item["key"] for item in others]
        copies = []
        for item in others:
            copy = {"key": item["key"], "label_file": item["label_file"], "objects": len(item["objects"])}
            if not same:
                copy["conflict"] = {"objects": item["objects"], "media_coordinate_provenance": item.get("media_coordinate_provenance"),
                                    **{field: item.get(field, []) for field in ("dropped_label_rows", "duplicate_label_rows", "clipped_label_rows")}}
            copies.append(copy)
        removed.append({"kept": row["key"], "removed": copies, "labels_differ": not same})
        kept.append(row)
    return kept, removed


def _row_count(images: list[dict], field: str) -> int:
    return sum(len(row.get(field, [])) for row in images)


def run_report(plan: dict, run_id: str, mode: str, created_at: float) -> dict:
    """What one import did, stored with the dataset so an admin can read it later.

    ``dropped_rows`` counts every source row that was not imported;
    ``duplicate_rows`` is the part of it that exactly repeated an earlier row.
    """
    images = plan["images"]
    review = sum(1 for row in images if row.get("review_required"))
    confirmed = len(images) - review if mode == "approved-baseline" else 0
    removed = plan.get("duplicates_removed", [])
    duplicates = _row_count(images, "duplicate_label_rows")
    return {"run_id": run_id, "source": plan["source_root"], "created_at": created_at, "format": plan["format"],
            "mode": mode, "derived": False, "images": len(images), "confirmed": confirmed,
            "incoming": len(images) - confirmed, "without_label_file": len(plan["missing_labels"]),
            "clipped_rows": _row_count(images, "clipped_label_rows"),
            "dropped_rows": _row_count(images, "dropped_label_rows") + duplicates, "duplicate_rows": duplicates,
            "duplicate_copies_removed": sum(len(item["removed"]) for item in removed),
            "duplicate_conflicts": sum(1 for item in removed for copy in item["removed"] if copy.get("conflict")),
            "review_required": review}


# Plan-derived counts of finished runs never change; read each plan once.
_PLAN_COUNTS: dict[str, dict] = {}
# One reader at a time. The plan of a large import is tens of megabytes, so a
# request that arrives while the start-up warm-up reads it waits for that
# result instead of reading the plan a second time.
_PLAN_LOCK = threading.Lock()
# What a finished run left in its dataset (images, approvals, conflicts). Only
# a later baseline confirmation by an operator changes these, so they are
# counted at most once a minute per database and run.
_RUN_COUNTS: dict[tuple[str, str], tuple[float, tuple]] = {}
_RUN_COUNTS_SECONDS = 60.0


def _plan_counts(con, run_id: str) -> dict:
    """Counts an older plan holds, read with SQLite's JSON functions so the
    (possibly very large) plan is never loaded into Python."""
    top = con.execute(
        "SELECT json_extract(manifest_json,'$.source_root'),json_extract(manifest_json,'$.format'),"
        "json_array_length(manifest_json,'$.missing_labels'),json_type(manifest_json,'$.duplicates_removed') "
        "FROM hosted_migration_runs WHERE id=?", (run_id,)).fetchone()
    rows = con.execute(
        "SELECT SUM(json_array_length(j.value,'$.dropped_label_rows')),SUM(json_array_length(j.value,'$.duplicate_label_rows')),"
        "SUM(json_array_length(j.value,'$.clipped_label_rows')),SUM(json_type(j.value,'$.review_required') IS NOT NULL),COUNT(*) "
        "FROM hosted_migration_runs r, json_each(r.manifest_json,'$.images') j WHERE r.id=?", (run_id,)).fetchone()
    copies = con.execute(
        "SELECT SUM(json_array_length(j.value,'$.removed')) FROM hosted_migration_runs r, "
        "json_each(r.manifest_json,'$.duplicates_removed') j WHERE r.id=?", (run_id,)).fetchone()
    no_area, duplicates = rows[0], rows[1]
    return {"source": top[0], "format": top[1], "without_label_file": top[2], "plan_images": rows[4],
            "clipped_rows": rows[2], "duplicate_rows": duplicates,
            "dropped_rows": None if no_area is None else no_area + (duplicates or 0),
            "duplicate_copies_removed": (copies[0] or 0) if top[3] is not None else None,
            "review_required": rows[3] or 0}


def _confirmed_by_run(con, actor_id: str, run_id: str) -> int:
    """Approvals made under this run's operation IDs: the importer's own
    baseline approvals and a baseline confirmation run with the run ID."""
    return con.execute("SELECT COUNT(*) FROM hosted_receipts WHERE actor_id=? AND operation_id>? AND operation_id<? "
                       "AND substr(operation_id,-8)='-approve'", (actor_id, run_id + "-", run_id + ".")).fetchone()[0]


def _finished_plan_counts(con, run_id: str, complete: bool) -> dict:
    counts = _PLAN_COUNTS.get(run_id)
    if counts is None:
        with _PLAN_LOCK:
            counts = _PLAN_COUNTS.get(run_id)
            if counts is None:
                counts = _plan_counts(con, run_id)
                if complete:
                    _PLAN_COUNTS[run_id] = counts
    return counts


def warm_import_reports(store: HostedStore) -> threading.Thread:
    """Read the plans of finished imports once, away from any request.

    Deriving the counts of a large import takes seconds. Without this the first
    administrator to open such a dataset after a restart waits for it.
    """
    def work() -> None:
        try:
            with store.read_connection() as con:
                if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_migration_runs'").fetchone():
                    return
                runs = [row[0] for row in con.execute("SELECT id FROM hosted_migration_runs WHERE state='complete'")]
            for run_id in runs:
                # One short-lived snapshot per plan, so no reader stays open
                # across all of them.
                with store.read_connection() as con:
                    _finished_plan_counts(con, run_id, True)
        except (sqlite3.Error, OSError):
            return  # a request derives the counts itself

    thread = threading.Thread(target=work, name="tator-import-report-warmup", daemon=True)
    thread.start()
    return thread


def import_reports(store: HostedStore, dataset: dict) -> list[dict]:
    """Import reports for one dataset, newest first; read-only.

    Imports applied with this version store their report in the dataset
    settings. For older imports the report is derived from the run, item,
    receipt and conflict records; counts an older plan did not record are null.
    ``confirmed`` always counts approvals made under the run's own operation
    IDs, so a later baseline confirmation step is included. For a finished run
    these counts are read again at most once a minute.
    """
    settings = dataset.get("settings") or {}
    reports = {item["run_id"]: dict(item) for item in settings.get("import_reports", [])
               if isinstance(item, dict) and isinstance(item.get("run_id"), str)}
    with store.read_connection() as con:
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_migration_runs'").fetchone():
            runs = con.execute("SELECT id,actor_id,mode,state FROM hosted_migration_runs WHERE dataset_id=?", (dataset["id"],)).fetchall()
        else:
            runs = []
        for run in runs:
            report = reports.get(run["id"])
            try:
                complete, derived = run["state"] == "complete", report is None
                key = (str(store.path), run["id"])
                cached = _RUN_COUNTS.get(key) if complete else None
                if cached and cached[0] > time.monotonic() and (cached[1][4] or not derived):
                    images, confirmed, conflicts, started, _derived = cached[1]
                else:
                    images = con.execute("SELECT COUNT(*) FROM hosted_migration_items WHERE run_id=?", (run["id"],)).fetchone()[0]
                    confirmed = _confirmed_by_run(con, run["actor_id"], run["id"])
                    conflicts = started = None
                    if derived:
                        start = con.execute("SELECT created_at FROM hosted_receipts WHERE actor_id=? AND operation_id=?",
                                            (run["actor_id"], run["id"] + "-start")).fetchone()
                        started = start[0] if start else None
                        conflicts = con.execute(
                            "SELECT COUNT(*) FROM hosted_import_conflicts c JOIN hosted_images i ON i.id=c.image_id "
                            "WHERE i.dataset_id=? AND json_extract(c.annotations_json,'$.migration.run_id')=?",
                            (dataset["id"], run["id"])).fetchone()[0]
                    if complete:
                        _RUN_COUNTS[key] = (time.monotonic() + _RUN_COUNTS_SECONDS, (images, confirmed, conflicts, started, derived))
                if derived:
                    counts = _finished_plan_counts(con, run["id"], complete)
                    report = {"run_id": run["id"], "source": counts["source"], "created_at": started,
                              "format": counts["format"], "mode": run["mode"], "derived": True,
                              "without_label_file": counts["without_label_file"], "clipped_rows": counts["clipped_rows"],
                              "dropped_rows": counts["dropped_rows"], "duplicate_rows": counts["duplicate_rows"],
                              "duplicate_copies_removed": counts["duplicate_copies_removed"],
                              "duplicate_conflicts": conflicts, "review_required": counts["review_required"]}
            except sqlite3.Error:
                report = report or {"run_id": run["id"], "mode": run["mode"], "derived": True}
                images = confirmed = None
            if images is not None:
                report.update(images=images, confirmed=confirmed, incoming=images - confirmed)
            report["state"] = run["state"]
            reports[run["id"]] = report
    keys = ("run_id", "source", "created_at", "images", "confirmed", "incoming", "without_label_file", "clipped_rows",
            "dropped_rows", "duplicate_rows", "duplicate_copies_removed", "duplicate_conflicts", "review_required")
    result = [{**{key: None for key in keys}, **report} for report in reports.values()]
    return sorted(result, key=lambda item: (item["created_at"] or 0, item["run_id"]), reverse=True)


class HostedMigrator:
    def __init__(self, store: HostedStore, artifacts: ArtifactStore):
        self.store, self.artifacts = store, artifacts
        self.operations = HostedOperations(store, artifacts)
        self.media = HostedMedia(store, artifacts)
        with store.transaction() as con:
            con.execute("CREATE TABLE IF NOT EXISTS hosted_migration_runs (id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, plan_sha256 TEXT NOT NULL, mode TEXT NOT NULL, name TEXT NOT NULL, dataset_id TEXT, state TEXT NOT NULL, manifest_json TEXT NOT NULL, created_at REAL NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS hosted_migration_items (run_id TEXT NOT NULL REFERENCES hosted_migration_runs(id), image_key TEXT NOT NULL, image_id TEXT NOT NULL, version_id TEXT NOT NULL, PRIMARY KEY(run_id,image_key))")

    def apply(self, actor: Actor, plan: dict, *, name: str, mode="incoming", accept_existing_labels=False) -> dict:
        with self.store.read_connection() as con:
            self.store._actor(con, actor, admin=True)
        if mode not in {"incoming", "approved-baseline"} or (mode == "approved-baseline" and not accept_existing_labels):
            raise DomainError("migration_baseline_attestation_required", 422)
        if plan.get("format") not in {FORMAT, *LEGACY_FORMATS} or plan.get("plan_sha256") != digest({key: value for key, value in plan.items() if key != "plan_sha256"}):
            raise DomainError("migration_plan_invalid", 422)
        run_id = "migration-" + digest({"plan": plan["plan_sha256"], "actor": actor.user_id, "name": name, "mode": mode})[:40]
        payload = {"run_id": run_id, "plan_sha256": plan["plan_sha256"], "name": name, "mode": mode, "accept_existing_labels": bool(accept_existing_labels)}
        # Completed migrations are immutable receipts, including when a newer
        # caption/media interpretation would produce a different inventory.
        if self.store.raw_receipt(actor, run_id + "-finish"):
            return self.store._command(actor, run_id + "-finish", "finish_migration", payload, lambda con: None, admin=True)
        if plan["format"] in LEGACY_FORMATS:
            raise DomainError("migration_plan_requires_review", 409)
        fresh = inventory(plan["source_root"], mapping=plan["mapping"], clip_boxes=plan["clip_boxes"])
        if fresh != plan:
            raise DomainError("migration_source_changed", 409)
        if plan["blockers"] or (mode == "approved-baseline" and plan["missing_labels"]):
            raise DomainError("migration_inventory_unresolved", 409, {"blockers": plan["blockers"], "missing_labels": plan["missing_labels"]})
        def start(con):
            con.execute("INSERT INTO hosted_migration_runs VALUES (?,?,?,?,?,NULL,'running',?,?)", (run_id, actor.user_id, plan["plan_sha256"], mode, name, _json(plan), self.store.clock()))
            return {"run_id": run_id}
        self.store._command(actor, run_id + "-start", "start_migration", payload, start, admin=True)
        ds = self.store.create_dataset(actor, name, plan["classes"], run_id + "-dataset")
        with self.store.transaction() as con:
            self.store._actor(con, actor, admin=True)
            con.execute("UPDATE hosted_migration_runs SET dataset_id=? WHERE id=?", (ds["id"], run_id))
        associations = []
        for filename, source in plan["files"].items():
            if source["role"] == "image":
                continue
            with self.artifacts.exclusive():
                reference = self.artifacts.put_file(_safe_path(source["path"]), expected_sha256=source["sha256"], expected_size=source["size_bytes"])
                self.operations.register_artifact(actor, reference, "migration_" + source["role"], ds["id"], run_id + "-file-" + digest(filename)[:32])
            associations.append({"source_file": filename, "role": source["role"], "sha256": reference.sha256, "size_bytes": reference.size_bytes, "association": source.get("association", {})})
        def class_objects(objects):
            return [{**{key: value for key, value in obj.items() if key != "class_index"}, "class_id": ds["classes"][obj["class_index"]]["id"]} for obj in objects]
        row_fields = ("dropped_label_rows", "duplicate_label_rows", "clipped_label_rows")
        # Removed duplicate copies whose labels differ, by the key that was kept.
        conflict_copies = {item["kept"]: [copy for copy in item["removed"] if copy.get("conflict")]
                           for item in plan.get("duplicates_removed", [])}
        for row in plan["images"]:
            operation = run_id + "-image-" + digest(row["key"])[:24]
            if self.store.raw_receipt(actor, operation + "-done"):
                continue
            provenance = {"run_id": run_id, "source_key": row["key"], "label_file": row["label_file"], "source_sha256": row["media_hash"],
                          "geometry_clipping_authorized": plan["clip_boxes"], **{field: row.get(field, []) for field in row_fields},
                          "duplicate_keys": row.get("duplicate_keys", []), "metadata": row["metadata"]}
            if row.get("review_required"):
                # The reason a person must decide travels with the image itself.
                provenance["review_required"] = row["review_required"]
            annotations = {"objects": class_objects(row["objects"]), "captions": row["captions"], "migration": provenance}
            active_captions = [record for record in row["captions"] if record.get("lifecycle_status", "active") == "active"]
            if row.get("media_coordinate_provenance"):
                annotations["media_coordinate_provenance"] = row["media_coordinate_provenance"]
            if row.get("effective_caption") is not None:
                annotations["caption"] = row["effective_caption"]
            elif active_captions:
                primary = next((record for record in active_captions if record.get("is_primary")), active_captions[0])
                annotations["caption"] = caption_text(primary)
            source = plan["files"][row["file"]]
            with self.artifacts.exclusive():
                view = self.media.stage(_safe_path(source["path"]))
                if view["source_sha256"] != source["sha256"] or view["source_size_bytes"] != source["size_bytes"]:
                    raise DomainError("migration_source_changed", 409)
                imported = self.store.import_image(actor, ds["id"], view["source_sha256"], row["key"], annotations, operation + "-import", width=row["width"], height=row["height"], size_bytes=row["size_bytes"], split=row["split"])
                # Each removed copy with other labels arrives as an import
                # conflict on the kept image: "Keep current labels" or "Use
                # imported objects" is a person's choice, and both stay in history.
                for copy in conflict_copies.get(row["key"], []):
                    conflict = copy["conflict"]
                    body = {"objects": class_objects(conflict["objects"]),
                            "migration": {"run_id": run_id, "source_key": copy["key"], "label_file": copy["label_file"],
                                          "source_sha256": row["media_hash"], "duplicate_of": row["key"],
                                          "geometry_clipping_authorized": plan["clip_boxes"],
                                          **{field: conflict.get(field, []) for field in row_fields}}}
                    if conflict.get("media_coordinate_provenance"):
                        body["media_coordinate_provenance"] = conflict["media_coordinate_provenance"]
                    self.store.import_image(actor, ds["id"], view["source_sha256"], copy["key"], body, operation + "-copy-" + digest(copy["key"])[:24],
                                            width=row["width"], height=row["height"], size_bytes=row["size_bytes"], split=row["split"])
            completed = imported
            # A duplicate whose copies disagree stays unconfirmed for a person to check.
            if mode == "approved-baseline" and not row.get("review_required"):
                prior_approval = self.store.raw_receipt(actor, operation + "-approve")
                if prior_approval:
                    completed = prior_approval["result"]
                else:
                    prior_save = self.store.raw_receipt(actor, operation + "-save")
                    expected_version = prior_save["result"]["current_version"] if prior_save else imported["current_version"]
                    current = self.store.image(actor, imported["id"])
                    if current["current_version"] != expected_version:
                        raise DomainError("migration_image_changed", 409, {"image_id": current["id"]})
                    lease = self.store.acquire_editor(actor, current["id"], run_id, current["current_version"], current["generation"])
                    if prior_save is None:
                        lease = self.store.save(actor, MutationContext(lease["id"], lease["current_version"], lease["generation"], run_id, operation + "-save"), annotations, complete=True, negative=not bool(row["objects"]))
                    completed = self.store.approve(actor, MutationContext(lease["id"], lease["current_version"], lease["generation"], run_id, operation + "-approve"), "Administrator accepted existing labels as the migration baseline; original review history is not asserted.")
            def done(con):
                con.execute("INSERT INTO hosted_migration_items VALUES (?,?,?,?)", (run_id, row["key"], completed["id"], completed["current_version"]))
                return {"image_id": completed["id"], "version_id": completed["current_version"]}
            self.store._command(actor, operation + "-done", "migration_image_done", {"run_id": run_id, "key": row["key"]}, done, admin=True)
        # Explicit preservation associations do not activate a legacy recipe or
        # pretend that its model has passed hosted-runtime qualification.
        settings_operation = run_id + "-settings"
        if not self.store.raw_receipt(actor, settings_operation):
            migration_settings = {"run_id": run_id, "plan_sha256": plan["plan_sha256"], "mode": mode, "artifacts": associations}
            # Per-image labels and captions can exceed the settings limit.
            # Keep the complete provenance in registered immutable storage and
            # leave runtime-discoverable recipe/head associations inline.
            if len(_json(migration_settings).encode()) > 512 * 1024:
                manifest_format = "tator-hosted-migration-artifacts-v1"
                # Plan hashes ignore dictionary ordering, so equivalent plan
                # JSON must also reproduce identical manifest bytes on resume.
                manifest_artifacts = sorted(associations, key=lambda item: item["source_file"])
                manifest_bytes = _json({"format": manifest_format, **migration_settings, "artifacts": manifest_artifacts}).encode()
                with self.artifacts.exclusive():
                    manifest = self.artifacts.put_bytes(manifest_bytes)
                    self.operations.register_artifact(actor, manifest, "migration_artifact_manifest", ds["id"], run_id + "-artifact-manifest")
                migration_settings = {
                    **migration_settings,
                    "artifacts": [item for item in manifest_artifacts if item["role"] in {"recipe", "salad_weights", "salad_metadata"}],
                    "artifact_count": len(associations),
                    "artifacts_manifest": {"format": manifest_format, **manifest.as_dict()},
                }
            current = self.store.get_dataset(actor, ds["id"])
            started = self.store.raw_receipt(actor, run_id + "-start")["committed_at"]
            reports = [run_report(plan, run_id, mode, started), *current["settings"].get("import_reports", [])]
            self.store.patch_dataset_settings(actor, ds["id"], {"migration": migration_settings, "import_reports": reports},
                                              current["revision"], settings_operation)
        def finish(con):
            con.execute("UPDATE hosted_migration_runs SET state='complete' WHERE id=?", (run_id,))
            return {"run_id": run_id, "dataset_id": ds["id"], "mode": mode, "image_count": len(plan["images"]), "artifact_count": len(associations), "plan_sha256": plan["plan_sha256"], "state": "complete"}
        return self.store._command(actor, run_id + "-finish", "finish_migration", payload, finish, admin=True)


def inventory_report(plan: dict) -> str:
    lines = ["Hosted migration inventory", "==========================", "", f"Source: {plan['source_root']}", f"Plan SHA-256: {plan['plan_sha256']}", "",
             f"{len(plan['images'])} images; {len(plan['classes'])} classes; {len(plan['files'])} hashed source files.",
             "No hosted dataset has been created. Source files have not been changed.", "", "Unresolved items", "----------------", ""]
    lines.extend(f"* {row['kind']}: {row.get('path', row.get('images', ''))}" for row in plan["blockers"])
    if not plan["blockers"]:
        lines.append("None.")
    dropped = _row_count(plan["images"], "dropped_label_rows")
    duplicates = _row_count(plan["images"], "duplicate_label_rows")
    removed = plan.get("duplicates_removed", [])
    conflicts = sum(1 for item in removed for copy in item["removed"] if copy.get("conflict"))
    lines += ["", "Automatic clean-up", "------------------", "",
              "* Every box is clipped to its image; source split folders are not used as splits (all images are unsplit).",
              f"* {_row_count(plan['images'], 'clipped_label_rows')} label rows crossed the image edge and were clipped to it.",
              f"* {dropped + duplicates} label rows dropped: {dropped} with no area inside the image, "
              f"{duplicates} exact duplicates of an earlier row in the same file (same class and box).",
              f"* {sum(len(item['removed']) for item in removed)} duplicate image copies removed; "
              f"{sum(1 for item in removed if item['labels_differ'])} kept copies had differing labels and stay unconfirmed for review. "
              f"The labels of {conflicts} removed copies are imported as conflicts on the kept image, so a person can compare and choose."]
    lines += ["", f"Images without label files: {len(plan['missing_labels'])}. These cannot enter approved-baseline mode.", "",
              "Apply defaults to Incoming. Approved-baseline mode requires explicit administrator acceptance of the existing labels.",
              "Recipe and SALAD files are preserved with their supplied associations; runtime activation is a separate step.", ""]
    return "\n".join(lines)
