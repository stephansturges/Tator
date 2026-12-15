"""Native hosted SAM and detector workers, independent of API globals.

Model imports are lazy and occur only inside the supervised child factory.
These adapters return proposals; they never write annotations or select models
from client-supplied paths.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import sys
import uuid

from services.hosted.config import RFDETR_CLASSES, verify_checkpoint


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("hosted_numeric_input_invalid")
    return number


def _box(payload, width, height):
    left, top = _number(payload["bbox_left"]), _number(payload["bbox_top"])
    right = left + _number(payload["bbox_width"])
    bottom = top + _number(payload["bbox_height"])
    box = [max(0, min(width, left)), max(0, min(height, top)), max(0, min(width, right)), max(0, min(height, bottom))]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("hosted_bbox_invalid")
    return box


_decoded_cache = []  # [key, PIL image] of the last decoded request image
_DECODED_CACHE_MAX_PIXELS = 25_000_000  # ~75 MB RGB; larger images are decoded each time


def clear_decoded_cache():
    """Free the cached pixels (an adapter closing, or its worker going idle)."""
    if _decoded_cache:
        _decoded_cache[1].close()
    _decoded_cache.clear()


def _image(payload, config):
    from .media import MAX_MEDIA_BYTES, decode_encoded, validate_working_view
    from .errors import DomainError
    root = Path(config["media_root"]).resolve(strict=True)
    candidate = Path(payload["media_path"])
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("hosted_media_path_invalid")
    for item in (candidate, *candidate.parents):
        if item.resolve(strict=True) == root:
            break
        if item.is_symlink():
            raise ValueError("hosted_media_path_invalid")
    # Read one immutable byte snapshot: verification and decoding must describe
    # the same file, even if an external process replaces its path.
    with resolved.open("rb") as stream:
        raw = stream.read(MAX_MEDIA_BYTES + 1)
    if len(raw) > MAX_MEDIA_BYTES:
        raise ValueError("hosted_image_bytes_exceeded")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != payload.get("media_sha256"):
        raise ValueError("hosted_media_identity_changed")
    # Box after box on one image (a W batch) reuses the decoded pixels: the
    # bytes were just hashed, so the same digest means the same picture.
    cache_key = (digest, json.dumps(payload.get("working_media"), sort_keys=True, default=str), payload.get("source_media_hash"))
    if _decoded_cache and _decoded_cache[0] == cache_key:
        return _decoded_cache[1].copy(), digest
    image, info = decode_encoded(raw)
    try:
        if payload.get('working_media'):
            validate_working_view(raw, payload['working_media'],
                source_sha256=payload.get('source_media_hash'), require_current_compatible=True)
        elif info.needs_working_view:
            raise DomainError('media_policy_upgrade_required', 409)
    except BaseException:
        image.close()
        raise
    clear_decoded_cache()
    if image.width * image.height <= _DECODED_CACHE_MAX_PIXELS:
        _decoded_cache[:] = [cache_key, image.copy()]
    return image, digest


def _build_sam(model, device):
    if model.get("backend") == "mlx":
        if model["kind"] != "sam3" or device != "mps":
            raise ValueError("hosted_sam3_mlx_requires_apple_silicon")
        from services.hosted.mlx_sam3 import build_predictor
        predictor = build_predictor(model)
        return predictor, predictor.model
    verify_checkpoint(model)
    if model["kind"] == "sam1":
        from segment_anything import SamPredictor, sam_model_registry
        network = sam_model_registry[model["model_type"]](checkpoint=model["checkpoint"])
        network.to(device=device)
        network.eval()
        return SamPredictor(network), network
    # The pinned SAM3 source is a nested checkout in this release. Workers
    # deliberately do not import the legacy API, whose startup adds this path.
    vendor_root = Path(__file__).resolve().parents[2] / "sam3"
    if (vendor_root / "sam3" / "model_builder.py").is_file():
        vendor_path = str(vendor_root)
        if vendor_path not in sys.path:
            sys.path.insert(0, vendor_path)
    from sam3.model_builder import build_sam3_image_model
    from services.sam3_descriptors import build_native_sam3_model
    network = build_native_sam3_model(build_sam3_image_model, device=device, checkpoint_path=model["checkpoint"],
        load_from_HF=False, enable_inst_interactivity=True,
        enable_segmentation=model.get("enable_segmentation", True), bpe_path=model["bpe_path"])
    network.eval()
    predictor = getattr(network, "inst_interactive_predictor", None)
    if predictor is None or getattr(predictor, "model", None) is None:
        raise RuntimeError("sam3_interactive_predictor_missing")
    if getattr(predictor.model, "backbone", None) is None:
        predictor.model.backbone = network.backbone
    return predictor, network


def _stabilize_bbox_mask(mask, box):
    """Preserve the existing Magic Tweak local-component selection rule."""
    import cv2
    import numpy as np
    left, top, right, bottom = box
    height, width = mask.shape
    margin_x, margin_y = max(16, (right - left) * 0.5), max(16, (bottom - top) * 0.5)
    x1, y1 = max(0, math.floor(left - margin_x)), max(0, math.floor(top - margin_y))
    x2, y2 = min(width, math.ceil(right + margin_x)), min(height, math.ceil(bottom + margin_y))
    window = np.ascontiguousarray(mask[y1:y2, x1:x2])
    count, components, _, _ = cv2.connectedComponentsWithStats(window, connectivity=8)
    result = np.zeros_like(mask)
    if count <= 1:
        return result
    support = components[max(y1, math.floor(top))-y1:min(y2, math.ceil(bottom))-y1,
                         max(x1, math.floor(left))-x1:min(x2, math.ceil(right))-x1]
    counts = np.bincount(support.reshape(-1), minlength=count)
    counts[0] = 0
    selected = int(np.argmax(counts))
    if counts[selected] > 0:
        result[y1:y2, x1:x2] = (components == selected).astype(np.uint8)
    return result


# Image-dependent attributes of SAM1 ``SamPredictor`` and the native SAM3
# interactive predictor. Swapping them lets one network serve several slots.
_PREDICTOR_IMAGE_STATE = ("features", "interm_features", "original_size", "input_size", "is_image_set",
                          "_features", "_orig_hw", "_is_image_set", "_is_batch")


class UserToolAdapter:
    _shared = None  # (predictor, network) shared by every non-MLX slot
    _active_slot = None  # slot whose features the shared predictor holds

    def __init__(self, *, config, device):
        self.config, self.device = config, device
        self.capacity = config["capacity"]
        self.slots = OrderedDict()
        self._shared = None
        self._active_slot = None
        # Without an installed SAM model the worker still hosts the class
        # predictor and Qwen; SAM operations then fail with a clear code.
        if config["model"] is not None:
            backend = _build_sam(config["model"], device)
            if config["model"].get("backend") != "mlx":
                # One network per worker. The previous/next slots keep only
                # their image features (a few MiB), never another weight copy.
                self._shared = backend
            self.slots["current"] = {"name": "current", "backend": backend, "key": None, "state": None}
        self.classifier = None
        self.sam3_prompts = None
        self.qwen = None
        self.sam3_chain = None
        if config.get("classifier"):
            from services.hosted.assistance_adapters import ClassifierRuntime
            self.classifier = ClassifierRuntime(config["classifier"], device)

    def _classify(self, image, bbox):
        if self.classifier is None:
            raise ValueError("hosted_classifier_not_configured")
        details = self.classifier.predict(image, bbox, background_guard=True)
        result = {key: details.get(key) for key in ("proba", "second_proba", "margin", "error")}
        bindings = self.config.get("classifier_bindings", {})
        label = details.get("label")
        if label not in bindings:
            if not details.get("error"):
                raise ValueError("hosted_classifier_label_unmapped")
            result.update(prediction="unknown", second_label=None)
        elif bindings[label] is None:
            # An ignored label (its dataset class was retired) predicts no class.
            result.update(prediction="unknown", second_label=None)
        else:
            target = bindings[label]
            result.update(prediction=target["name"], class_id=str(target["position"]), stable_class_id=target["id"])
            second = bindings.get(details.get("second_label"))
            result["second_label"] = second["name"] if second else None
        return result

    def _slot(self, name):
        if self.config["model"] is None:
            raise ValueError("hosted_sam_not_configured")
        allowed = ("current", "next", "previous")[:self.capacity]
        if name not in allowed:
            raise ValueError("hosted_predictor_slot_disabled")
        if name not in self.slots:
            if self.config["model"].get("backend") == "mlx":
                # Reuse immutable weights within this user's worker; each slot
                # still owns its own image features and prompt state.
                from services.mlx_sam3 import MlxSam3PredictorAdapter
                current = self.slots["current"]["backend"][0]
                predictor = MlxSam3PredictorAdapter(current.model, current.processor,
                    model_path=current.model_path, runtime_notice=current.runtime_notice)
                backend = (predictor, current.model)
            else:
                backend = self._shared
            self.slots[name] = {"name": name, "backend": backend, "key": None, "state": None}
        return self.slots[name]

    def reconfigure(self, config):
        """Keep the loaded SAM network when only dataset-level settings change.

        Opening another dataset or editing class links changes the classifier
        bindings, Qwen guidance or SAM3 recipes; none needs new SAM weights.
        """
        if any(config.get(key) != self.config.get(key) for key in ("actor_id", "media_root", "model", "capacity")):
            return False
        if config.get("classifier") != self.config.get("classifier"):
            if self.classifier is not None:
                self.classifier.close()
                self.classifier = None
            if config.get("classifier"):
                from services.hosted.assistance_adapters import ClassifierRuntime
                self.classifier = ClassifierRuntime(config["classifier"], self.device)
        if config.get("qwen") != self.config.get("qwen") and self.qwen is not None:
            self.qwen.close()
            self.qwen = None  # Created again on first use with the new settings.
        if config.get("sam3_recipes") != self.config.get("sam3_recipes") and self.sam3_chain is not None:
            self.sam3_chain.close()
            self.sam3_chain = None
        self.config = config
        return True

    def _set_image(self, slot, array, key):
        predictor = slot["backend"][0]
        predictor.set_image(array)
        slot["key"] = key
        if slot["backend"] is self._shared:
            slot["state"] = {name: getattr(predictor, name) for name in _PREDICTOR_IMAGE_STATE if hasattr(predictor, name)}
            self._active_slot = slot["name"]
            # Another slot never keeps a reference to these features.

    def _use(self, slot):
        """Point the shared predictor at this slot's cached image features."""
        if slot["backend"] is self._shared and self._active_slot != slot["name"] and slot["state"]:
            for name, value in slot["state"].items():
                setattr(slot["backend"][0], name, value)
            self._active_slot = slot["name"]
        return slot["backend"][0]

    def execute(self, operation, payload, context):
        model = self.config["model"] or {}
        if model.get("kind") == "sam3" and model.get("backend") != "mlx":
            from services.sam3_descriptors import native_sam3_context
            with native_sam3_context(self.device):
                return self._execute(operation, payload, context)
        return self._execute(operation, payload, context)

    def _execute(self, operation, payload, context):
        if context["actor_id"] != self.config["actor_id"]:
            raise ValueError("hosted_runtime_owner_mismatch")
        if operation == "sam_state":
            if self.config["model"] is None:
                return {"slots": [], "capacity": 0}
            # Inspect only this user's actual cache; no image embedding is
            # produced or moved by a status request. Restrict to this dataset.
            entries = []
            for name in ("current", "next", "previous")[:self.capacity]:
                slot = self.slots.get(name)
                key = slot.get("key") if slot else None
                visible = key is not None and key[0] == context["dataset_id"]
                entries.append({"slot": name, "enabled": True, "loaded": slot is not None,
                    "variant": self.config["model"]["kind"], "image_id": key[1] if visible else None,
                    "token": hashlib.sha256(json.dumps(key).encode()).hexdigest() if visible else None})
            return {"slots": entries, "capacity": self.capacity}
        auto = operation in {"sam_point_auto", "sam_point_multi_auto", "sam_bbox_auto", "sam3_text_auto"}
        if auto:
            operation = operation.removesuffix("_auto")
        if operation not in {"sam_preload", "sam_point", "sam_point_multi", "sam_bbox", "classify_bbox", "sam3_text", "sam3_visual", "sam3_recipe_chain", "qwen_infer", "qwen_caption", "qwen_caption_preview", "qwen_caption_case"}:
            raise ValueError("hosted_tool_not_implemented")
        if (auto or operation == "classify_bbox") and self.classifier is None:
            raise ValueError("hosted_classifier_not_configured")
        if self.config["model"] is None and operation not in {"classify_bbox", "sam3_recipe_chain", "qwen_infer", "qwen_caption", "qwen_caption_preview", "qwen_caption_case"}:
            raise ValueError("hosted_sam_not_configured")
        import numpy as np
        from utils.coco import _encode_binary_mask_impl
        from utils.coords import _mask_to_bounding_box, _xyxy_to_yolo_norm_list
        image, digest = _image(payload, self.config)
        try:
            # Pixel features are reusable across saves, tab leases and logins.
            # Full immutable authority is checked by the supervisor on every
            # admission/dispatch/result; this actor-private cache grants none.
            key = (context["dataset_id"], context["image_id"], digest)
            if operation == "sam_preload":
                slot = self._slot(payload.get("slot", "current"))
            token = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            if operation == "sam3_recipe_chain":
                if not self.config.get("sam3_recipes"):
                    raise ValueError("hosted_sam3_recipe_not_configured")
                if self.sam3_chain is None:
                    from services.hosted.sam3_chain import Sam3ChainRuntime
                    self.sam3_chain = Sam3ChainRuntime(self.config["sam3_recipes"], self.device)
                    sam = self.config["model"] or {}
                    if self._shared is not None and sam.get("kind") == "sam3":
                        # A recipe built on the user's own SAM3 model uses the
                        # network already loaded here instead of a second copy.
                        from services.hosted.assistance_adapters import Sam3PromptRuntime
                        identity = hashlib.sha256(json.dumps(sam, sort_keys=True).encode()).hexdigest()
                        self.sam3_chain.sams[identity] = (self._shared[0], self._shared[1], Sam3PromptRuntime(self._shared[1], self.device))
                result = self.sam3_chain.execute(image, payload, context)
                result["image_token"] = token
                return result
            if operation in {"qwen_infer", "qwen_caption", "qwen_caption_preview", "qwen_caption_case"}:
                if not self.config.get("qwen"):
                    raise ValueError("hosted_qwen_not_configured")
                if self.qwen is None:
                    from services.hosted.qwen_adapters import QwenRuntime
                    def sam_predict(source, **options):
                        # Qwen refinement can use a view/crop. Its exact input
                        # differs from a navigation preload, so reset the cache
                        # identity instead of claiming it remains the full frame.
                        current = self._slot("current")
                        self._set_image(current, np.ascontiguousarray(source), None)
                        return self._use(current).predict(**options)
                    self.qwen = QwenRuntime(self.config["qwen"], self.config["qwen"]["device"], sam_predict=sam_predict)
                request_payload = dict(payload)
                if operation == "qwen_caption_case":
                    from services.hosted.caption_case import execute_caption_case
                    result = execute_caption_case(self.qwen, image, request_payload, context)
                    result["image_token"] = token
                    return result
                if operation in {"qwen_caption", "qwen_caption_preview"}:
                    request_payload.update(unload_others=False, force_unload=False)
                result = self.qwen.execute(operation, image, request_payload, context)
                result["image_token"] = token
                return result
            if operation in {"sam3_text", "sam3_visual"}:
                if self.config["model"]["kind"] != "sam3":
                    raise ValueError("hosted_sam3_required")
                if self.config["model"].get("backend") == "mlx":
                    raise ValueError("hosted_sam3_mlx_grounding_not_supported")
                if self.sam3_prompts is None:
                    from services.hosted.assistance_adapters import Sam3PromptRuntime
                    self.sam3_prompts = Sam3PromptRuntime(self._slot("current")["backend"][1], self.device)
                result = self.sam3_prompts.predict(image, payload, visual=operation == "sam3_visual")
                result["image_token"] = token
                if auto:
                    from utils.coco import _decode_binary_mask_impl
                    from utils.coords import _yolo_to_xyxy_int
                    for detection in result["detections"]:
                        box = _yolo_to_xyxy_int(image.width, image.height, detection["bbox"])
                        if detection.get("mask"):
                            box = _mask_to_bounding_box(_decode_binary_mask_impl(detection["mask"]))
                        detection.pop("qwen_label", None)
                        detection.update(uuid=uuid.uuid4().hex, image_token=token)
                        if box[2] <= box[0] or box[3] <= box[1]:
                            detection.update(prediction="unknown", error="empty_mask")
                        else:
                            detection.update(self._classify(image, box))
                return result
            if operation == "classify_bbox":
                bbox = _box(payload, image.width, image.height)
                return {**self._classify(image, bbox), "bbox": _xyxy_to_yolo_norm_list(image.width, image.height, *bbox),
                        "uuid": payload.get("uuid"), "image_token": token}
            if operation == "sam_preload":
                cached = next((other for other in self.slots.values() if other["key"] == key and other["state"]), None)
                if slot["key"] != key and cached is not None and slot["backend"] is self._shared:
                    # Stepping to the preloaded next image: reuse its features.
                    slot["state"], slot["key"] = cached["state"], key
                    if self._active_slot == slot["name"]:
                        self._active_slot = None
                elif slot["key"] != key:
                    self._set_image(slot, np.ascontiguousarray(image), key)
                return {"status": "ready", "token": token, "image_token": token, "width": image.width, "height": image.height,
                        "backend": self.config["model"]["kind"], "device": self.device}
            options = {"multimask_output": False}
            box = None
            if operation == "sam_bbox":
                box = _box(payload, image.width, image.height)
                options["box"] = np.asarray(box, dtype=np.float32)
            else:
                positive = [[payload["point_x"], payload["point_y"]]] if operation == "sam_point" else payload.get("positive_points", [])
                negative = [] if operation == "sam_point" else payload.get("negative_points", [])
                if not positive or len(positive) + len(negative) > 1024:
                    raise ValueError("hosted_sam_points_invalid")
                points = np.asarray(positive + negative, dtype=np.float32)
                if points.shape != (len(positive) + len(negative), 2) or not np.isfinite(points).all():
                    raise ValueError("hosted_sam_points_invalid")
                if np.any(points < 0) or np.any(points[:, 0] >= image.width) or np.any(points[:, 1] >= image.height):
                    raise ValueError("hosted_sam_points_outside_image")
                options.update(point_coords=points, point_labels=np.asarray([1] * len(positive) + [0] * len(negative), dtype=np.int64))
            # Every request revalidates bytes; cache lookup never authorizes
            # access. Invalid prompts cannot displace an active cached image.
            slot = next((slot for slot in self.slots.values() if slot["key"] == key), self._slot("current"))
            if slot["key"] != key:
                self._set_image(slot, np.ascontiguousarray(image), key)
            masks, _, _ = self._use(slot).predict(**options)
            mask = (np.asarray(masks[0]) > 0).astype(np.uint8)
            if mask.shape != (image.height, image.width):
                raise ValueError("hosted_sam_mask_shape_invalid")
            if box is not None and payload.get("local_refine"):
                mask = _stabilize_bbox_mask(mask, box)
                if not mask.any():
                    raise ValueError("sam_local_refine_missed_prompt")
            bbox = _mask_to_bounding_box(mask)
            result = {"class_id": "0", "bbox": _xyxy_to_yolo_norm_list(image.width, image.height, *bbox),
                    "uuid": payload.get("uuid"), "image_token": token,
                    "mask": _encode_binary_mask_impl(mask, max_bytes=16 * 1024 * 1024), "simplify_epsilon": None}
            if auto:
                result.pop("class_id")
                if not mask.any():
                    result.update(prediction="unknown", error="empty_mask")
                else:
                    result.update(self._classify(image, bbox))
            return result
        finally:
            image.close()

    def close(self):
        clear_decoded_cache()
        if self.sam3_chain is not None:
            self.sam3_chain.close()
            self.sam3_chain = None
        if self.qwen is not None:
            self.qwen.close()
            self.qwen = None
        if self.sam3_prompts is not None:
            self.sam3_prompts.close()
            self.sam3_prompts = None
        self.slots.clear()
        self._shared = self._active_slot = None
        if self.classifier is not None:
            self.classifier.close()
            self.classifier = None


def _build_detector(definition, device):
    verify_checkpoint(definition)
    if definition["kind"] == "yolo":
        from ultralytics import YOLO
        model = YOLO(definition["checkpoint"])
        if getattr(model, "task", None) != "detect":
            raise ValueError("hosted_detector_requires_bbox_model")
        from services.detectors import _prepare_yolo_inference_model
        _prepare_yolo_inference_model(model)
        model.to(device)
        return model
    import rfdetr
    model_class = getattr(rfdetr, RFDETR_CLASSES[definition["variant"]])
    model = model_class(pretrain_weights=definition["checkpoint"], device=device)
    model.model.class_names = definition["labels"]
    return model


class DatasetDetectorAdapter:
    def __init__(self, *, config, device):
        self.config, self.device = config, device
        self.model = _build_detector(config["model"], device)

    def execute(self, operation, payload, context):
        if context["dataset_id"] != self.config["dataset_id"]:
            raise ValueError("hosted_runtime_owner_mismatch")
        if operation not in {"detect_full", "detect_region", "detect_windowed"}:
            raise ValueError("hosted_tool_not_implemented")
        from PIL import Image
        from services.detector_merge import _merge_detections_nms
        from services.detector_params import _clamp_conf_value, _clamp_iou_value, _clamp_max_det_value, _clamp_slice_params
        from services.detectors import _yolo_extract_detections_impl, _rfdetr_extract_detections_impl
        from utils.image import _slice_image_sahi
        image, _ = _image(payload, self.config)
        try:
            warnings = []
            conf = _clamp_conf_value(_number(payload.get("conf", 0.25)), warnings)
            iou = _clamp_iou_value(_number(payload.get("iou", 0.45)), warnings)
            max_det = _clamp_max_det_value(int(payload.get("max_det", 300)), warnings)
            merge_iou = 0
            if operation == "detect_region":
                left, top, right, bottom = _box(payload, image.width, image.height)
                region = (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
                crops = [(image.crop(region), (region[0], region[1]))]
            elif operation == "detect_windowed":
                size, overlap, merge_iou = _clamp_slice_params(int(payload.get("slice_size", 640)),
                    _number(payload.get("overlap", 0.2)), _number(payload.get("merge_iou", 0.5)), image.width, image.height, warnings)
                stride = max(1, size - int(overlap * size))
                columns = max(1, math.ceil(max(0, image.width - size) / stride) + 1)
                rows = max(1, math.ceil(max(0, image.height - size) / stride) + 1)
                if columns * rows > 1024:
                    raise ValueError("hosted_detector_tile_budget_exceeded")
                tiles, starts = _slice_image_sahi(image, size, overlap)
                crops = [(Image.fromarray(tile), start) for tile, start in zip(tiles, starts, strict=True)]
            else:
                crops = [(image, (0, 0))]
            labels, raw = list(self.config["model"]["labels"]), []
            try:
                for index, (crop, (x, y)) in enumerate(crops):
                    if self.config["model"]["kind"] == "yolo":
                        result = self.model.predict(crop, conf=conf, iou=iou, max_det=max_det, verbose=False, device=self.device)
                        extracted = _yolo_extract_detections_impl(result, labels, x, y, image.width, image.height)
                    else:
                        result = self.model.predict(crop, threshold=conf)
                        class_ids = self.config["model"].get("class_ids")
                        if class_ids is not None and result is not None and getattr(result, "class_id", None) is not None:
                            import numpy as np
                            lookup = {native: index for index, native in enumerate(class_ids)}
                            if any(int(value) not in lookup for value in result.class_id):
                                raise ValueError("hosted_detector_label_unmapped")
                            result.class_id = np.asarray([lookup[int(value)] for value in result.class_id])
                        extracted, shifted = _rfdetr_extract_detections_impl(result, labels, x, y, image.width, image.height)
                        if shifted:
                            warnings.append("labelmap_shifted")
                    raw.extend(extracted)
                    # Preserve the native detector's full-frame fallback when
                    # windowed inference finds no objects in any tile.
                    if operation == "detect_windowed" and index == len(crops) - 1 and not raw and crop is not image:
                        crops.append((image, (0, 0)))
                        warnings.append("sahi_empty_full_frame_fallback")
            finally:
                for crop, _ in crops:
                    if crop is not image:
                        crop.close()
            bindings = self.config.get("class_bindings")
            if bindings is not None:
                kept = []
                for detection in raw:
                    source = detection.get("class_name")
                    if source not in bindings:
                        raise ValueError("hosted_detector_label_unmapped")
                    target = bindings[source]
                    if target is None:
                        continue  # ignored label: its dataset class was retired
                    detection.update(class_id=target["position"], stable_class_id=target["id"], class_name=target["name"])
                    kept.append(detection)
                raw = kept
                labels = list(self.config["dataset_labelmap"])
            detections = _merge_detections_nms(raw, merge_iou, max_det)
            return {"detections": detections, "labelmap": labels, "warnings": sorted(set(warnings)) or None}
        finally:
            image.close()

    def close(self):
        clear_decoded_cache()
        self.model = None


class DatasetPipelineAdapter:
    """One stable sequential owner for direct detection and saved EDR recipes."""
    def __init__(self, *, config, device):
        self.config, self.device = config, device
        self.detector = self.edr = None

    def reconfigure(self, config):
        """A class-link or label edit keeps the loaded detector weights."""
        if config.get("dataset_id") != self.config.get("dataset_id"):
            return False
        if self.detector is not None:
            if (config.get("detector") or {}).get("model") != self.config["detector"]["model"]:
                self.detector.close()
                self.detector = None
            else:
                self.detector.config = config["detector"]
        if config.get("edr") != self.config.get("edr") and self.edr is not None:
            self.edr.close()
            self.edr = None
        self.config = config
        return True

    def execute(self, operation, payload, context):
        if context["dataset_id"] != self.config["dataset_id"]:
            raise ValueError("hosted_runtime_owner_mismatch")
        if operation == "edr_prepass":
            if "edr" not in self.config:
                raise ValueError("hosted_edr_not_configured")
            if self.edr is None:
                from services.hosted.edr_adapters import DatasetEdrAdapter
                self.edr = DatasetEdrAdapter(config=self.config["edr"], device=self.device)
            return self.edr.execute(operation, payload, context)
        if operation not in {"detect_full", "detect_region", "detect_windowed"} or "detector" not in self.config:
            raise ValueError("hosted_detector_not_configured")
        if self.detector is None:
            self.detector = DatasetDetectorAdapter(config=self.config["detector"], device=self.device)
        return self.detector.execute(operation, payload, context)

    def close(self):
        clear_decoded_cache()
        for adapter in (self.detector, self.edr):
            if adapter:
                adapter.close()
        self.detector = self.edr = None
