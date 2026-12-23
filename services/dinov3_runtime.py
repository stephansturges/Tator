"""DINOv3 runtime helpers."""

from __future__ import annotations

import os
from pathlib import Path


def native_dinov3_package(model_name, root=None):
    root = root or os.environ.get("DINOV3_TORCH_MODEL_ROOT")
    if not root:
        return None
    if any(part in {"", ".", ".."} for part in model_name.split("/")) or "\\" in model_name:
        raise ValueError("dinov3_model_name_invalid")
    path = Path(root).expanduser() / model_name.replace("/", "--")
    if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
        raise RuntimeError("dinov3_verified_package_missing:" + model_name)
    return path


class DinoV3RecipeProcessor:
    """The established MLX recipe's PIL resize followed by ImageNet scaling.

    Used with explicitly staged native packages so a Transformers processor
    release cannot silently move resizing before scaling or change resolution.
    """
    def __call__(self, *, images, return_tensors="pt", **kwargs):
        import numpy as np
        import torch
        from PIL import Image
        if return_tensors != "pt" or kwargs:
            raise ValueError("dinov3_recipe_processor_options_invalid")
        pixels = []
        for image in images:
            rgb = image.convert("RGB")
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            pixels.append(np.asarray(resized, dtype=np.float32))
            resized.close()
            rgb.close()
        batch = np.stack(pixels) / np.float32(255)
        batch = (batch - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
        return {"pixel_values": torch.from_numpy(batch.transpose(0, 3, 1, 2).copy())}


def load_dinov3_torch(model_name, device, *, root=None):
    """The one Torch loader for a class predictor's training and for its use by annotators.

    ``root`` is a folder of stored packages (default ``DINOV3_TORCH_MODEL_ROOT``).
    Without one, the model is loaded by its public name.
    """
    from transformers import AutoImageProcessor, AutoModel
    package = native_dinov3_package(model_name, root)
    processor = DinoV3RecipeProcessor() if package else AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(str(package), local_files_only=True) if package else AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model, processor


def pool_dinov3_outputs(model, outputs, pooling):
    """One feature row per image; register tokens are not image patches."""
    import torch
    hidden = getattr(outputs, "last_hidden_state", None)
    if pooling == "pooler" and getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output
    if hidden is None:
        raise ValueError("DINOv3 output missing pooler_output/last_hidden_state.")
    start = 1 + max(0, int(getattr(getattr(model, "config", None), "num_register_tokens", 0) or 0))
    if hidden.ndim == 3 and hidden.shape[1] > start:
        if pooling == "patch_mean":
            return hidden[:, start:, :].mean(dim=1)
        if pooling == "cls_patch_concat":
            return torch.cat([torch.nn.functional.normalize(hidden[:, 0, :], dim=-1),
                              torch.nn.functional.normalize(hidden[:, start:, :].mean(dim=1), dim=-1)], dim=-1)
    return hidden[:, 0, :]


def _dinov3_resolve_device_impl(requested: str, *, cuda_disabled: bool) -> str:
    normalized = str(requested or "").strip() or "cpu"
    if cuda_disabled and normalized.startswith("cuda"):
        return "cpu"
    return normalized
