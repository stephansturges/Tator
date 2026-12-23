"""Which stored image-encoder files a class predictor needs.

Training loads its encoder from the files its task lists. The same files are
kept with the installed predictor, so annotators' workers load exactly those.
No Torch or model import here: the control process uses this module too.
"""
from __future__ import annotations

from pathlib import Path

# Encoder type: name, setting that holds its package folder, files a package must have.
PACKAGES = {
    "dinov3": ("DINOv3", "DINOV3_TORCH_MODEL_ROOT", ("config.json", "model.safetensors")),
    "cradio": ("C-RADIO", "CRADIO_TORCH_MODEL_ROOT", ("config.json", "model.safetensors", "preprocessor_config.json", "hf_model.py")),
}


def clip_file_name(model):
    """The file name clip.load downloads this model to, such as ViT-L-14.pt."""
    return model.replace("/", "-").replace("@", "-") + ".pt"


def encoder_problem(config, parameters):
    """Why annotators could not load what this task would train on, or None.

    CLIP models have a public download, so a task may leave their file out.
    DINOv3 and C-RADIO are offered only from a stored package.
    """
    kind = str(parameters.get("encoder_type") or "clip").strip().lower()
    if kind == "clip":
        return None
    if kind not in PACKAGES:
        return f"This task's image encoder type, {kind}, is not supported."
    name, setting, required = PACKAGES[kind]
    model = str(parameters.get("encoder_model") or "").strip() or ("nvidia/C-RADIOv4-SO400M" if kind == "cradio" else "")
    root = config.get("model_environment", {}).get(setting)
    listed = {f"{item['namespace']}/{item['relative_path']}" for item in config.get("cache_inputs", [])}
    if model and root and all(f"{root}/{model.replace('/', '--')}/{file}" in listed for file in required):
        return None
    return (f"This task trains on the {name} image encoder {model or '(not named)'} but does not list its stored files, so annotators could not use the result. "
            f"Ask the operator to add the model's package to the task ({setting}).")


def used_encoder_files(kind, model, directory):
    """In the finished training child: the files the encoder was loaded from.

    Maps each file's name in the encoder folder to its path in the run.
    """
    if kind == "clip":
        path = Path.home() / ".cache/clip" / clip_file_name(model)
        return {path.name: path.relative_to(directory).as_posix()} if path.is_file() else {}
    if kind == "dinov3":
        from services.dinov3_runtime import native_dinov3_package as native_package
    else:
        from utils.cradio_embedding import _cradio_native_package as native_package
    package = native_package(model)
    if package is None:
        return {}
    return {path.relative_to(package.parent).as_posix(): path.relative_to(directory).as_posix()
            for path in sorted(package.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
