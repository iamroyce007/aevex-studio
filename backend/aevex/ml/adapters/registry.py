"""Catalogue of third-party model files: source, licence, checksum and local availability.

Base models are immutable: files are verified against their SHA-256 before use and are never
written by AEVEX. Character-specific artifacts never live here (see ``ml/identity_preservation``).
"""

from __future__ import annotations

import hashlib
import os
import stat
import urllib.request
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from aevex.core.config import get_settings


@dataclass(frozen=True)
class ModelSpec:
    id: str
    filename: str
    url: str | None
    sha256: str | None
    license: str
    commercial_use: str  # yes|no|review
    purpose: str
    optional: bool = False
    notes: str = ""


MODELS: dict[str, ModelSpec] = {
    m.id: m
    for m in [
        ModelSpec(
            "mediapipe_face_landmarker", "face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            None, "Apache-2.0", "yes", "478 face landmarks, 52 blendshapes, facial transformation matrices",
        ),
        ModelSpec(
            "mediapipe_selfie_multiclass", "selfie_multiclass_256x256.tflite",
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
            None, "Apache-2.0", "yes", "hair / face-skin / body-skin / clothes segmentation",
        ),
        ModelSpec(
            "opencv_sface", "face_recognition_sface_2021dec.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            None, "Apache-2.0", "yes", "identity embedding for within-character consistency checks and evaluation",
        ),
        ModelSpec(
            "opencv_yunet", "face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            None, "MIT", "yes", "multi-scale face detection (wide shots, small faces)",
        ),
        ModelSpec(
            "bisenet_face_parsing", "bisenet_resnet18.onnx",
            "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
            None, "MIT code; weights trained on CelebAMask-HQ (non-commercial research data)", "review",
            "19-class face parsing (optional refinement of brows/eyes/lips/hair)", optional=True,
        ),
    ]
}


def model_path(model_id: str) -> Path:
    return get_settings().models_dir / MODELS[model_id].filename


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _lock_file(path: Path) -> None:
    """Make base model files read-only on disk (base weights are immutable)."""
    try:
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    except OSError:
        pass


def _manifest_path() -> Path:
    return get_settings().models_dir / "checksums.json"


def recorded_checksums() -> dict[str, str]:
    import json

    p = _manifest_path()
    return json.loads(p.read_text()) if p.exists() else {}


def record_checksum(model_id: str, digest: str) -> None:
    import json

    data = recorded_checksums()
    data[model_id] = digest
    _manifest_path().write_text(json.dumps(data, indent=2, sort_keys=True))


class ModelIntegrityError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def verified_path(model_id: str) -> Path:
    """Path of a base model after SHA-256 verification against the pinned or first-recorded checksum."""
    spec = MODELS[model_id]
    path = model_path(model_id)
    if not path.exists():
        raise FileNotFoundError(f"model '{model_id}' missing: run `aevex models download` ({path})")
    digest = sha256_file(path)
    expected = spec.sha256 or recorded_checksums().get(model_id)
    if expected is None:
        record_checksum(model_id, digest)  # trust-on-first-use, then pinned
    elif digest != expected:
        raise ModelIntegrityError(f"model '{model_id}' checksum mismatch: {digest} != {expected}")
    _lock_file(path)
    return path


def available(model_id: str) -> bool:
    return model_path(model_id).exists()


def catalogue() -> list[dict]:
    out = []
    for spec in MODELS.values():
        d = asdict(spec)
        d["available"] = available(spec.id)
        out.append(d)
    return out


def download(model_id: str, *, force: bool = False) -> Path:
    spec = MODELS[model_id]
    if spec.url is None:
        raise RuntimeError(f"{model_id} must be obtained manually: {spec.notes}")
    path = model_path(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(spec.url, tmp)  # noqa: S310 - fixed, catalogued URLs only
    digest = sha256_file(tmp)
    if spec.sha256 and digest != spec.sha256:
        os.unlink(tmp)
        raise ModelIntegrityError(f"downloaded {model_id} checksum mismatch")
    if path.exists():
        path.chmod(0o644)
    os.replace(tmp, path)
    record_checksum(model_id, digest)
    _lock_file(path)
    return path
