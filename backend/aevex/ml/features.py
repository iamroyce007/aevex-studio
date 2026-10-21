"""Single source of truth for what each feature can actually do in this deployment.

The editor reads this to label controls. A control is only shown as functional when its feature is
``available``; ``experimental`` features work but are not validated for production quality;
``unavailable`` features explain what is missing (model, licence, hardware, consent).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable  # noqa: F401 - used in a string annotation
from dataclasses import asdict, dataclass

from aevex.ml.adapters import registry


@dataclass
class FeatureStatus:
    status: str  # available|experimental|unavailable|planned
    reason: str = ""


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _models(*ids: str) -> tuple[bool, str]:
    missing = [i for i in ids if not registry.available(i)]
    return (not missing, f"missing model files: {', '.join(missing)} (run `aevex models download`)" if missing else "")


IMPLEMENTED: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # feature id: (status when requirements are met, note, required model ids)
    "media.ingest": ("available", "", ()),
    "media.export": ("available", "", ()),
    "media.proxy": ("available", "", ()),
}

PLANNED: dict[str, str] = {
    fid: "not implemented in this build yet; control is disabled"
    for fid in (
        "skin.retouch", "skin.tone", "age.wrinkles", "age.overall", "eyes.iris", "eyes.sclera", "eyes.clarity",
        "hair.recolor", "hair.grey", "hair.finish", "neck.retouch", "marks.tracking", "marks.editing",
        "eyebrows.density", "eyebrows.shape", "eyebrows.color", "eyelashes.lashline", "eyelashes.strands",
        "firmness.texture", "geometry.deformation", "reference.deaging", "reference.micro_detail",
        "temporal.stabilizer", "temporal.scene_cuts", "voice.dsp", "voice.reference",
    )
}

UNAVAILABLE: dict[str, str] = {
    "hair.hairstyle_replacement": "requires a validated generative hair model; none is integrated",
    "hair.density": "requires a validated generative model; none is integrated",
    "hair.hairline": "requires a validated generative model; none is integrated",
    "voice.neural_conversion": "no licensed voice-conversion model is installed in an isolated service",
    "voice.separation": "no licensed dialogue/music separation model is integrated",
    "generative.refinement": "requires a validated, licensed generative refinement model in an isolated service; none is integrated",
}


DYNAMIC: dict[str, "Callable[[], tuple[str, str]]"] = {}  # status computed at query time (e.g. from the model registry)

_loaded = False


def _ensure_loaded() -> None:
    """Feature registration happens when implementing modules import; make sure they all have."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from aevex.pipeline import register_all
    from aevex.pipeline.graph import load_modules

    register_all()
    load_modules()


def feature_status() -> dict[str, dict]:
    _ensure_loaded()
    out: dict[str, dict] = {}
    for fid, (status, note, models) in IMPLEMENTED.items():
        ok, why = _models(*models)
        out[fid] = asdict(FeatureStatus(status if ok else "unavailable", note if ok else why))
    for fid, fn in DYNAMIC.items():
        try:
            status, note = fn()
        except Exception as exc:  # noqa: BLE001 - a broken probe must not hide the feature
            status, note = "unavailable", f"status check failed: {exc}"
        out[fid] = asdict(FeatureStatus(status, note))
    for fid, note in PLANNED.items():
        out.setdefault(fid, asdict(FeatureStatus("planned", note)))
    for fid, reason in UNAVAILABLE.items():
        out.setdefault(fid, asdict(FeatureStatus("unavailable", reason)))
    return out


def register(fid: str, status: str = "available", note: str = "", models: tuple[str, ...] = ()) -> None:
    IMPLEMENTED[fid] = (status, note, models)
    PLANNED.pop(fid, None)
    UNAVAILABLE.pop(fid, None)


def register_dynamic(fid: str, fn) -> None:
    """Status decided when queried, e.g. 'available only once a production base model is registered'."""
    DYNAMIC[fid] = fn
    PLANNED.pop(fid, None)
    UNAVAILABLE.pop(fid, None)


__all__ = ["feature_status", "register", "_has"]
