"""Single source of truth for what each feature can actually do in this deployment.

The editor reads this to label controls. A control is only shown as functional when its feature is
``available``; ``experimental`` features work but are not validated for production quality;
``unavailable`` features explain what is missing (model, licence, hardware, consent).
"""

from __future__ import annotations

import importlib.util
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

PLANNED: dict[str, str] = {}

UNAVAILABLE: dict[str, str] = {
    "hair.hairstyle_replacement": "requires a validated generative hair model; none is integrated",
    "hair.density": "requires a validated generative model; none is integrated",
    "hair.hairline": "requires a validated generative model; none is integrated",
    "voice.neural_conversion": "no licensed voice-conversion model is installed in an isolated service",
}


def feature_status() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fid, (status, note, models) in IMPLEMENTED.items():
        ok, why = _models(*models)
        out[fid] = asdict(FeatureStatus(status if ok else "unavailable", note if ok else why))
    for fid, note in PLANNED.items():
        out.setdefault(fid, asdict(FeatureStatus("planned", note)))
    for fid, reason in UNAVAILABLE.items():
        out.setdefault(fid, asdict(FeatureStatus("unavailable", reason)))
    return out


def register(fid: str, status: str = "available", note: str = "", models: tuple[str, ...] = ()) -> None:
    IMPLEMENTED[fid] = (status, note, models)
    PLANNED.pop(fid, None)
    UNAVAILABLE.pop(fid, None)


__all__ = ["feature_status", "register", "_has"]
