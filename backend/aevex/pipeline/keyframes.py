"""Per-frame evaluation of EditDocument parameters (scalars or keyframed)."""

from __future__ import annotations

from aevex.schemas.controls import MODULE_INDEX
from aevex.schemas.edit import Animated, EditDocument, ModuleState


def evaluate(value, frame: int):
    if not isinstance(value, Animated):
        return value
    kfs = value.keyframes
    if frame <= kfs[0].frame:
        return kfs[0].value
    if frame >= kfs[-1].frame:
        return kfs[-1].value
    for a, b in zip(kfs, kfs[1:]):
        if a.frame <= frame <= b.frame:
            if a.interp == "hold":
                return a.value
            t = (frame - a.frame) / max(b.frame - a.frame, 1)
            if a.interp == "ease":
                t = t * t * (3 - 2 * t)
            return a.value + (b.value - a.value) * t
    return kfs[-1].value


def module_params(doc: EditDocument, module_id: str, frame: int, side: str | None = None) -> dict | None:
    """Fully-populated parameters for a module at ``frame`` (defaults filled in), or None if disabled/absent."""
    state: ModuleState | None = doc.modules.get(module_id)
    if state is None or not state.enabled:
        return None
    base = {c.id: c.default for c in MODULE_INDEX[module_id].controls}
    raw = dict(state.params)
    if side is not None and not state.link_sides:
        raw.update((state.left if side == "left" else state.right) or {})
    base.update({k: evaluate(v, frame) for k, v in raw.items()})
    return base


def is_active(params: dict | None, keys: list[str] | None = None) -> bool:
    """True when any numeric control (optionally limited to ``keys``) is non-zero."""
    if not params:
        return False
    for k, v in params.items():
        if keys is not None and k not in keys:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0:
            return True
    return False
