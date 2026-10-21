"""The non-destructive EditDocument stored per project."""

from __future__ import annotations

import re
from typing import Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from aevex.schemas.controls import MODULE_INDEX, Control, control_index

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


class Keyframe(BaseModel):
    frame: int = Field(ge=0)
    value: float
    interp: Literal["linear", "hold", "ease"] = "linear"


class Animated(BaseModel):
    keyframes: list[Keyframe] = Field(min_length=1)

    @field_validator("keyframes")
    @classmethod
    def _sorted(cls, v: list[Keyframe]) -> list[Keyframe]:
        v = sorted(v, key=lambda k: k.frame)
        frames = [k.frame for k in v]
        if len(frames) != len(set(frames)):
            raise ValueError("duplicate keyframe frames")
        return v


ParamValue = Union[bool, float, str, Animated]


class MaskStroke(BaseModel):
    """A brush stroke painted on ``frame``; points are normalized image coordinates.

    The server anchors each point to the tracked face (mesh triangle + barycentric, or face-local
    affine coordinates outside the mesh) so the mask follows the face across frames.
    'add' limits the owning module's effect to its add strokes, 'subtract' removes it under the
    stroke, 'protect' shields the area from every module (see aevex.ml.feature_tracking.masks).
    """

    id: str
    frame: int = Field(ge=0)
    mode: Literal["add", "subtract", "protect"] = "add"
    points: list[tuple[float, float]] = Field(min_length=1)
    radius: float = Field(0.08, gt=0, le=1.0)  # brush radius in units of inter-ocular distance
    feather: float = Field(0.5, ge=0, le=1)
    anchors: list[dict] = Field(default_factory=list)  # filled by the server
    target: str = ""  # optional sub-target, e.g. "acne" or "eyebrows.left"; for the brush module, the effect
    amount: float = Field(100, ge=0, le=100)  # per-stroke strength (brush effects)


class ModuleState(BaseModel):
    enabled: bool = True
    params: dict[str, ParamValue] = Field(default_factory=dict)
    left: dict[str, ParamValue] | None = None  # sided modules (eyebrows)
    right: dict[str, ParamValue] | None = None
    link_sides: bool = True
    masks: list[MaskStroke] = Field(default_factory=list)


class FeatureEdit(BaseModel):
    mode: Literal["remove", "reduce", "preserve", "enhance", "reference_match"] = "preserve"
    amount: float | Animated = 80
    protect: bool = True
    corrections: list[dict] = Field(default_factory=list)  # [{"frame", "dx", "dy"}] normalized


class AccessoryMaterial(BaseModel):
    frame_color: str = "#151515"
    metalness: float = Field(0.3, ge=0, le=1)
    roughness: float = Field(0.35, ge=0, le=1)
    lens_tint: str = "#2a2f36"
    lens_opacity: float = Field(0.15, ge=0, le=1)


class AccessoryInstance(BaseModel):
    id: str
    accessory_id: str
    enabled: bool = True
    offset_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = Field(1.0, gt=0.2, lt=3.0)
    material: AccessoryMaterial = Field(default_factory=AccessoryMaterial)
    shadows: bool = True
    reflections: bool = True
    occlusion: bool = True


class Targets(BaseModel):
    track_ids: list[int] = Field(default_factory=lambda: [0])


def _check_value(module: str, c: Control, v: ParamValue) -> None:
    if c.kind in ("slider", "bipolar", "number"):
        vals = [k.value for k in v.keyframes] if isinstance(v, Animated) else [v]
        if isinstance(v, Animated) and not c.keyframable:
            raise ValueError(f"{module}.{c.id} cannot be keyframed")
        for x in vals:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError(f"{module}.{c.id} must be numeric")
            if not (c.min <= x <= c.max):
                raise ValueError(f"{module}.{c.id}={x} outside [{c.min}, {c.max}]")
    elif c.kind == "color":
        if not (isinstance(v, str) and HEX.match(v)):
            raise ValueError(f"{module}.{c.id} must be a #rrggbb colour")
    elif c.kind == "select":
        if v not in c.options:
            raise ValueError(f"{module}.{c.id} must be one of {c.options}")
    elif c.kind == "toggle":
        if not isinstance(v, bool):
            raise ValueError(f"{module}.{c.id} must be boolean")
    elif c.kind == "profile":
        if not isinstance(v, str):
            raise ValueError(f"{module}.{c.id} must be a profile id")


class EditDocument(BaseModel):
    version: int = 1
    targets: Targets = Field(default_factory=Targets)
    modules: dict[str, ModuleState] = Field(default_factory=dict)
    features: dict[str, FeatureEdit] = Field(default_factory=dict)
    accessories: list[AccessoryInstance] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_params(self) -> "EditDocument":
        for mid, state in self.modules.items():
            if mid not in MODULE_INDEX:
                raise ValueError(f"unknown module '{mid}'")
            controls = control_index(mid)
            for params in (state.params, state.left or {}, state.right or {}):
                for pid, v in params.items():
                    if pid not in controls:
                        raise ValueError(f"unknown control '{mid}.{pid}'")
                    _check_value(mid, controls[pid], v)
        return self


def default_document() -> EditDocument:
    return EditDocument()
