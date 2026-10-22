"""Smooth, bounded deformation fields from sparse control displacements (shared by all geometry edits).

Nodes add ``Control`` items (points, displacements, influence radius) and ``Pin`` items (points that
must not move: eye openings, lips, inner mouth during speech). The solver builds a normalized
Gaussian-RBF field on a coarse grid with a rest term (far pixels stay put), suppresses it near pins,
clamps its magnitude, and warps by backward mapping. Small, smooth fields avoid rubbery deformation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Control:
    points: np.ndarray  # (N, 2) ROI pixels
    disp: np.ndarray  # (N, 2) ROI pixels
    sigma: float  # influence radius (pixels)
    pins: np.ndarray | None = None  # carried controls only: points this group must not move
    pin_sigma: float = 0.0


@dataclass
class Pin:
    points: np.ndarray  # (N, 2)
    sigma: float


@dataclass
class GeometryPlan:
    controls: list[Control] = field(default_factory=list)
    pins: list[Pin] = field(default_factory=list)
    max_disp: float = 0.0  # absolute cap in pixels (0 = no cap)
    # Carried groups move a pinned feature on purpose (an eye moved as a unit, an eyelid reshaped): each is solved
    # on its own, ignores the shared pins and honours only its own, then adds to the pinned field. Every other
    # control still cannot drag the eyes or lips.
    carried: list[Control] = field(default_factory=list)

    def add(self, points, disp, sigma) -> None:
        pts = np.asarray(points, np.float32).reshape(-1, 2)
        d = np.asarray(disp, np.float32).reshape(-1, 2)
        if d.shape[0] == 1 and pts.shape[0] > 1:
            d = np.repeat(d, pts.shape[0], axis=0)
        if np.abs(d).max(initial=0) > 1e-3:
            self.controls.append(Control(pts, d, float(sigma)))

    def pin(self, points, sigma) -> None:
        self.pins.append(Pin(np.asarray(points, np.float32).reshape(-1, 2), float(sigma)))

    def carry(self, points, disp, sigma, pins=None, pin_sigma: float = 0.0) -> None:
        pts = np.asarray(points, np.float32).reshape(-1, 2)
        d = np.asarray(disp, np.float32).reshape(-1, 2)
        if d.shape[0] == 1 and pts.shape[0] > 1:
            d = np.repeat(d, pts.shape[0], axis=0)
        if np.abs(d).max(initial=0) > 1e-3:
            pp = None if pins is None else np.asarray(pins, np.float32).reshape(-1, 2)
            self.carried.append(Control(pts, d, float(sigma), pp, float(pin_sigma)))

    @property
    def empty(self) -> bool:
        return not self.controls and not self.carried


def solve(plan: GeometryPlan, shape: tuple[int, int], step: int = 4) -> np.ndarray | None:
    """Dense displacement field (H, W, 2) in pixels, or None when nothing moves."""
    if plan.empty:
        return None
    h, w = shape
    gy, gx = np.mgrid[0:h:step, 0:w:step].astype(np.float32)
    num = np.zeros(gx.shape + (2,), np.float32)
    den = np.ones(gx.shape, np.float32)  # rest term
    for c in plan.controls:
        for p, d in zip(c.points, c.disp):
            wgt = np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * c.sigma * c.sigma))
            num += wgt[..., None] * d
            den += wgt
    field_ = num / den[..., None]
    for pin in plan.pins:
        # Adaptive width: a pin must bring the incoming displacement to zero gradually (≤ ~0.4 px/px),
        # so its falloff widens with the displacement arriving at it. Pinned features still don't move.
        ix = np.clip(np.round(pin.points[:, 0] / step).astype(int), 0, gx.shape[1] - 1)
        iy = np.clip(np.round(pin.points[:, 1] / step).astype(int), 0, gx.shape[0] - 1)
        incoming = float(np.linalg.norm(field_[iy, ix], axis=1).max(initial=0.0))
        sigma = max(pin.sigma, 2.5 * incoming)
        # falloff by distance to the pin's nearest point: a product over points would compound (20 lip points at
        # 0.9 each leave 12 %) and freeze the field far from the pin, by an amount that changed every frame
        near = np.zeros(gx.shape, np.float32)
        for p in pin.points:
            near = np.maximum(near, np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * sigma * sigma)))
        field_ *= (1 - near)[..., None]
    for c in plan.carried:
        num = np.zeros(gx.shape + (2,), np.float32)
        den = np.ones(gx.shape, np.float32)
        for p, d in zip(c.points, c.disp):
            wgt = np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * c.sigma * c.sigma))
            num += wgt[..., None] * d
            den += wgt
        # a group of points moved together: normalise by the summed weight near them so the group moves by its full
        # displacement instead of being shared with the rest term
        part = num / np.maximum(den - 1, 1.0)[..., None]  # Gaussian falloff outside the group
        if c.pins is not None and len(c.pins):
            near = np.zeros(gx.shape, np.float32)
            for p in c.pins:
                near = np.maximum(near, np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * c.pin_sigma ** 2)))
            part *= (1 - near)[..., None]
        field_ += part
    out = cv2.resize(field_, (w, h), interpolation=cv2.INTER_CUBIC)
    if plan.max_disp > 0:  # clamp at full resolution so cubic overshoot cannot exceed the cap
        mag = np.linalg.norm(out, axis=2, keepdims=True)
        out *= np.minimum(1.0, plan.max_disp / np.maximum(mag, 1e-6))
    return out


def warp(img: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """Backward-map: output(x) = img(x − d(x)) (accurate to first order for small smooth fields)."""
    h, w = disp.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx - disp[..., 0], gy - disp[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
