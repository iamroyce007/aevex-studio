"""Final geometry stage: solve all contributed control displacements as one field and warp once.

Contributors (eyebrow shape, facial firmness, eyelid tightening ...) run earlier in the geometry
stage and append to ``ctx.extras['geometry_plan']``. Eye openings, iris and lips are always pinned,
so blinks, gaze and lip-sync come from the original performance.
"""

from __future__ import annotations

import numpy as np

from aevex.ml.imaging import ops

from aevex.ml.face import mesh as M
from aevex.ml.geometry_deformation.field import GeometryPlan, solve, warp
from aevex.pipeline.graph import FaceContext, Node, register_node

MAX_DISP = 0.24  # hard cap on any pixel's displacement, in inter-ocular distances (fold guard still applies)


def plan_for(ctx: FaceContext) -> GeometryPlan:
    plan = ctx.extras.get("geometry_plan")
    if plan is None:
        plan = GeometryPlan(max_disp=MAX_DISP * ctx.iod)
        ctx.extras["geometry_plan"] = plan
    return plan


def default_pins(ctx: FaceContext, plan: GeometryPlan) -> None:
    lm = ctx.lm
    plan.pin(lm[M.R_EYE + M.L_EYE + [468, 473]], 0.045 * ctx.iod)
    plan.pin(lm[M.LIPS_INNER], 0.045 * ctx.iod)


def jacobian_min(disp: np.ndarray, step: int = 1) -> float:
    d = disp[::step, ::step] / step
    dux, duy = np.gradient(d[..., 0], axis=1), np.gradient(d[..., 0], axis=0)
    dvx, dvy = np.gradient(d[..., 1], axis=1), np.gradient(d[..., 1], axis=0)
    return float(((1 - dux) * (1 - dvy) - duy * dvx).min())


MAX_STRETCH = 0.55  # largest local gradient of the field (55 % stretch or shear; pins alone reach ~0.4 at 2× power)
HARD_FLOOR, HARD_STRETCH = 0.3, 0.75  # beyond these the field is scaled down at once, whatever the history


def max_gradient(disp: np.ndarray) -> float:
    return float(max(np.abs(np.gradient(disp[..., c], axis=a)).max() for c in (0, 1) for a in (0, 1)))


def fold_guard(disp: np.ndarray, floor: float = 0.5, max_stretch: float | None = None) -> float:
    """Largest scale in (0, 1] keeping the backward map orientation-preserving with ≤ 2× local stretch
    (Jacobian ≥ ``floor``) and no gradient above ``max_stretch``, however many edits were stacked."""
    g = max_gradient(disp)
    limit = MAX_STRETCH if max_stretch is None else max_stretch
    stretch = min(1.0, limit / g) if g > 0 else 1.0  # the gradient is linear in the scale
    if jacobian_min(disp * stretch) >= floor:
        return stretch
    lo, hi = 0.0, stretch
    for _ in range(8):
        mid = (lo + hi) / 2
        if jacobian_min(disp * mid) >= floor:
            lo = mid
        else:
            hi = mid
    return lo


def apply(ctx: FaceContext, p: dict) -> None:
    plan = ctx.extras.get("geometry_plan")
    if plan is None or plan.empty:
        return
    default_pins(ctx, plan)
    disp = solve(plan, ctx.work.shape[:2])
    if disp is None:
        return
    occ = ctx.extras.get("geometry_occluders")
    if occ:  # occluders in front of the face (hair) are not dragged by the face's deformation
        disp = disp * (1 - np.clip(np.maximum.reduce(occ), 0, 1))[..., None]
    scale = fold_guard(disp)
    state = ctx.extras.get("temporal")
    if state is not None:
        # The edit's size must not pump between frames: approach a lower scale over a few frames and release it
        # over several seconds; only a field near folding (hard limits) is scaled down at once.
        key = ("geometry_fold_scale", ctx.face.track)
        prev = state.get(key)
        if prev is not None:  # a new shot or face starts at the scale it needs
            scale = max(scale, prev - 0.04) if scale < prev else min(scale, prev + 0.004)
        if scale > 0.0:
            scale = min(scale, fold_guard(disp, HARD_FLOOR, HARD_STRETCH))
        state[key] = scale
    if scale < 1.0:
        disp = disp * scale
        notes = ctx.extras.setdefault("notes", [])
        msg = "geometry was scaled down on some frames to avoid folding the image (stacked strong edits)"
        if msg not in notes:
            notes.append(msg)
        ctx.geometry["fold_guard_scale"] = round(scale, 3)
    orn = ctx.mask("ornaments")
    if orn.any():
        # Jewellery is a layer above the skin: take it out, warp the skin beneath, put it back exactly as filmed.
        # (Freezing the field on a thin chain would tear the warp, and warping it would drag or ghost it.)
        # The fill is used only where skin that sat under the jewellery has moved into view, so still pixels and
        # skin beside the chain stay exactly as filmed.
        under = np.clip(ops.gauss(orn, 0.006 * ctx.iod) * 2, 0, 1)
        src = warp(under, disp) * np.clip(np.linalg.norm(disp, axis=2) / 0.5, 0, 1)
        skin = warp(ctx.work, disp) * (1 - src[..., None]) + warp(ops.fill_masked(ctx.work, under, 0.02 * ctx.iod), disp) * src[..., None]
        keep = np.clip(ops.gauss(orn, 0.003 * ctx.iod) * 3, 0, 1)[..., None]  # firm edges: no half-dragged links
        ctx.work = skin * (1 - keep) + ctx.work * keep
    else:
        ctx.work = warp(ctx.work, disp)
    ctx.extras["geometry_disp"] = disp
    ctx.geometry["max_disp_px"] = float(np.linalg.norm(disp, axis=2).max())


NODE = register_node(Node("geometry", "geometry", "geometry", apply, always=True))
# 'geometry.deformation' (firmness/eyelid sliders) is registered by the contributing modules once they exist.
