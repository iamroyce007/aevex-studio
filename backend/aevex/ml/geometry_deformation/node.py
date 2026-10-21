"""Final geometry stage: solve all contributed control displacements as one field and warp once.

Contributors (eyebrow shape, facial firmness, eyelid tightening ...) run earlier in the geometry
stage and append to ``ctx.extras['geometry_plan']``. Eye openings, iris and lips are always pinned,
so blinks, gaze and lip-sync come from the original performance.
"""

from __future__ import annotations

import numpy as np

from aevex.ml.face import mesh as M
from aevex.ml.geometry_deformation.field import GeometryPlan, solve, warp
from aevex.pipeline.graph import FaceContext, Node, register_node

MAX_DISP = 0.12  # hard cap on any pixel's displacement, in inter-ocular distances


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


def fold_guard(disp: np.ndarray, floor: float = 0.5) -> float:
    """Largest scale in (0, 1] keeping the backward map orientation-preserving with ≤ 2× local stretch
    (Jacobian ≥ ``floor``), however many edits were stacked."""
    if jacobian_min(disp) >= floor:
        return 1.0
    lo, hi = 0.0, 1.0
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
    if state is not None:  # tighten instantly when needed, relax slowly: edit size must not breathe between frames
        key = ("geometry_fold_scale", ctx.face.track)
        scale = min(scale, state.get(key, 1.0) + 0.02)
        state[key] = scale
    if scale < 1.0:
        disp = disp * scale
        notes = ctx.extras.setdefault("notes", [])
        msg = "geometry was scaled down on some frames to avoid folding the image (stacked strong edits)"
        if msg not in notes:
            notes.append(msg)
        ctx.geometry["fold_guard_scale"] = round(scale, 3)
    ctx.work = warp(ctx.work, disp)
    ctx.extras["geometry_disp"] = disp
    ctx.geometry["max_disp_px"] = float(np.linalg.norm(disp, axis=2).max())


NODE = register_node(Node("geometry", "geometry", "geometry", apply, always=True))
# 'geometry.deformation' (firmness/eyelid sliders) is registered by the contributing modules once they exist.
