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

MAX_DISP = 0.09  # hard cap on any pixel's displacement, in inter-ocular distances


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


def apply(ctx: FaceContext, p: dict) -> None:
    plan = ctx.extras.get("geometry_plan")
    if plan is None or plan.empty:
        return
    default_pins(ctx, plan)
    disp = solve(plan, ctx.work.shape[:2])
    if disp is None:
        return
    ctx.work = warp(ctx.work, disp)
    ctx.extras["geometry_disp"] = disp
    ctx.geometry["max_disp_px"] = float(np.linalg.norm(disp, axis=2).max())


NODE = register_node(Node("geometry", "geometry", "geometry", apply, always=True))
# 'geometry.deformation' (firmness/eyelid sliders) is registered by the contributing modules once they exist.
