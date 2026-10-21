"""Per-feature editing of tracked skin marks (moles, warts, freckles, birthmarks, spots).

Cosmetic edits only. Identity-defining marks are preserved unless the user explicitly overrides
that individual feature, even when its category default is 'remove'.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.feature_tracking.tracker import MarkTracker
from aevex.ml.imaging import ops
from aevex.ml.texture_reconstruction.inpaint import edit_mark
from aevex.pipeline.graph import FaceContext, Node, PROTECT_HOOKS, register_node
from aevex.pipeline.keyframes import evaluate

KIND_PARAM = {"mole": "moles_mode", "wart": "warts_mode", "skin_tag": "warts_mode", "freckle": "freckles_mode",
              "birthmark": "birthmarks_mode"}


def resolve(ctx: FaceContext, feat: dict, p: dict) -> tuple[str, float, bool]:
    """(mode, amount 0..1, explicit) for a feature on the current frame."""
    override = ctx.doc.features.get(feat["id"])
    if override is not None:
        return override.mode, float(evaluate(override.amount, ctx.frame_index)) / 100.0, True
    mode = p.get(KIND_PARAM.get(feat["kind"], "spots_mode"), "preserve")
    if feat.get("identity_defining") and p.get("protect_identity", True) and mode in ("remove", "reduce"):
        mode = "preserve"
    return mode, float(p.get("amount", 80)) / 100.0, False


def positions(ctx: FaceContext) -> list[tuple[dict, object]]:
    cached = ctx.extras.get("_mark_positions")
    if cached is not None:
        return cached
    feats = [f for f in ctx.extras.get("features", []) if f.get("track_index") == ctx.face.track]
    tracker: MarkTracker = ctx.extras.setdefault("mark_tracker", MarkTracker())
    L = ops.bgr2lab(ctx.orig)[..., 0]
    t = float(ctx.extras.get("time", ctx.frame_index / 25.0))
    out = [(f, tracker.locate(f, ctx.face.landmarks, ctx.frame_index, t, L, origin=ctx.roi[:2])) for f in feats]
    ctx.extras["_mark_positions"] = out
    return out


def protect_hook(ctx: FaceContext) -> None:
    p = ctx.params("marks")
    if p is None and not ctx.doc.features:
        return
    p = p or {}
    x0, y0 = ctx.roi[:2]
    for feat, pos in positions(ctx):
        mode, _, _ = resolve(ctx, feat, p)
        override = ctx.doc.features.get(feat["id"])
        if not pos.visible or not (mode == "preserve" or (override is not None and override.protect)):
            continue
        h, w = ctx.protect.shape
        yy, xx = np.ogrid[:h, :w]
        d = np.sqrt((xx - (pos.x - x0)) ** 2 + (yy - (pos.y - y0)) ** 2)
        disk = np.clip((pos.radius * 1.8 - d) / max(pos.radius * 0.5, 1.0), 0, 1).astype(np.float32)
        ctx.protect = np.maximum(ctx.protect, disk)


def apply(ctx: FaceContext, p: dict) -> None:
    skin = ctx.mask("face_skin")
    x0, y0 = ctx.roi[:2]
    for feat, pos in positions(ctx):
        mode, amount, _ = resolve(ctx, feat, p or {})
        if mode in ("preserve",) or amount <= 0 or not pos.visible:
            continue
        if mode == "reference_match":
            ref = (ctx.extras.get("reference_targets") or {}).get("marks", {})
            mode = "preserve" if ref.get(feat["id"], "absent") == "present" else "reduce"
            if mode == "preserve":
                continue
        res = edit_mark(ctx.work, pos.x - x0, pos.y - y0, pos.radius, mode, amount, skin)
        if res is None:
            continue
        box, edited, soft = res
        ctx.commit(edited, soft, box)  # commit respects protect: never edits inside a preserved feature


features.register("marks.tracking", "available", "mesh-anchored, blob-snapped, One-Euro smoothed, manual offset keyframes")
features.register("marks.editing", "available", "harmonic fill + donor fine texture; identity-defining marks preserved by default")

PROTECT_HOOKS.append(protect_hook)
NODE = register_node(Node("marks", "marks", "appearance", apply))
