"""Manual brush masks that follow the face.

A stroke is painted on one frame. When the document is saved, every point is anchored to the
tracked face of that frame (canonical-mesh triangle + barycentric weights, or face-local affine
coordinates off the mesh) together with the track it belongs to. On every rendered frame the
stroke is rebuilt from that frame's landmarks, so it moves, rotates and deforms with the face;
points on surfaces turned away from the camera are dropped.

Semantics (appearance stage):
  add       the module's effect is limited to the union of its 'add' strokes
  subtract  the module's effect is removed under its 'subtract' strokes
  protect   (any module) no appearance edit of any module changes the painted area
Brush radius is in units of inter-ocular distance, so a stroke keeps its size relative to the face.
"""

from __future__ import annotations

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.feature_tracking.anchors import anchor_point, locate
from aevex.pipeline.graph import GATE_HOOKS, FaceContext
from aevex.schemas.edit import EditDocument, MaskStroke


def _track_for(points_px: np.ndarray, faces: dict[int, np.ndarray]) -> int | None:
    """The face whose landmark hull is closest to the stroke centroid."""
    c = points_px.mean(0)
    best, best_d = None, np.inf
    for track, lm in faces.items():
        hull = cv2.convexHull(lm[:468, :2].astype(np.float32))
        d = -cv2.pointPolygonTest(hull, (float(c[0]), float(c[1])), True)  # < 0 inside
        if d < best_d:
            best, best_d = track, d
    return best


def _stroke_sets(doc: EditDocument) -> list[tuple[dict, list[int]]]:
    """(modules, tracks their strokes may land on): a person's own edits stay on that person's faces."""
    if doc.people is None:
        return [(doc.modules, doc.targets.track_ids)]
    shared = [t for t in doc.targets.track_ids if (p := doc.person_of(t)) is None or p.modules is None]
    return [(doc.modules, shared)] + [(p.modules, p.tracks) for p in doc.people if p.modules is not None]


def anchor_document(doc: EditDocument, analysis, width: int, height: int) -> int:
    """Fill ``anchors`` for strokes that have none. Returns how many strokes were anchored."""
    n = 0
    for modules, tracks in _stroke_sets(doc):
        for stroke in (s for state in modules.values() for s in state.masks):
            if stroke.anchors or stroke.frame >= analysis.frame_count:
                continue
            faces = {t: analysis.landmarks_px(i, width, height)
                     for t in tracks if (i := analysis.observation(stroke.frame, t)) is not None}
            if not faces:
                continue
            pts = np.asarray(stroke.points, np.float64) * [width, height]
            track = _track_for(pts, faces)
            stroke.anchors = [{"track": track, **anchor_point(p, faces[track])} for p in pts]
            n += 1
    return n


def stroke_mask(ctx: FaceContext, stroke: MaskStroke) -> np.ndarray | None:
    """Soft mask of ``stroke`` on the current frame, in ROI pixels (None if it belongs to another face)."""
    lm = ctx.face.landmarks
    x0, y0, _, _ = ctx.roi
    if stroke.anchors:
        if stroke.anchors[0].get("track") not in (None, ctx.face.track):
            return None
        pts = [pos for pos, visible in (locate(a, lm) for a in stroke.anchors) if visible]
    else:  # not anchored yet (e.g. painted on this preview frame): static image coordinates
        h, w = ctx.frame.shape[:2]
        pts = [np.array([px * w, py * h]) for px, py in stroke.points]
    if not pts:
        return None
    r = max(stroke.radius * ctx.iod, 1.0)
    m = np.zeros(ctx.work.shape[:2], np.uint8)
    poly = np.round((np.asarray(pts) - [x0, y0]) * 4).astype(np.int32)
    if len(poly) == 1:
        cv2.circle(m, tuple(int(v) for v in poly[0]), int(r * 4), 255, -1, cv2.LINE_AA, shift=2)
    else:
        cv2.polylines(m, [poly], False, 255, max(int(round(2 * r)), 1), cv2.LINE_AA, shift=2)
        for q in poly[[0, -1]]:  # round caps
            cv2.circle(m, tuple(int(v) for v in q), int(r * 4), 255, -1, cv2.LINE_AA, shift=2)
    out = m.astype(np.float32) / 255.0
    if stroke.feather > 0:
        out = cv2.GaussianBlur(out, (0, 0), max(stroke.feather * r * 0.5, 0.5))
    return out


def _union(ctx: FaceContext, strokes: list[MaskStroke]) -> np.ndarray | None:
    acc = None
    for s in strokes:
        m = stroke_mask(ctx, s)
        if m is not None:
            acc = m if acc is None else np.maximum(acc, m)
    return acc


def module_gate(ctx: FaceContext, module: str) -> np.ndarray | None:
    """Per-pixel weight (ROI) for ``module``'s appearance effect, or None when no stroke applies."""
    key = ("mask_gate", module)
    if key in ctx.extras:
        return ctx.extras[key]
    protect = ctx.extras.get("mask_protect", False)
    if protect is False:
        protect = _union(ctx, [s for st in ctx.doc.modules.values() if st.enabled for s in st.masks if s.mode == "protect"])
        ctx.extras["mask_protect"] = protect
    state = ctx.doc.modules.get(module)
    strokes = state.masks if state is not None else []
    add = _union(ctx, [s for s in strokes if s.mode == "add"])
    sub = _union(ctx, [s for s in strokes if s.mode == "subtract"])
    has_add = any(s.mode == "add" for s in strokes)
    gate = None
    if has_add or sub is not None or protect is not None:
        gate = add if add is not None else (np.zeros(ctx.work.shape[:2], np.float32) if has_add else np.ones(ctx.work.shape[:2], np.float32))
        if sub is not None:
            gate = gate * (1 - sub)
        if protect is not None:
            gate = gate * (1 - protect)
    ctx.extras[key] = gate
    return gate


GATE_HOOKS.append(module_gate)
features.register("masks.manual", "available", "mesh-anchored add/subtract/protect brush strokes that follow the face")
