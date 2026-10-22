"""Local adjustment brush: paint exactly where an edit should happen, with its own effect and strength.

Each stroke (module ``brush``) is anchored to the tracked face mesh when the document is saved, so it
follows the face through expressions and head turns. Effects (``stroke.target``) are applied only
inside the stroke's soft mask, with the stroke's ``amount`` × the module strength:
  smooth     edge-aware smoothing, pores kept           wrinkles  deep valley fill + ridge flattening
  heal       remove what is under the stroke: harmonic fill from the surrounding skin + transplanted pores
  lighten / darken     illumination-layer shift (texture kept)
  warm / cool / saturate / desaturate     chroma changes
  sharpen    fine detail boost                          lift      move the painted area up (geometry stage)
'protect' strokes shield the area from every module; 'subtract' (eraser) strokes cut brush effects out.
"""

from __future__ import annotations

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.feature_tracking.masks import stroke_mask
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

EFFECTS = ("smooth", "wrinkles", "heal", "lighten", "darken", "warm", "cool", "saturate", "desaturate", "sharpen", "lift")


def _strokes(ctx: FaceContext, geometry: bool):
    st = ctx.doc.modules.get("brush")
    if st is None or not st.enabled:
        return []
    return [s for s in st.masks if s.mode == "add" and (s.target == "lift") == geometry and s.target in EFFECTS]


def heal_region(lab: np.ndarray, m: np.ndarray, r_px: float) -> np.ndarray:
    """Fill the binary region ``m`` from its surroundings (per Lab channel) and transplant fine texture
    from the cleanest neighbouring offset, so the result keeps real pores instead of a smooth blob."""
    mask = (m > 0.35).astype(np.uint8) * 255
    if not mask.any():
        return lab
    rad = max(float(r_px), 2.0)
    filled = np.dstack([cv2.inpaint(lab[..., c].astype(np.float32), mask, rad, cv2.INPAINT_TELEA) for c in range(3)])
    L = lab[..., 0]
    sig = max(rad * 0.25, 0.6)
    fine = L - ops.gauss(L, sig)
    busy = ops.gauss(np.abs(fine), rad)
    best, best_score = None, np.inf
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        dx, dy = 2.6 * rad * np.cos(ang), 2.6 * rad * np.sin(ang)
        tm = np.float32([[1, 0, dx], [0, 1, dy]])
        donor_mask = cv2.warpAffine(mask, tm, mask.shape[::-1], flags=cv2.INTER_NEAREST, borderValue=255)
        if (donor_mask > 0).sum() == 0:
            continue
        donor_busy = cv2.warpAffine(busy, tm, mask.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        overlap = ((donor_mask > 0) & (mask > 0)).mean()
        score = float(donor_busy[mask > 0].mean()) + 10.0 * overlap
        if score < best_score:
            best, best_score = tm, score
    if best is not None:
        donor_fine = cv2.warpAffine(fine.astype(np.float32), best, mask.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        filled[..., 0] = filled[..., 0] - (filled[..., 0] - ops.gauss(filled[..., 0], sig)) + donor_fine
    return filled


def _apply_effect(lab: np.ndarray, effect: str, a: float, iod: float, r_px: float, m: np.ndarray,
                  axes: tuple[np.ndarray, np.ndarray] = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    out = lab.copy()
    if effect == "smooth":
        out[..., 0] = retouch.smooth(L, iod, a, pores=0.7)
        for c in (1, 2):
            out[..., c] = lab[..., c] + (ops.gauss(lab[..., c], 2 * retouch.SB * iod) - lab[..., c]) * 0.6 * a
    elif effect == "wrinkles":
        crease = a * retouch.deep_crease_fill(L, iod)
        L2 = L + crease - a * 0.6 * retouch.ridge_height(L, iod, 0.03)
        bd = retouch.split(L2, iod)
        bd.mid = bd.mid * (1 - 0.5 * a)
        L3 = retouch.reinject_fine(bd.join(), L, iod, 0.6)
        out[..., 0] = retouch.texture_cover(L3, L, iod, ops.smoothstep(crease, 1.0, 4.0) * m, *axes)
    elif effect == "heal":
        healed = heal_region(lab, m, r_px)
        out = lab + (healed - lab) * min(a * 1.2, 1.0)
    elif effect in ("lighten", "darken"):
        sign = 1.0 if effect == "lighten" else -1.0
        base = ops.gauss(L, retouch.SL * iod)
        room = np.clip((100 - base) / 40, 0, 1) if sign > 0 else np.clip(base / 40, 0, 1)
        out[..., 0] = L + sign * 14.0 * a * room
    elif effect in ("warm", "cool"):
        sign = 1.0 if effect == "warm" else -1.0
        out[..., 2] = B + sign * 7.0 * a
        out[..., 1] = A + sign * 1.5 * a
    elif effect in ("saturate", "desaturate"):
        g = 1 + (0.6 if effect == "saturate" else -0.7) * a
        out[..., 1], out[..., 2] = A * g, B * g
    elif effect == "sharpen":
        out[..., 0] = L + (L - ops.gauss(L, 0.012 * iod)) * 1.5 * a
    return out


def apply(ctx: FaceContext, p: dict) -> None:
    strength = float(p.get("strength", 100) or 0) / 100.0
    strokes = _strokes(ctx, geometry=False)
    if not strokes or strength <= 0:
        return
    for s in strokes:
        m = stroke_mask(ctx, s)
        if m is None or m.max() <= 0.01:
            continue
        r_px = s.radius * ctx.iod
        box = ops.bbox_of(m, int(3 * r_px) + 4)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        mm = m[y0:y1, x0:x1]
        lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
        edited = _apply_effect(lab, s.target, strength * s.amount / 100.0, ctx.iod, r_px, mm, (ctx.regions.ex, ctx.regions.ey))
        ctx.commit(ops.lab2bgr(edited), mm, box)


def lift(ctx: FaceContext, p: dict) -> None:
    strength = float(p.get("strength", 100) or 0) / 100.0
    strokes = _strokes(ctx, geometry=True)
    if not strokes or strength <= 0:
        return
    from aevex.ml.feature_tracking.anchors import locate
    from aevex.ml.geometry_deformation.node import plan_for

    plan = plan_for(ctx)
    x0, y0, _, _ = ctx.roi
    up = -ctx.regions.ey
    for s in strokes:
        if s.anchors:
            if s.anchors[0].get("track") not in (None, ctx.face.track):
                continue
            pts = np.array([pos for pos, vis in (locate(a, ctx.face.landmarks) for a in s.anchors) if vis])
        else:
            h, w = ctx.frame.shape[:2]
            pts = np.array([[px * w, py * h] for px, py in s.points])
        if len(pts) == 0:
            continue
        pts = pts - [x0, y0]
        plan.add(pts[:: max(len(pts) // 12, 1)], up * 0.06 * ctx.iod * strength * s.amount / 100.0, max(s.radius * ctx.iod, 2.0))


def active(p: dict) -> bool:
    return True  # strokes live in the module's masks; the node returns immediately when there are none


features.register("brush.local", "available", "mesh-anchored local adjustments painted per stroke (effect + strength)")

NODE = register_node(Node("brush_local", "brush", "appearance", apply, active=active))
GEOMETRY_NODE = register_node(Node("brush_lift", "brush", "geometry", lift, active=active))
