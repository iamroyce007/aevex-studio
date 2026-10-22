"""Facial firmness: texture refinement and geometry reshaping as two separate systems.

Texture (appearance stage, 'firmness.texture'):
  nasolabial folds / marionette lines  fold-shading lift + crease fill (smiles keep part of the fold)
  jowl shadows                         broad shadow-deficit lift on the jowls
  volume                               light-based fill of cheek/submalar hollows (no geometry)
  loose skin                           crepey mid-band attenuation on the lower face
Geometry (geometry stage, 'geometry.deformation'): sparse control displacements in the face-local
frame added to the shared deformation plan, which warps once with eyes, iris, lips and nose pinned.
  cheek lift, jowl tightening, jawline definition, lower-face lift, double chin, neck tightening,
  brow-area lift, contour refinement
Magnitudes are fractions of inter-ocular distance, scaled per side by foreshortening (a turned-away
side moves less), damped by smiles (cheeks) and jaw opening (lower face) so expressions and speech
read through. This is a bounded 2D landmark-driven field, not a 3D facial model.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

TEXTURE = ("nasolabial_folds", "marionette_lines", "jowl_shadows", "volume", "loose_skin")
GEOMETRY = ("cheek_lift", "jowls", "jawline", "lower_face", "double_chin", "neck_tightening", "brow_lift",
            "contour_refinement")
CHEEK = {"R": [205, 50, 187, 123, 147], "L": [425, 280, 411, 352, 376]}  # kept clear of the lower lid
CONTOUR = {"R": [234, 93, 132, 58], "L": [454, 323, 361, 288]}
BROWS = {"R": M.R_BROW_UPPER + M.R_BROW_LOWER, "L": M.L_BROW_UPPER + M.L_BROW_LOWER}
POWER = 2.0  # slider strength multiplier: 50 now does what 100 did before
SPREAD = 1.6  # reshaping falloffs widened with the doubled travel, so the field stays as smooth as before


def _vals(p: dict, keys) -> dict[str, float]:
    return {k: float(p.get(k, 0) or 0) / 100.0 for k in keys}


def _expr(ctx: FaceContext, *names: str) -> float:
    return float(np.clip(max(ctx.blend_shape(n) for n in names), 0, 1))


# ------------------------------------------------------------------------------------------- texture
def texture(ctx: FaceContext, p: dict) -> None:
    v = _vals(p, TEXTURE)
    if not any(v.values()):
        return
    masks = {"nasolabial": ctx.mask("nasolabial"), "marionette": ctx.mask("marionette"), "jowls": ctx.mask("jowls"),
             "cheeks": ctx.mask("cheeks")}
    lower = np.maximum.reduce([masks["jowls"], masks["marionette"], masks["cheeks"] * 0.6])
    use = {"nasolabial": v["nasolabial_folds"], "marionette": v["marionette_lines"], "jowls": v["jowl_shadows"],
           "cheeks": v["volume"]}
    zone_full = np.maximum.reduce([m * (use[k] > 0) for k, m in masks.items()] + [lower * (v["loose_skin"] > 0)])
    box = ctx.crop_box(zone_full, 0.08)
    if box is None:
        return
    x0, y0, x1, y1 = box
    m = {k: mm[y0:y1, x0:x1] for k, mm in masks.items()}
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    L = L0.copy()
    smile = _expr(ctx, "mouthSmileLeft", "mouthSmileRight")
    lift = np.zeros_like(L)
    lines = np.zeros_like(L)  # the crease (line) part of the fills, which is covered with texture afterwards

    def fill(amount: float, coef: float) -> float:  # share of a fold's depth to fill: at most all of it (no ridge)
        return min(POWER * amount * coef, 1.0)

    if v["nasolabial_folds"]:
        line = m["nasolabial"] * (1 - 0.5 * smile) * fill(v["nasolabial_folds"], 0.4) * retouch.crease_depth(L, iod, 0.03)
        lift += line + m["nasolabial"] * (1 - 0.5 * smile) * fill(v["nasolabial_folds"], 0.85) * retouch.fold_depth(L, iod, 0.04, 0.18)
        lines += line
    if v["marionette_lines"]:
        line = m["marionette"] * fill(v["marionette_lines"], 1.0) * retouch.crease_depth(L, iod, 0.025)
        lift += line + m["marionette"] * fill(v["marionette_lines"], 0.8) * retouch.fold_depth(L, iod, 0.03, 0.14)
        lines += line
    if v["jowl_shadows"]:
        lift += fill(v["jowl_shadows"], 0.8) * m["jowls"] * retouch.fold_depth(L, iod, 0.06, 0.25)
    if v["volume"]:  # hollows are shading deficits at cheek scale; fill them with light, not geometry
        lift += fill(v["volume"], 0.7) * m["cheeks"] * retouch.fold_depth(L, iod, 0.08, 0.35)
    L = L + lift
    if v["loose_skin"]:
        bd = retouch.split(L, iod)
        bd.mid = bd.mid * (1 - min(0.6 * POWER * v["loose_skin"], 0.95) * lower[y0:y1, x0:x1])
        L = bd.join()
    lab[..., 0] = retouch.reinject_fine(L, L0, iod, 0.85)
    if lines.any():
        lab[..., 0] = retouch.texture_cover(lab[..., 0], L0, iod, ops.smoothstep(lines, 1.0, 4.0),
                                            ctx.regions.ex, ctx.regions.ey)
    ctx.commit(ops.lab2bgr(lab), zone_full[y0:y1, x0:x1], box)


# ------------------------------------------------------------------------------------------ geometry
def visibility(lm: np.ndarray) -> dict[str, float]:
    """Per-side foreshortening (1 = facing the camera); the far side of a turned head moves less."""
    w = {"R": float(np.linalg.norm(lm[33] - lm[133])), "L": float(np.linalg.norm(lm[263] - lm[362]))}
    top = max(w.values()) + 1e-6
    return {s: float(np.clip(x / top, 0, 1)) ** 1.5 for s, x in w.items()}


def geometry(ctx: FaceContext, p: dict) -> None:
    from aevex.ml.geometry_deformation.node import plan_for

    v = {k: POWER * x for k, x in _vals(p, GEOMETRY).items()}
    if not any(v.values()):
        return
    plan = plan_for(ctx)
    lm, iod = ctx.lm, ctx.iod
    ex, ey = ctx.regions.ex, ctx.regions.ey
    up = -ey
    vis = visibility(lm)
    centre = lm[M.FACE_OVAL].mean(0)
    smile = _expr(ctx, "mouthSmileLeft", "mouthSmileRight")
    jaw_open = _expr(ctx, "jawOpen")
    chin = lm[M.CHIN]

    for side in ("R", "L"):
        out = -ex if side == "R" else ex
        k = vis[side]
        if v["cheek_lift"]:
            plan.add(lm[CHEEK[side]], (up + 0.35 * out) * 0.08 * iod * v["cheek_lift"] * (1 - 0.5 * smile) * k, SPREAD * 0.22 * iod)
        if v["jowls"]:
            pts = lm[M.R_JOWL if side == "R" else M.L_JOWL]
            inward = (centre - pts) / (np.linalg.norm(centre - pts, axis=1, keepdims=True) + 1e-6)
            plan.add(pts, (0.6 * inward + 0.8 * up) * 0.09 * iod * v["jowls"] * k, SPREAD * 0.19 * iod)
        if v["brow_lift"]:
            plan.add(lm[BROWS[side]], up * 0.035 * iod * v["brow_lift"] * k, SPREAD * 0.14 * iod)
        if v["contour_refinement"]:
            plan.add(lm[CONTOUR[side]], -out * 0.03 * iod * v["contour_refinement"] * k, SPREAD * 0.12 * iod)
    if v["jawline"]:  # tuck the soft tissue just below the jaw toward the jawline; the bone line stays
        jaw = lm[M.JAW[3:-3]]
        plan.add(jaw + ey * 0.12 * iod, up * 0.07 * iod * v["jawline"], SPREAD * 0.16 * iod)
    if v["lower_face"]:
        plan.add(lm[[152, 148, 377, 176, 400, 58, 288, 172, 397]], up * 0.055 * iod * v["lower_face"] * (1 - 0.6 * jaw_open),
                 SPREAD * 0.22 * iod)
    if v["double_chin"]:
        below = np.array([chin + ey * d * iod + ex * s * iod for d in (0.2, 0.35, 0.5) for s in (-0.25, 0.0, 0.25)])
        plan.add(below, up * 0.12 * iod * v["double_chin"], SPREAD * 0.24 * iod)
    if v["neck_tightening"]:
        neck = np.array([chin + ey * d * iod + ex * s * iod for d in (0.7, 0.95, 1.2) for s in (-0.35, 0.0, 0.35)])
        plan.add(neck, up * 0.06 * iod * v["neck_tightening"], SPREAD * 0.25 * iod)
    # keep the mouth and nose where the performance put them
    plan.pin(lm[M.LIPS_OUTER], 0.055 * iod)
    plan.pin(lm[[1, 4, M.R_ALAR, M.L_ALAR, 98, 327]], 0.05 * iod)


features.register("firmness.texture", "available", "fold/jowl/hollow shading lift and loose-skin texture; pores re-injected")
features.register("geometry.deformation", "experimental",
                  "bounded 2D landmark-driven deformation (cheeks, jowls, jawline, chin, neck, brows, lower lid); "
                  "eyes, lips and nose pinned; not a 3D facial model")

TEXTURE_NODE = register_node(Node("firmness_texture", "firmness", "appearance", texture,
                                  active=lambda p: any(float(p.get(k, 0) or 0) for k in TEXTURE)))
GEOMETRY_NODE = register_node(Node("firmness_geometry", "firmness", "geometry", geometry,
                                   active=lambda p: any(float(p.get(k, 0) or 0) for k in GEOMETRY)))
