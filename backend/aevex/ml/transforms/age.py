"""Wrinkles & age: per-region line and fold softening plus an overall (texture-based) age appearance.

  forehead       elongated valley fill at two widths + lit-ridge flattening; raised brows keep
                 part of their expression lines
  crow's feet /  delegated to the under-eye crease engine (lash line and eye opening excluded)
  under-eye
  smile lines    perioral + marionette creases and fold shading
  nasolabial     fold-shading lift (broad deficit vs smoothed surroundings) + crease fill; smiles keep
                 part of the fold so expressions stay readable
  cheek texture  mid-band (crepey/uneven) attenuation + fine crease fill on the cheeks
  overall        −: all of the above at reduced strength plus skin evenness;
                 +: deepen existing lines, coarsen texture, slight sallowness and spot emphasis.
                 A heuristic appearance control, not a learned or biological age model.
Original pores are re-injected after every fill.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.ml.under_eye import node as under_eye
from aevex.pipeline.graph import FaceContext, Node, register_node

REGIONS = ("forehead", "crows_feet", "smile_lines", "nasolabial", "under_eye", "cheek_texture")


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in REGIONS + ("overall",))


def _expr(ctx: FaceContext, *names: str) -> float:
    return float(np.clip(max(ctx.blend_shape(n) for n in names), 0, 1))


def apply(ctx: FaceContext, p: dict) -> None:
    ov = float(p.get("overall", 0) or 0) / 100.0
    young, old = max(-ov, 0.0), max(ov, 0.0)
    s = {k: float(np.clip(float(p.get(k, 0) or 0) / 100.0 + 0.6 * young, 0, 1)) for k in REGIONS}

    if s["under_eye"] or s["crows_feet"]:
        under_eye.apply(ctx, {"wrinkles": 100 * s["under_eye"], "fine_creases": 70 * s["under_eye"],
                              "crows_feet": 100 * s["crows_feet"]})

    skin_full = ctx.mask("face_skin")
    masks = {"forehead": ctx.mask("forehead"), "smile_lines": ctx.mask("smile_lines"),
             "nasolabial": ctx.mask("nasolabial"), "cheek_texture": ctx.mask("cheeks")}
    zone_full = np.maximum.reduce([masks[k] * (s[k] > 0) for k in masks] + [skin_full * (young + old > 0)])
    box = ctx.crop_box(zone_full, 0.06)
    if box is None:
        return
    x0, y0, x1, y1 = box
    m = {k: v[y0:y1, x0:x1] for k, v in masks.items()}
    skin = skin_full[y0:y1, x0:x1]
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    L = L0.copy()

    smile = _expr(ctx, "mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight")
    brows_up = _expr(ctx, "browInnerUp", "browOuterUpLeft", "browOuterUpRight")
    lift = np.zeros_like(L)
    fade = np.zeros_like(L)  # where wrinkle-scale undulation is also flattened (deep-wrinkle fading)
    if s["forehead"]:
        w = s["forehead"] * m["forehead"] * (1 - 0.35 * brows_up)
        lift += w * retouch.deep_crease_fill(L, iod)
        lift -= w * 0.7 * np.maximum(retouch.ridge_height(L, iod, 0.02), retouch.ridge_height(L, iod, 0.06))
        fade = np.maximum(fade, w)
    if s["smile_lines"]:
        w = s["smile_lines"] * m["smile_lines"] * (1 - 0.4 * smile)
        lift += w * np.maximum(retouch.deep_crease_fill(L, iod, (0.012, 0.025, 0.05)), retouch.fold_depth(L, iod, 0.03, 0.12))
        fade = np.maximum(fade, w)
    if s["nasolabial"]:
        w = s["nasolabial"] * m["nasolabial"] * (1 - 0.5 * smile)
        lift += w * np.maximum(retouch.fold_depth(L, iod, 0.04, 0.18), retouch.deep_crease_fill(L, iod, (0.03, 0.06)))
        fade = np.maximum(fade, 0.7 * w)
    L = L + lift
    if fade.any():
        bd = retouch.split(L, iod)
        bd.mid = bd.mid * (1 - 0.6 * fade)
        bd.low = bd.low * (1 - 0.3 * fade)
        L = bd.join()
    if s["cheek_texture"] or young:
        bd = retouch.split(L, iod)
        w = 0.7 * s["cheek_texture"] * m["cheek_texture"] + 0.35 * young * skin
        bd.mid = bd.mid * (1 - w)
        L = bd.join() + 0.6 * s["cheek_texture"] * m["cheek_texture"] * retouch.crease_depth(bd.join(), iod, 0.012)
    if old:
        deepen = (0.4 * retouch.crease_depth(L0, iod, 0.012) + 0.9 * retouch.crease_depth(L0, iod, 0.03)
                  + 0.5 * retouch.crease_depth(L0, iod, 0.06))
        L = L - old * 0.5 * ops.gauss(deepen, 0.006 * iod) * skin  # lines deepen; pores are not cracked open
        bd = retouch.split(L, iod)
        bd.mid = bd.mid * (1 + 0.25 * old * skin)
        L = bd.join()
        lab[..., 2] += 2.5 * old * skin  # slight sallowness
        lab[..., 0] = L - 1.5 * old * skin
    else:
        lab[..., 0] = L
    if not old:
        # restore pores, but not the fine lines that were just filled
        on_crease = ops.smoothstep(retouch.crease_depth(L0, iod, 0.012), 0.8, 3.0) * np.clip(fade + lift / 4.0, 0, 1)
        lab[..., 0] = retouch.reinject_fine(lab[..., 0], L0, iod, 0.85 * (1 - on_crease))
        # the filled lines get the person's own skin texture, cloned from clean skin beside them
        removed = np.clip(ops.smoothstep(np.abs(lift), 1.0, 4.0) + on_crease * ops.smoothstep(np.abs(lift), 0.3, 1.5), 0, 1)
        lab[..., 0] = retouch.texture_cover(lab[..., 0], L0, iod, removed, ctx.regions.ex, ctx.regions.ey)
    commit_mask = np.maximum.reduce([m[k] * (s[k] > 0) for k in m] + [skin * (young + old > 0)])
    ctx.commit(ops.lab2bgr(lab), commit_mask, box)


features.register("age.wrinkles", "available", "per-region elongated-valley fill and fold-shading lift; pores re-injected")
features.register("age.overall", "experimental", "heuristic texture-based age appearance; not a learned age model")

NODE = register_node(Node("age", "age", "appearance", apply, needs_segmentation=True, active=active))
