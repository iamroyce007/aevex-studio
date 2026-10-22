"""Neck retouch on the body-skin segment below the jawline (never face landmarks alone).

  wrinkle reduction   horizontal neck lines: elongated valley fill at two widths + fold shading
  smoothing           edge-aware band attenuation (the jaw shadow edge is structural and kept)
  pigmentation        spot-scale dark/brown deviations and low-frequency chroma unevenness
  texture preservation original fine band re-injected
  rejuvenation        master intensity for all of the above
Jewellery and accessories on the neck (regions.ornaments) are not skin: they are filled in from the skin
around them before any filter runs, so a chain can neither be read as a neck line nor smeared into the
skin by smoothing, and the original pixels are put back on top at the end.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import PROTECT_HOOKS, FaceContext, Node, register_node

KEYS = ("wrinkle_reduction", "smoothing", "pigmentation")


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in KEYS) and float(p.get("rejuvenation", 100) or 0) > 0


def apply(ctx: FaceContext, p: dict) -> None:
    k = float(p.get("rejuvenation", 100) or 0) / 100.0
    v = {key: k * float(p.get(key, 0) or 0) / 100.0 for key in KEYS}
    neck_full = ctx.mask("neck")
    box = ctx.crop_box(neck_full, 0.04)
    if box is None:
        return
    x0, y0, x1, y1 = box
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    orn = np.clip(ctx.mask("ornaments")[y0:y1, x0:x1], 0, 1)
    jewellery = orn.max() > 0.05
    if jewellery:  # jewellery (and its anti-aliased rim) takes the surrounding skin's values before any filter
        lab = ops.fill_masked(lab, np.clip(ops.gauss(orn, 0.006 * iod) * 2, 0, 1), 0.02 * iod)
    orig = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    lines = None
    if v["wrinkle_reduction"]:
        lines = v["wrinkle_reduction"] * (0.7 * retouch.crease_depth(L, iod, 0.02) + retouch.crease_depth(L, iod, 0.045)
                                          + 0.6 * retouch.fold_depth(L, iod, 0.03, 0.12))
        L = L + lines
    if v["smoothing"]:
        L = retouch.smooth(L, iod, v["smoothing"], pores=1.0)
    if v["pigmentation"]:
        bd = retouch.split(L, iod)
        spot = ops.smoothstep(-(bd.mid + 0.5 * bd.low), 1.0, 5.0)
        bd.mid = bd.mid * (1 - v["pigmentation"] * spot)
        L = bd.join()
        for ch in (a, b):
            ch += (ops.gauss(ch, retouch.SL * iod) - ch) * 0.7 * v["pigmentation"]
    tp = float(p.get("texture_preservation", 70) or 0) / 100.0
    L = retouch.reinject_fine(L, L0, iod, tp)
    if lines is not None:  # neck lines are covered with the neck's own texture, not left smooth
        L = retouch.texture_cover(L, L0, iod, ops.smoothstep(lines, 1.0, 4.0), ctx.regions.ex, ctx.regions.ey, exclude=orn)
    lab[..., 0] = L
    if jewellery:  # the jewellery itself, exactly as filmed, on top
        lab = lab * (1 - orn[..., None]) + orig * orn[..., None]
    ctx.commit(ops.lab2bgr(lab), neck_full[y0:y1, x0:x1] * (1 - orn), box)


def protect_ornaments(ctx: FaceContext) -> None:
    """Every appearance edit leaves jewellery and accessories exactly as filmed."""
    orn = ctx.mask("ornaments")
    if orn.any():
        ctx.protect = np.maximum(ctx.protect, np.clip(orn, 0, 1))


PROTECT_HOOKS.append(protect_ornaments)

features.register("neck.retouch", "available", "neck-line fill, smoothing and pigmentation on the body-skin segment",
                  models=("mediapipe_selfie_multiclass",))

NODE = register_node(Node("neck", "neck", "appearance", apply, needs_segmentation=True, active=active))
