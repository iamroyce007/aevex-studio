"""Neck retouch on the body-skin segment below the jawline (never face landmarks alone).

  wrinkle reduction   horizontal neck lines: elongated valley fill at two widths + fold shading
  smoothing           edge-aware band attenuation (the jaw shadow edge is structural and kept)
  pigmentation        spot-scale dark/brown deviations and low-frequency chroma unevenness
  texture preservation original fine band re-injected
  rejuvenation        master intensity for all of the above
"""

from __future__ import annotations

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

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
    L0 = lab[..., 0].copy()
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    if v["wrinkle_reduction"]:
        L = L + v["wrinkle_reduction"] * (0.7 * retouch.crease_depth(L, iod, 0.02) + retouch.crease_depth(L, iod, 0.045)
                                          + 0.6 * retouch.fold_depth(L, iod, 0.03, 0.12))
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
    lab[..., 0] = L
    ctx.commit(ops.lab2bgr(lab), neck_full[y0:y1, x0:x1], box)


features.register("neck.retouch", "available", "neck-line fill, smoothing and pigmentation on the body-skin segment",
                  models=("mediapipe_selfie_multiclass",))

NODE = register_node(Node("neck", "neck", "appearance", apply, needs_segmentation=True, active=active))
