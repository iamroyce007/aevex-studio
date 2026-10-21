"""Core skin module: smoothing, pore/texture control, blemish and pigmentation clean-up, under-eye
darkness and skin tone. Every control maps to a mask-limited operation:

  smoothing / pore preservation / texture enhancement / natural highlights
      → edge-aware band attenuation on face skin (retouch.smooth); highlights are exempted
  blemish reduction  → skin-details defect maps (acne, post-acne marks, dark spots, bumps)
  pigmentation       → skin-details spot + tone chroma maps (dark spots, discoloration, redness)
  dark circles       → under-eye pigment/shadow separation (pigment share only)
  warmth / brightness / saturation → Lab shifts on face + neck skin (base layer only, texture kept)
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.skin_details import node as skin_details
from aevex.ml.transforms import retouch
from aevex.ml.under_eye import node as under_eye
from aevex.pipeline.graph import FaceContext, Node, register_node

KEYS = ("smoothing", "texture_enhancement", "blemish_reduction", "dark_circles", "pigmentation", "tone_warmth",
        "tone_brightness", "tone_saturation")


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in KEYS)


def _v(p: dict, k: str, default: float = 0) -> float:
    return float(p.get(k, default) or 0) / 100.0


def _defects(ctx: FaceContext, p: dict) -> None:
    bl, pg = _v(p, "blemish_reduction"), _v(p, "pigmentation")
    if not (bl or pg):
        return
    sd = {"texture_preservation": 100 * _v(p, "pore_preservation", 70)}
    if bl:
        sd.update(acne_mode="remove", acne=100 * bl, pores_mode="remove", bumps=60 * bl)
    sd.update(pigmentation_mode="remove", post_acne_marks=100 * max(bl, pg), dark_spots=100 * max(0.6 * bl, pg),
              discoloration=100 * pg, redness=50 * pg)
    skin_details.apply(ctx, sd)


def _texture(ctx: FaceContext, p: dict) -> None:
    sm, te = _v(p, "smoothing"), _v(p, "texture_enhancement")
    if not (sm or te):
        return
    skin_full = ctx.mask("face_skin")
    box = ctx.crop_box(skin_full, 0.05)
    if box is None:
        return
    x0, y0, x1, y1 = box
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    hl = retouch.highlights(L, a, b, ctx.iod, ctx.skin_ref["L"]) * _v(p, "highlight_preservation", 70)
    lab[..., 0] = retouch.smooth(L, ctx.iod, sm, keep=hl, pores=_v(p, "pore_preservation", 70), enhance=te)
    if sm:  # blemish-scale chroma blotches smooth with the lightness
        for c in (1, 2):
            ch = lab[..., c]
            lab[..., c] = ch + (ops.gauss(ch, 2 * retouch.SB * ctx.iod) - ch) * 0.6 * sm
    ctx.commit(ops.lab2bgr(lab), skin_full[y0:y1, x0:x1], box)


def tone_mask(ctx: FaceContext) -> np.ndarray:
    """Face skin + neck so the face never separates in colour from the neck."""
    return np.clip(np.maximum(ctx.mask("face_skin"), ctx.mask("neck")), 0, 1)


def _tone(ctx: FaceContext, p: dict) -> None:
    w, br, sat = _v(p, "tone_warmth"), _v(p, "tone_brightness"), _v(p, "tone_saturation")
    if not (w or br or sat):
        return
    m_full = tone_mask(ctx)
    box = ctx.crop_box(m_full, 0.03)
    if box is None:
        return
    x0, y0, x1, y1 = box
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L = lab[..., 0]
    if br:
        # shift the illumination layer; scale toward the ends so highlights don't clip and shadows stay deep
        base = ops.gauss(L, retouch.SL * ctx.iod)
        room = np.where(br > 0, np.clip((100 - base) / 40, 0, 1), np.clip(base / 40, 0, 1))
        lab[..., 0] = L + 12 * br * room
    if sat:
        # scale this person's mean skin chroma; local variation (flush, veins, shadows) is kept as is
        lab[..., 1] += ctx.skin_ref["a"] * 0.5 * sat
        lab[..., 2] += ctx.skin_ref["b"] * 0.5 * sat
    if w:
        lab[..., 2] += 8 * w
        lab[..., 1] += 2 * w
    ctx.commit(ops.lab2bgr(lab), m_full[y0:y1, x0:x1], box)


def apply(ctx: FaceContext, p: dict) -> None:
    _defects(ctx, p)
    dc = _v(p, "dark_circles")
    if dc:
        under_eye.apply(ctx, {"dark_circles": 100 * dc})
    _texture(ctx, p)
    _tone(ctx, p)


features.register("skin.retouch", "available", "edge-aware band smoothing with pore re-injection; defect maps for blemishes")
features.register("skin.tone", "available", "Lab warmth/brightness/saturation on face and neck skin together")

NODE = register_node(Node("skin", "skin", "appearance", apply, needs_segmentation=True, active=active))
