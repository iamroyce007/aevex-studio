"""Hair: recolour, grey removal/addition, shine and strand texture on segmented scalp hair.

The hair matte is the selfie-multiclass hair probability inside this person's head zone (other
people's hair is excluded). All edits keep the hair's own lightness structure (strands, shading):

  recolour   move median lightness toward the target (bounded: dark→platinum is not attempted) with
             strand contrast rescaled, chroma set from the target and modulated by local lightness
  grey −     grey strands (low chroma, lighter than the person's pigmented hair) are re-pigmented
             toward that pigmented colour (or the chosen colour when the hair is fully grey)
  grey +     reflectance raised toward silver as a smooth ashy blend, temples first, with gentle
             face-anchored variation (moves with the head, no shimmer); strand texture is kept by the
             albedo scaling. Discrete strand-level greying would need a generative model.
  shine      lit strand ridges (top-hat) boosted or compressed
  texture    fine strand band boosted or smoothed (guided filter, edge-preserving)

Density, hairline and hairstyle replacement need a validated generative model and stay unavailable.
"""

from __future__ import annotations

import hashlib

import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

KEYS = ("color_strength", "grey_intensity", "shine", "texture")


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in KEYS)


def _seed(ctx: FaceContext) -> int:
    return int(hashlib.sha256(f"{ctx.extras.get('project', '')}:{ctx.face.track}:hair".encode()).hexdigest()[:8], 16)


def _uv_of(ctx: FaceContext, idx: int, iod: float) -> tuple[float, float]:
    d = ctx.lm[idx] - ctx.lm[168]
    return float(d @ ctx.regions.ex) / iod, float(d @ ctx.regions.ey) / iod


def apply(ctx: FaceContext, p: dict) -> None:
    v = {k: float(p.get(k, 0) or 0) / 100.0 for k in KEYS}
    hair_full = ctx.mask("hair")
    box = ctx.crop_box(hair_full, 0.02)
    if box is None:
        return
    x0, y0, x1, y1 = box
    hm = hair_full[y0:y1, x0:x1]
    sel = hm > 0.85  # statistics from the matte core; soft edges mix with skin/background
    if sel.sum() < 50:
        return
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    target = retouch.hex_to_lab(str(p.get("color") or "#3b2a1f"))
    # colours are specified for a well-exposed shot; the face skin tells us this scene's exposure
    skin_L = ctx.skin_ref["L"]
    Y_target = retouch.scene_luminance(target[0], skin_L, 65.0)
    L_target = float(retouch.from_lin(Y_target))

    def pigment(L_new, ab_ref, L_ref):
        k = np.clip(L_new / max(L_ref, 1.0), 0, 1.4)  # Lab chroma scales ~ with lightness at fixed chromaticity
        return ab_ref[0] * k, ab_ref[1] * k

    if v["color_strength"]:
        k = v["color_strength"] * hm
        ratio = float(np.clip(Y_target / retouch.to_lin(np.median(L[sel])), 0.05, 3.0))
        L_new = retouch.scale_albedo(L, ratio)
        a_new, b_new = pigment(L_new, target[1:], target[0])
        L, a, b = L + (L_new - L) * k, a + (a_new - a) * k, b + (b_new - b) * k

    g = v["grey_intensity"]
    if g:
        chroma = np.hypot(a, b)
        rel_sat = chroma / (L + 10)
        pig = sel & (rel_sat > 0.18)
        if np.median(L[sel]) < 0.55 * skin_L:  # dark-haired: dark low-chroma strands are pigment, not grey
            pig |= sel & (L < 0.45 * skin_L)
        if g < 0:
            # smoothed statistics (dark areas carry codec-quantised chroma); too-dark pixels can't be judged grey
            sig = 0.01 * iod
            L_s = ops.gauss(L, sig)
            rs_s = ops.gauss(chroma, sig) / (L_s + 10)
            light = ops.smoothstep(L_s, 0.3 * skin_L, 0.55 * skin_L)
            greyness = (1 - ops.smoothstep(rs_s, 0.10, 0.18)) * light * hm
            grey_sel = sel & (greyness > 0.5)
            if grey_sel.sum() >= 50:
                if pig.sum() > 0.25 * sel.sum():
                    ref_L = float(np.median(L[pig]))
                    ref_ab = np.array([np.median(a[pig]), np.median(b[pig])])
                else:  # (nearly) fully grey: re-pigment toward the chosen colour
                    ref_L, ref_ab = L_target, target[1:] * (L_target / max(target[0], 1.0))
                ratio = float(np.clip(retouch.to_lin(ref_L) / retouch.to_lin(np.median(L[grey_sel])), 0.05, 1.0))
                w = -g * greyness
                L_new = retouch.scale_albedo(L, ratio)
                a_new, b_new = pigment(L_new, ref_ab, ref_L)
                L, a, b = L + (L_new - L) * w, a + (a_new - a) * w, b + (b_new - b) * w
        else:
            u, vv = retouch.face_uv(L.shape, ctx.lm[168] - [x0, y0], ctx.regions.ex, ctx.regions.ey, iod)
            patches = retouch.anchored_noise(u, vv, _seed(ctx), scale=0.4)
            temples = np.zeros_like(L)
            for idx in (127, 356, 234, 454):  # greying typically starts at the temples and sideburns
                d = np.linalg.norm(np.dstack([u, vv]) - np.array(_uv_of(ctx, idx, iod)), axis=2)
                temples = np.maximum(temples, np.exp(-d * d / (2 * 0.5 ** 2)))
            # at video resolution mixed grey/pigmented strands read as an ashy blend, not as discrete patches
            w = hm * np.clip(1.3 * g * (0.75 + 0.45 * temples) * (0.85 + 0.3 * (patches - 0.5)), 0, 1)
            # grey/white hair reflects roughly like skin under the same light
            ratio = float(np.clip(0.9 * retouch.to_lin(skin_L) / retouch.to_lin(np.median(L[sel])), 1.0, 16.0))
            L_new = retouch.scale_albedo(L, ratio)
            L, a, b = L + (L_new - L) * w, a * (1 - 0.9 * w), b * (1 - 0.85 * w)

    if v["shine"]:
        ridge = ops.tophat(L, 0.03 * iod) * hm
        L = L + (1.2 if v["shine"] > 0 else 0.8) * v["shine"] * ridge
    if v["texture"]:
        t = v["texture"]
        if t > 0:
            L = L + t * (L - ops.gauss(L, 0.004 * iod)) * 1.2 * hm
        else:
            sm = ops.guided_filter(L / 100.0, L / 100.0, max(int(0.01 * iod), 1), 1e-3) * 100.0
            L = L + (-t) * 0.8 * (sm - L) * hm
    ctx.commit(ops.lab2bgr(np.dstack([L, a, b])), hm, box, respect_protect=False)


features.register("hair.recolor", "available", "luminance-structure-preserving recolour on segmented hair",
                  models=("mediapipe_selfie_multiclass",))
features.register("hair.grey", "experimental", "grey detection by chroma/lightness; head-anchored silvering",
                  models=("mediapipe_selfie_multiclass",))
features.register("hair.finish", "available", "strand-ridge shine and fine-band texture", models=("mediapipe_selfie_multiclass",))

NODE = register_node(Node("hair", "hair", "appearance", apply, needs_segmentation=True, active=active))
