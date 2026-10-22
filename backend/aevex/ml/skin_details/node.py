"""Acne, scars, pigmentation and pore editing with localized defect maps (never a global blur).

L (Lab) is split into fine (pores), mid (blemishes), low (undulation) and base (lighting) bands;
a/b chroma into spot-scale and tone-scale deviations. Each defect class has its own detector map:
  acne           red spot-scale chroma (a) peaks
  post-acne      dark mid/low spots with a reddish chroma shift
  dark spots     dark mid/low spots with a brown (b) shift, wrinkles excluded by Hessian elongation
  redness        diffuse low-frequency a excess over the person's median skin
  discoloration  low-frequency chroma unevenness
  ice-pick/boxcar small/medium isotropic pits (black-hat, low chroma)
  rolling scars  low-band undulation outside natural folds
  pores          fine-band isotropic dark dots
  uneven texture mid-band amplitude
  bumps          isotropic raised spots (top-hat)
Modes: remove (1.0), reduce (0.55), preserve (0 + protected from all other filters), enhance (−0.6),
reference_match (uses the reference profile's measured visibility when available, else 'reduce').
Texture preservation re-injects the original fine band so retouched skin keeps real pores.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, PROTECT_HOOKS, register_node

MODE_GAIN = {"remove": 1.0, "reduce": 0.55, "preserve": 0.0, "enhance": -0.6, "reference_match": 0.55}
GROUPS = {
    "acne_mode": ("acne",),
    "scars_mode": ("scars_ice_pick", "scars_boxcar", "scars_rolling"),
    "pigmentation_mode": ("post_acne_marks", "dark_spots", "redness", "discoloration"),
    "pores_mode": ("pores", "uneven_texture", "bumps"),
}


def _gains(p: dict, ref_targets: dict | None = None) -> dict[str, float]:
    g = {}
    rm = float(p.get("reference_match", 0) or 0) / 100.0
    for mode_key, keys in GROUPS.items():
        mode = p.get(mode_key, "reduce")
        for k in keys:
            amt = float(p.get(k, 0) or 0) / 100.0
            if mode == "reference_match" and ref_targets and k in ref_targets:
                # remove exactly what the age profile does not show (scaled by the Historical match slider)
                g[k] = float(ref_targets[k]) * (rm if rm > 0 else 1.0)
                continue
            g[k] = amt * MODE_GAIN.get(mode, 0.55)
    return g


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for keys in GROUPS.values() for k in keys) or any(
        p.get(m) in ("preserve", "reference_match") for m in GROUPS)


class Maps:
    """Defect likelihood maps for a skin crop (computed once, shared by correction and protect hooks)."""

    def __init__(self, lab: np.ndarray, iod: float, skin: np.ndarray, folds: np.ndarray):
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        # detectors only look at core skin: mask borders (nostril rims, lid corners, lips) are naturally red/dark
        skin = np.clip((skin - 0.6) / 0.4, 0, 1)
        self.sp, self.sb, self.sl = 0.006 * iod, 0.025 * iod, 0.10 * iod
        g_p, g_b, g_l = ops.gauss(L, self.sp * 2), ops.gauss(L, self.sb * 2), ops.gauss(L, self.sl)
        self.fine, self.mid, self.low, self.base = L - g_p, g_p - g_b, g_b - g_l, g_l
        a_s, b_s = ops.gauss(a, self.sp * 2), ops.gauss(b, self.sp * 2)
        a_l, b_l = ops.gauss(a, self.sl), ops.gauss(b, self.sl)
        self.a_mid, self.b_mid = a_s - a_l, b_s - b_l
        _, self.elong = ops.hessian_ridges(L, max(self.sb * 0.6, 0.8))
        iso = 1 - self.elong
        spot_dark = ops.smoothstep(-(self.mid + 0.5 * self.low), 1.2, 6.0) * iso
        self.acne = ops.smoothstep(ops.gauss(self.a_mid, self.sb * 0.7), 2.0, 6.0) * skin
        self.post_acne = spot_dark * ops.smoothstep(self.a_mid, 0.5, 4.0) * skin
        self.dark_spots = spot_dark * ops.smoothstep(self.b_mid - 0.3 * self.a_mid, -0.5, 2.5) * skin
        med_a = float(np.median(a[skin > 0.5])) if (skin > 0.5).sum() > 20 else float(a.mean())
        self.red_excess = np.maximum(ops.gauss(a, self.sb) - med_a, 0) * skin
        self.a_tone = ops.gauss(a, self.sb) - ops.gauss(a, self.sl * 2)
        self.b_tone = ops.gauss(b, self.sb) - ops.gauss(b, self.sl * 2)
        lowchroma = 1 - ops.smoothstep(np.abs(self.a_mid) + np.abs(self.b_mid), 2.0, 6.0)
        # pits must be clearly deeper than pores/wrinkle crossings (L units) to count as scars
        d_ice = ops.blackhat(L, 0.012 * iod)
        d_box = ops.blackhat(L, 0.03 * iod)
        _, elong_big = ops.hessian_ridges(L, max(0.015 * iod, 1.0))
        iso_big = (1 - elong_big) ** 2
        self.icepick_depth = d_ice * ops.smoothstep(d_ice, 2.5, 6.0) * iso * lowchroma * skin
        self.boxcar_depth = d_box * ops.smoothstep(d_box, 3.0, 7.0) * iso * iso_big * lowchroma * skin
        self.rolling = ops.smoothstep(np.abs(self.low), 0.8, 4.0) * (1 - folds) * skin
        _, el_f = ops.hessian_ridges(L, max(self.sp, 0.6))
        self.pores = ops.smoothstep(-self.fine, 0.4, 2.5) * (1 - el_f) * skin
        self.bump_height = ops.tophat(L, 0.02 * iod) * iso * skin


def _maps(ctx: FaceContext, box) -> Maps:
    key = ("skin_details_maps", box)
    if key not in ctx.extras:
        x0, y0, x1, y1 = box
        lab = ops.bgr2lab(ctx.orig[y0:y1, x0:x1])
        skin = ctx.mask("face_skin")[y0:y1, x0:x1]
        folds = np.maximum(ctx.mask("nasolabial"), ctx.mask("marionette"))[y0:y1, x0:x1]
        ctx.extras[key] = Maps(lab, ctx.iod, skin, folds)
    return ctx.extras[key]


def protect_hook(ctx: FaceContext) -> None:
    """Categories in 'preserve' mode are protected from every other skin filter."""
    p = ctx.params("skin_details")
    if not p:
        return
    preserve = [m for m in GROUPS if p.get(m) == "preserve"]
    if not preserve:
        return
    box = ctx.crop_box(ctx.mask("face_skin"), 0.05)
    if box is None:
        return
    m = _maps(ctx, box)
    x0, y0, x1, y1 = box
    prot = np.zeros((y1 - y0, x1 - x0), np.float32)
    if "acne_mode" in preserve:
        prot = np.maximum(prot, m.acne)
    if "pigmentation_mode" in preserve:
        prot = np.maximum.reduce([prot, m.post_acne, m.dark_spots])
    if "scars_mode" in preserve:
        prot = np.maximum(prot, np.clip(m.icepick_depth / 4 + m.boxcar_depth / 4, 0, 1))
    if "pores_mode" in preserve:
        prot = np.maximum(prot, m.pores)
    prot = ops.gauss(prot, 0.01 * ctx.iod)
    ctx.protect[y0:y1, x0:x1] = np.maximum(ctx.protect[y0:y1, x0:x1], np.clip(prot * 1.5, 0, 1))


def apply(ctx: FaceContext, p: dict) -> None:
    ref_targets = None
    if any(p.get(m) == "reference_match" for m in GROUPS):
        from aevex.ml.face_deaging.node import targets

        ref_targets = targets(ctx).get("skin_details")
    g = _gains(p, ref_targets)
    if not any(g.values()):
        return
    skin_full = ctx.mask("face_skin")
    box = ctx.crop_box(skin_full, 0.05)
    if box is None:
        return
    x0, y0, x1, y1 = box
    m = _maps(ctx, box)
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    fine, mid, low, base = m.fine.copy(), m.mid.copy(), m.low.copy(), m.base
    if g["acne"]:
        a -= g["acne"] * m.acne * m.a_mid
        mid -= g["acne"] * m.acne * mid
    for key, mp in (("post_acne_marks", m.post_acne), ("dark_spots", m.dark_spots)):
        if g[key]:
            mid -= g[key] * mp * mid
            low -= g[key] * mp * 0.6 * low
            a -= g[key] * mp * m.a_mid
            b -= g[key] * mp * m.b_mid
    if g["redness"]:
        a -= g["redness"] * 0.8 * m.red_excess
    if g["discoloration"]:
        a -= g["discoloration"] * m.a_tone * 0.8
        b -= g["discoloration"] * m.b_tone * 0.8
    if g["scars_rolling"]:
        low -= g["scars_rolling"] * 0.7 * m.rolling * low
    if g["uneven_texture"]:
        mid *= 1 - 0.5 * g["uneven_texture"]
    pores_fine = fine
    if g["pores"]:
        pores_fine = fine - g["pores"] * 0.7 * m.pores * np.minimum(fine, 0)
    L = base + low + mid + pores_fine
    if g["scars_ice_pick"]:
        L += g["scars_ice_pick"] * m.icepick_depth
    if g["scars_boxcar"]:
        L += g["scars_boxcar"] * m.boxcar_depth
    if g["bumps"]:
        L -= g["bumps"] * 0.9 * m.bump_height
    tp = float(p.get("texture_preservation", 80) or 0) / 100.0
    if tp:
        f_now = L - ops.gauss(L, m.sp * 2)
        L = L - f_now + (1 - tp) * f_now + tp * pores_fine
    # removed marks (spots, acne, pits, bumps, nicks) take texture from the clean skin around them; re-injecting
    # their own fine detail would keep a scar's shiny, pore-less surface and its rim
    marks = [g["acne"] * m.acne, g["post_acne_marks"] * m.post_acne, g["dark_spots"] * m.dark_spots,
             g["scars_ice_pick"] * ops.smoothstep(m.icepick_depth, 1.0, 4.0),
             g["scars_boxcar"] * ops.smoothstep(m.boxcar_depth, 1.0, 4.0),
             g["bumps"] * ops.smoothstep(m.bump_height, 1.0, 4.0)]
    removed = ops.smoothstep(np.maximum.reduce(marks), 0.25, 0.6)  # clear marks only, not every reddish pixel
    if removed.any():
        L0 = m.base + m.low + m.mid + m.fine
        L = retouch.texture_cover(L, L0, ctx.iod, removed, ctx.regions.ex, ctx.regions.ey)
    edited = ops.lab2bgr(np.dstack([L, a, b]))
    ctx.commit(edited, skin_full[y0:y1, x0:x1], box)


for fid, note in (("skin_details.acne", "red spot-scale chroma map; texture-preserving correction"),
                  ("skin_details.scars", "isotropic pit fill (ice-pick/boxcar) and low-band undulation (rolling)"),
                  ("skin_details.pigmentation", "spot and tone chroma maps"),
                  ("skin_details.texture", "pores, uneven texture, bumps with fine-band re-injection")):
    features.register(fid, "available", note)

PROTECT_HOOKS.append(protect_hook)
NODE = register_node(Node("skin_details", "skin_details", "appearance", apply, needs_segmentation=True, active=active))
