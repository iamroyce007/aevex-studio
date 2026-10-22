"""Under-eye rejuvenation.

Model of the infraorbital zone, per pixel, in Lab:
  L = base (illumination + volume, σ ≈ 0.10·IOD) + detail (creases, pores)
  darkness ΔL = L_ref(cheek) − base, chroma deviation Δab = |ab_low − ab_ref|
A *geometric shadow* darkens L with little chroma change; *pigment* (melanin/vascular) shifts chroma.
The pigment fraction f = Δab / (0.5·ΔL + 2) splits the correction:
  dark circles  → lift f·ΔL and move chroma toward the cheek reference
  shadow corr.  → lift (1−f)·ΔL only (keeps natural chroma)
  bags/puffiness→ flatten low-frequency relief in the bag band, then rebuild the whole zone's shading as
                  a membrane interpolated from the surrounding lid and cheek (removes the bulge highlight,
                  the shadow beneath and the lid–cheek crease; fine texture kept)
  hollows       → fill concavity shading in the tear trough (base below its smoothed surround)
  orbital rim   → same, gentler, in the lower contour band
  creases       → valley fill (morphological black-hat) weighted by Hessian elongation, so isotropic
                  pores are left alone; attenuated during smiles/squints to keep expression lines natural
  texture       → fine-band gain (−: soften crepey texture, +: restore)
The lash line and eye opening are excluded, so eyelid motion and lashes are untouched.
"""

from __future__ import annotations

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

KEYS = ("puffiness", "dark_circles", "shadow_correction", "hollows", "wrinkles", "fine_creases", "pigmentation",
        "texture", "crows_feet", "orbital_contour")


def bag_zone(ctx: FaceContext) -> np.ndarray:
    """Infraorbital zone from just below the lash line to the lid–cheek junction (full ROI resolution)."""
    r = ctx.regions
    z = np.maximum(r.band_below("R", 0.10, 0.90, ext_out=0.22, ext_in=0.06), r.band_below("L", 0.10, 0.90, ext_out=0.22, ext_in=0.06))
    z = r.soften(z, 0.03) * r.face_skin_soft
    return z if z.shape == r.roi_shape else cv2.resize(z, (r.roi_shape[1], r.roi_shape[0]), interpolation=cv2.INTER_LINEAR)


def remove_bags(L: np.ndarray, zone: np.ndarray, iod: float, amount: float) -> np.ndarray:
    """Replace the low-frequency shading inside ``zone`` (bulge highlight, shadow beneath, lid–cheek
    crease) with a smooth membrane interpolated from the surrounding lid and cheek, keeping all fine
    texture. Computed at a reduced scale (inter-ocular ≈ 110 px) for speed."""
    base = ops.gauss(L, 0.035 * iod)
    s = min(1.0, 110.0 / max(iod, 1.0))
    small = cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    zs = cv2.resize(zone, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    mask = (zs > 0.3).astype(np.uint8) * 255
    if not mask.any():
        return L
    fill = cv2.inpaint(small.astype(np.float32), mask, max(int(0.06 * iod * s), 3), cv2.INPAINT_NS)
    fill = ops.gauss(fill, 0.04 * iod * s)  # a membrane, not streaks
    fill = cv2.resize(fill, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC)
    return L + (fill - base) * amount * zone


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) != 0 for k in KEYS + ("reference_match",))


def apply(ctx: FaceContext, p: dict) -> None:
    s = {k: float(p.get(k, 0) or 0) / 100.0 for k in KEYS}
    rm = float(p.get("reference_match", 0) or 0) / 100.0
    if rm:  # historical match: remove as much as needed to match the selected age profile
        from aevex.ml.face_deaging.node import targets

        for k, amount in targets(ctx).get("under_eye", {}).items():
            s[k] = max(s[k], rm * amount)
    ue_full = ctx.mask("under_eye")
    cf_full = ctx.mask("crows_feet") if s["crows_feet"] else np.zeros_like(ue_full)
    oc_full = ctx.mask("orbital_contour") if s["orbital_contour"] else np.zeros_like(ue_full)
    zone_full = np.maximum.reduce([ue_full, cf_full, oc_full])
    box = ctx.crop_box(zone_full, 0.12)
    if box is None:
        return
    x0, y0, x1, y1 = box
    crop = lambda m: m[y0:y1, x0:x1]  # noqa: E731
    ue, cf, oc = crop(ue_full), crop(cf_full), crop(oc_full)
    bag, tt = crop(ctx.mask("under_eye_bag")), crop(ctx.mask("tear_trough"))
    # The lower lash line is a dark ridge too: keep it (and the lid margin) out of every correction.
    lash = ops.gauss(crop(ctx.regions.full("lash_line_lower")), 0.015 * ctx.iod)
    keep = 1.0 - np.clip(lash * 2.0, 0, 1)
    ue, cf, oc, bag, tt = ue * keep, cf * keep, oc * keep, bag * keep, tt * keep
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    ref = ctx.skin_ref

    base = ops.gauss(L, 0.10 * iod)
    detail = L - base
    a_low, b_low = ops.gauss(a, 0.06 * iod), ops.gauss(b, 0.06 * iod)
    dL = np.maximum(ref["L"] - base, 0)
    dab = np.sqrt((a_low - ref["a"]) ** 2 + (b_low - ref["b"]) ** 2)
    f_pig = np.clip(dab / (0.5 * dL + 2.0), 0, 1)

    if s["dark_circles"]:
        w = s["dark_circles"] * ue
        base = base + w * f_pig * dL
        a = a + w * f_pig * (ref["a"] - a_low)
        b = b + w * f_pig * (ref["b"] - b_low)
    if s["shadow_correction"]:
        base = base + s["shadow_correction"] * ue * (1 - f_pig) * dL
    flat = ops.gauss(base, 0.22 * iod)
    if s["puffiness"]:
        base = base + (flat - base) * (0.9 * s["puffiness"]) * bag
    if s["hollows"]:
        base = base + np.maximum(flat - base, 0) * s["hollows"] * tt
    if s["orbital_contour"]:
        flat2 = ops.gauss(base, 0.32 * iod)
        base = base + np.maximum(flat2 - base, 0) * s["orbital_contour"] * 0.8 * oc
    if s["pigmentation"]:
        # small pigment spots: mid-band dark deviations with a brown chroma shift
        mid = detail - (L - ops.gauss(L, 0.012 * iod))
        brown = ops.smoothstep((b - ops.gauss(b, 0.05 * iod)), 0.5, 4.0)
        spot = ops.smoothstep(-mid, 0.8, 4.0) * np.maximum(brown, 0.3)
        detail = detail - mid * spot * s["pigmentation"] * ue
        a = a - (a - ops.gauss(a, 0.05 * iod)) * spot * s["pigmentation"] * ue
        b = b - (b - ops.gauss(b, 0.05 * iod)) * spot * s["pigmentation"] * ue

    Lc = base + detail
    smile = max(ctx.blend_shape("cheekSquintLeft"), ctx.blend_shape("cheekSquintRight"),
                ctx.blend_shape("mouthSmileLeft"), ctx.blend_shape("mouthSmileRight"))
    expression_keep = 1.0 - 0.5 * float(np.clip(smile, 0, 1))
    if s["puffiness"]:  # bags: rebuild the zone's shading from its surroundings (texture kept)
        bz = bag_zone(ctx)[y0:y1, x0:x1] * keep
        Lc = remove_bags(Lc, bz, iod, min(1.0, s["puffiness"] * 1.1) * (0.6 + 0.4 * expression_keep))
        ue = np.maximum(ue, bz)
    lift = np.zeros_like(Lc)
    if s["fine_creases"] or s["crows_feet"]:
        r = 0.012 * iod
        _, el = ops.hessian_ridges(Lc, max(r * 0.6, 0.7))
        bh = ops.blackhat(Lc, r) * el
        lift += bh * (s["fine_creases"] * ue + 0.8 * s["crows_feet"] * cf)
    if s["wrinkles"] or s["crows_feet"]:
        r = 0.03 * iod
        _, el = ops.hessian_ridges(Lc, max(r * 0.5, 0.8))
        bh = ops.blackhat(Lc, r) * el
        lift += bh * (s["wrinkles"] * ue + s["crows_feet"] * cf)
    Lc = Lc + lift * expression_keep
    if lift.any():  # filled creases get texture cloned from the clean lid/cheek skin beside them
        Lc = retouch.texture_cover(Lc, L, iod, ops.smoothstep(lift * expression_keep, 1.0, 4.0),
                                   ctx.regions.ex, ctx.regions.ey)
    if s["texture"]:
        fine = Lc - ops.gauss(Lc, 0.006 * iod)
        Lc = Lc + s["texture"] * 0.8 * fine * ue

    edited = ops.lab2bgr(np.dstack([Lc, a, b]))
    ctx.commit(edited, np.maximum.reduce([ue, cf, oc]), box)


def tightening(ctx: FaceContext, p: dict) -> None:
    """Lower-eyelid tightening: lift the lid–cheek skin band slightly; the lid margin itself is pinned."""
    t = float(p.get("tightening", 0) or 0) / 100.0
    if not t:
        return
    from aevex.ml.face import mesh as M
    from aevex.ml.facial_firmness.node import visibility
    from aevex.ml.geometry_deformation.node import plan_for

    plan = plan_for(ctx)
    vis = visibility(ctx.lm)
    for side, lower in (("R", M.R_EYE_LOWER), ("L", M.L_EYE_LOWER)):
        lid = ctx.lm[lower[1:-1]]
        w = float(np.linalg.norm(ctx.lm[lower[0]] - ctx.lm[lower[-1]]))
        plan.add(lid + ctx.regions.ey * 0.3 * w, -ctx.regions.ey * 0.035 * ctx.iod * t * vis[side], 0.10 * ctx.iod)


features.register("under_eye.tone", "available", "pigment vs geometric-shadow separation in Lab")
features.register("under_eye.relief", "available", "low-frequency relief flattening (bags, hollows, rim)")
features.register("under_eye.creases", "available", "elongation-weighted valley fill; pores preserved")

NODE = register_node(Node("under_eye", "under_eye", "appearance", apply, active=active))
GEOMETRY_NODE = register_node(Node("under_eye_geometry", "under_eye", "geometry", tightening,
                                   active=lambda p: bool(float(p.get("tightening", 0) or 0))))
