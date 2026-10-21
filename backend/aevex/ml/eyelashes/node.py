"""Eyelash enhancement: lash-line darkness/definition (deterministic) and synthesized lash strands.

Strands are rooted at fixed parameters along the *tracked* lid contour, so they move with every blink,
squint and head turn. Direction follows the lid's outward normal, fans laterally toward the outer
corner, curls upward, and rotates downward as the lid closes (blink blendshape), so lashes never look
glued on. Lower lashes are shorter, sparser and point down/out. Lengths taper at the canthi.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.imaging import ops
from aevex.pipeline.graph import FaceContext, Node, register_node

LINE_KEYS = ("upper_darkness", "upper_definition", "lower_darkness")
STRAND_KEYS = ("upper_density", "upper_length", "upper_curl", "lower_density", "lower_length", "sparse_reconstruction")


def _lid(lm: np.ndarray, ids: list[int], n: int = 40) -> np.ndarray:
    pts = lm[ids]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], n)
    return np.column_stack([np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])])


def _seed(ctx: FaceContext, tag: str) -> int:
    return int(hashlib.sha256(f"{ctx.extras.get('project', '')}:{ctx.face.track}:{tag}".encode()).hexdigest()[:8], 16)


def occlusion_mask(ctx: FaceContext) -> np.ndarray:
    """1 where lash edits may apply: excludes the nose bridge/nostrils and a strongly foreshortened (far) eye."""
    lm = ctx.lm
    keep = np.ones(ctx.work.shape[:2], np.float32)
    bridge = np.zeros_like(keep)
    cv2.fillConvexPoly(bridge, cv2.convexHull(lm[[168, 6, 197, 195, 5, 4, 45, 275, 122, 351, 129, 358, 49, 279, 209, 429, 98, 327]].astype(np.int32)), 1.0)
    keep *= 1 - np.clip(ops.gauss(bridge, 0.02 * ctx.iod) * 1.5 + ctx.regions.full("nostrils"), 0, 1)
    widths = {"R": float(np.linalg.norm(lm[33] - lm[133])), "L": float(np.linalg.norm(lm[263] - lm[362]))}
    wmax = max(widths.values()) + 1e-6
    for side, ids in (("R", M.R_EYE), ("L", M.L_EYE)):
        if widths[side] / wmax < 0.6:
            far = np.zeros_like(keep)
            c = lm[ids].mean(0)
            cv2.circle(far, (int(c[0]), int(c[1])), int(1.1 * widths[side] + 0.25 * ctx.iod), 1.0, -1)
            keep *= 1 - far
    return keep


def _line(ctx: FaceContext, p: dict) -> None:
    up, lo = p["upper_darkness"] / 100, p["lower_darkness"] / 100
    df = p["upper_definition"] / 100
    if not (up or lo or df):
        return
    occ = occlusion_mask(ctx)
    mu, ml = ctx.mask("lash_line_upper") * occ, ctx.mask("lash_line_lower") * occ
    zone = np.maximum(mu, ml)
    box = ctx.crop_box(zone, 0.04)
    if box is None:
        return
    x0, y0, x1, y1 = box
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L = lab[..., 0]
    mu_c, ml_c = mu[y0:y1, x0:x1], ml[y0:y1, x0:x1]
    darkest = np.percentile(L[mu_c > 0.5], 10) if (mu_c > 0.5).sum() > 10 else L.min()
    local = ops.gauss(L, 0.03 * ctx.iod)
    lashiness = ops.smoothstep(local - L, 1.0, 8.0)  # existing dark lash pixels are darkened more
    target = np.minimum(L, darkest)
    L2 = L + (target - L) * (0.6 * up * mu_c * (0.4 + 0.6 * lashiness) + 0.5 * lo * ml_c * (0.4 + 0.6 * lashiness))
    if df:
        detail = L2 - ops.gauss(L2, 0.008 * ctx.iod)
        L2 = L2 + detail * df * 1.2 * mu_c
    lab[..., 0] = L2
    lab[..., 1:] *= 1 - 0.3 * (up * mu_c)[..., None]  # lashes are near-neutral
    ctx.commit(ops.lab2bgr(lab), zone[y0:y1, x0:x1], box)


def _strands(ctx: FaceContext, p: dict) -> None:
    if not any(p[k] for k in STRAND_KEYS):
        return
    lm = ctx.lm
    H, W = ctx.work.shape[:2]
    ss = 3
    layer = np.zeros((H * ss, W * ss), np.uint8) if H * W < 4_000_000 else None
    if layer is None:
        return
    lash_lab = None
    widths = {s_: float(np.linalg.norm(lm[a] - lm[b])) for s_, (a, b) in {"R": (33, 133), "L": (263, 362)}.items()}
    wmax = max(widths.values()) + 1e-6
    for side, blink_name in (("R", "eyeBlinkRight"), ("L", "eyeBlinkLeft")):
        upper = _lid(lm, M.R_EYE_UPPER if side == "R" else M.L_EYE_UPPER)  # outer → inner
        lower = _lid(lm, M.R_EYE_LOWER if side == "R" else M.L_EYE_LOWER)
        eye_w = float(np.linalg.norm(upper[0] - upper[-1])) + 1e-6
        foreshort = widths[side] / wmax  # < 1 for the far eye when the head is turned
        if foreshort < 0.75:
            continue  # turned / nose-occluded eye: lash line only, no strands
        centre = lm[M.R_EYE if side == "R" else M.L_EYE].mean(0)
        out_dir = -ctx.regions.ex if side == "R" else ctx.regions.ex
        up_dir = -ctx.regions.ey
        closure = float(np.clip(ctx.blend_shape(blink_name) * 1.2, 0, 1))
        for which, lid, density, length, sign in (
            ("upper", upper, p["upper_density"] + 0.6 * p["sparse_reconstruction"], p["upper_length"], 1.0),
            ("lower", lower, p["lower_density"], p["lower_length"], -1.0),
        ):
            if density <= 0 and length <= 0:
                continue
            if which == "lower" and foreshort < 0.85:
                continue  # lower lashes of a turned eye project onto the cheek/nose
            rng = np.random.default_rng(_seed(ctx, f"{side}{which}"))
            n = int((55 if which == "upper" else 22) * max(density, 25) / 100 * foreshort)
            s = np.sort(rng.uniform(0.06, 0.94, n))
            base_len = (0.16 if which == "upper" else 0.09) * eye_w * (0.6 + 0.8 * length / 100)
            curl = p["upper_curl"] / 100 if which == "upper" else 0.0
            for k, si in enumerate(s):
                idx = si * (len(lid) - 1)
                i0 = int(idx)
                f = idx - i0
                root = lid[i0] * (1 - f) + lid[min(i0 + 1, len(lid) - 1)] * f
                tan = lid[min(i0 + 1, len(lid) - 1)] - lid[max(i0 - 1, 0)]
                tan /= np.linalg.norm(tan) + 1e-9
                nrm = np.array([tan[1], -tan[0]])
                if (nrm @ (root - centre)) < 0:
                    nrm = -nrm
                # fan toward the outer corner (si → 0 is outer)
                fan = (0.5 - si) * 0.9
                d = nrm + out_dir * fan
                if which == "upper":
                    d = d + up_dir * (0.3 + 0.6 * curl)
                    d = d * (1 - closure) + (-up_dir + out_dir * 0.2) * closure  # closed lid: lashes point down/forward
                d /= np.linalg.norm(d) + 1e-9
                taper = np.sin(np.pi * si) ** 0.6
                Lk = base_len * taper * rng.uniform(0.75, 1.15)
                bend = (out_dir * 0.15 + up_dir * curl * 0.35 * sign) * Lk
                p1 = root + d * Lk * 0.5 + bend * 0.25
                p2 = root + d * Lk + bend
                poly = (np.array([root, p1, p2]) * ss * 4).round().astype(np.int32)
                width = max(int(round((0.008 if which == "upper" else 0.005) * eye_w * ss)), 1)
                col = int(rng.uniform(120, 210) if which == "upper" else rng.uniform(70, 140))
                cv2.polylines(layer, [poly[:2]], False, col, width + 1, cv2.LINE_AA, shift=2)
                cv2.polylines(layer, [poly[1:]], False, col, width, cv2.LINE_AA, shift=2)
        if lash_lab is None:
            m = ctx.mask("lash_line_upper") > 0.5
            lab_all = ops.bgr2lab(ctx.work)
            lash_lab = np.percentile(lab_all[m], 8, axis=0) if m.sum() > 10 else np.array([12.0, 2.0, 2.0])
            lash_lab[1:] *= 0.5
    alpha = cv2.resize(layer.astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    # occlusion: lashes only exist around their own eye, never over the nose bridge
    near = cv2.dilate(np.maximum(ctx.mask("eyes"), np.maximum(ctx.mask("lash_line_upper"), ctx.mask("lash_line_lower"))),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.18 * ctx.iod) * 2 + 1,) * 2))
    alpha *= np.clip(near, 0, 1) * occlusion_mask(ctx)
    if not alpha.any():
        return
    box = ops.bbox_of(alpha, 2)
    x0, y0, x1, y1 = box
    a = alpha[y0:y1, x0:x1]
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    lab = lab * (1 - a[..., None]) + lash_lab[None, None, :] * a[..., None]
    # lashes sit in front of the eye: do not respect skin protect masks here
    ctx.commit(ops.lab2bgr(lab), np.ones_like(a), box, respect_protect=False)


def apply(ctx: FaceContext, p: dict) -> None:
    _line(ctx, p)
    _strands(ctx, p)


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in LINE_KEYS + STRAND_KEYS)


features.register("eyelashes.lashline", "available", "lash-line darkening and definition along tracked lid contours")
features.register("eyelashes.strands", "experimental", "tapered lash strands rooted on the tracked lid; blink-aware direction")

NODE = register_node(Node("eyelashes", "eyelashes", "appearance", apply, active=active))
