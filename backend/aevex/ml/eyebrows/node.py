"""Eyebrow thickening, density, sparse filling, tail reconstruction, colour, grey recolouring and shape.

Each brow gets a brow-local frame from its tracked upper/lower contours: u ∈ [0, 1] from the medial
head to the lateral tail along the centreline, v ∈ [-1, 1] across the brow (−1 lower edge, +1 upper).
Synthesized strands are generated deterministically in (u, v) and mapped through the current frame's
brow, so they move with expressions instead of being a static overlay. Growth direction follows
natural brow anatomy: near-vertical at the head, lateral and converging toward the centreline along
the body, flat in the tail. Existing strands are preserved (new hairs fill gaps).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.imaging import ops
from aevex.pipeline.graph import FaceContext, Node, register_node

SAMPLES = 48
SHAPE_KEYS = ("arch", "lift", "symmetry")
APPEAR_KEYS = ("thickness", "density", "sparse_fill", "tail_reconstruction", "color_strength", "grey_recolor", "length")


@dataclass
class BrowFrame:
    side: str
    c: np.ndarray  # (S, 2) centreline, head → tail, ROI pixels
    n: np.ndarray  # (S, 2) unit normal pointing up (toward forehead)
    t: np.ndarray  # (S, 2) unit tangent head → tail
    h: np.ndarray  # (S,) half thickness
    length: float

    def to_img(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Map brow-local (u, v) to ROI pixels; u > 1 extrapolates the tail (tapering)."""
        u = np.asarray(u, np.float64)
        v = np.asarray(v, np.float64)
        uc = np.clip(u, 0, 1) * (SAMPLES - 1)
        i0 = np.clip(np.floor(uc).astype(int), 0, SAMPLES - 2)
        f = (uc - i0)[..., None]
        c = self.c[i0] * (1 - f) + self.c[i0 + 1] * f
        n = self.n[i0] * (1 - f) + self.n[i0 + 1] * f
        h = self.h[i0] * (1 - f[..., 0]) + self.h[i0 + 1] * f[..., 0]
        ext = np.maximum(u - 1.0, 0)[..., None]
        c = c + self.t[-1] * ext * self.length - self.n[-1] * (ext ** 2) * self.length * 0.6  # tail curves down
        h = h * np.where(u > 1, np.maximum(1 - (u - 1) * 2.5, 0.25), 1.0)
        return c + n * (v * h)[..., None]


def brow_frame(lm: np.ndarray, side: str, ey: np.ndarray) -> BrowFrame:
    up = lm[M.R_BROW_UPPER if side == "R" else M.L_BROW_UPPER][::-1]  # head → tail
    lo = lm[M.R_BROW_LOWER if side == "R" else M.L_BROW_LOWER][::-1]
    c5, h5 = (up + lo) / 2, np.linalg.norm(up - lo, axis=1) / 2
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c5, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], SAMPLES)
    c = np.column_stack([np.interp(s, seg, c5[:, 0]), np.interp(s, seg, c5[:, 1])])
    h = np.interp(s, seg, h5)
    c = cv2.GaussianBlur(c.reshape(-1, 1, 2).astype(np.float32), (1, 7), 0).reshape(-1, 2).astype(np.float64)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.column_stack([t[:, 1], -t[:, 0]])
    flip = (n @ -ey) < 0
    n[flip] *= -1
    return BrowFrame(side, c, n, t, np.maximum(h, 1.0), float(seg[-1]))


def _hair_likelihood(lab: np.ndarray, bf: BrowFrame, iod: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Brow-hair likelihood map (ROI), forehead skin L reference, and the measured density profile D(u)."""
    us = np.linspace(0, 1, SAMPLES)
    above = bf.to_img(us, np.full(SAMPLES, 2.6))
    L = lab[..., 0]
    hh, ww = L.shape
    ax = np.clip(above[:, 0].astype(int), 0, ww - 1)
    ay = np.clip(above[:, 1].astype(int), 0, hh - 1)
    l_ref = float(np.median(L[ay, ax]))
    dark = ops.smoothstep(l_ref - L, 4.0, 16.0)
    vs = np.linspace(-1, 1, 9)
    U, V = np.meshgrid(us, vs)
    pts = bf.to_img(U, V)
    samp = cv2.remap(dark.astype(np.float32), pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    return dark, l_ref, samp.mean(axis=0)


def _seed(ctx: FaceContext, side: str) -> int:
    key = f"{ctx.extras.get('project', '')}:{ctx.face.track}:{side}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _strands(seed: int, p: dict, density_profile: np.ndarray, hl: float) -> list[np.ndarray]:
    """Strands as arrays of (u, v) points; deterministic for a given seed and parameters."""
    rng = np.random.default_rng(seed)
    dens, fill = p["density"] / 100, p["sparse_fill"] / 100
    thick, tail = p["thickness"] / 100, p["tail_reconstruction"] / 100
    length_ext = max(float(p["length"]), 0) / 100
    n_main = int(70 * dens + 40 * thick)
    n_fill = int(90 * fill)
    n_tail = int(25 * max(tail, length_ext))
    vr = 1.0 + 0.45 * thick
    us = np.linspace(0, 1, SAMPLES)
    gap = np.clip(1 - density_profile, 0.02, 1) ** 2
    gap /= gap.sum()
    # real brow heads carry fewer, finer upright hairs: undersample u < 0.18
    roots = [(u, rng.uniform(-vr, vr)) for u in rng.uniform(0.02, 0.98, n_main) if u >= 0.18 or rng.random() < 0.45]
    roots += [(rng.choice(us, p=gap) + rng.normal(0, 0.01), rng.uniform(-0.9, 0.9)) for _ in range(n_fill)]
    roots += [(rng.uniform(0.85, 1.0 + 0.25 * max(tail, length_ext)), rng.uniform(-0.6, 0.6)) for _ in range(n_tail)]
    strands = []
    for u0, v0 in roots:
        if u0 < 0.18:
            ang = np.deg2rad(rng.normal(72, 10))
        elif u0 < 0.75:
            ang = np.deg2rad(rng.normal(28 if v0 < 0 else -8, 9))
        else:
            ang = np.deg2rad(rng.normal(6, 6))
        head = u0 < 0.18
        length = rng.uniform(0.25, 0.5) if head else rng.uniform(0.55, 1.05)  # in brow thicknesses (2h)
        bend = rng.normal(-0.25, 0.15)  # curls toward the tail / down
        pts = []
        u, v, a = u0, v0, ang
        for k in range(5):
            pts.append((u, float(np.clip(v, -vr * 1.05, vr * 1.05))))  # stay inside the brow envelope
            step = length / 4
            u += step * 2.0 * hl * np.cos(a)  # step is in brow thicknesses (2h); u is in brow lengths
            v += step * 2.0 * np.sin(a)  # v is in half-thicknesses
            a += bend * 0.25
        strands.append(np.array(pts))
    return strands


def _appearance(ctx: FaceContext, p: dict, side: str, bf: BrowFrame, lab: np.ndarray) -> None:
    iod = ctx.iod
    dark, l_ref, profile = _hair_likelihood(lab, bf, iod)
    brow_zone = ctx.mask("brow_r" if side == "R" else "brow_l")
    zone = cv2.dilate(brow_zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.08 * iod) * 2 + 1,) * 2))
    hair = dark * ops.gauss(zone, 0.02 * iod)
    hair_px = hair > 0.5
    hair_lab = np.median(lab[hair_px], axis=0) if hair_px.sum() > 20 else np.array([max(l_ref - 25, 10), 4.0, 8.0])
    target = hair_lab.copy()
    if p["color_strength"]:
        bgr = np.array([[[int(p["color"][5:7], 16), int(p["color"][3:5], 16), int(p["color"][1:3], 16)]]], np.uint8)
        tgt = ops.bgr2lab(bgr.astype(np.float32) / 255.0)[0, 0]
        target = hair_lab + (tgt - hair_lab) * (p["color_strength"] / 100)
    edited_lab = lab.copy()
    if p["color_strength"] or p["grey_recolor"]:
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        grey = hair * ops.smoothstep(lab[..., 0] - hair_lab[0], 4, 14) * (1 - ops.smoothstep(chroma, 6, 14))
        recolor = hair * (p["color_strength"] / 100)
        for c in (1, 2):
            edited_lab[..., c] += (target[c] - lab[..., c]) * np.clip(recolor + grey * p["grey_recolor"] / 100, 0, 1)
        shift = (target[0] - hair_lab[0]) * recolor + (hair_lab[0] - lab[..., 0]) * grey * (p["grey_recolor"] / 100) * 0.85
        edited_lab[..., 0] += shift
    if float(p["length"]) < 0:  # shorten: remove hair in the tail
        cut = 1.0 + float(p["length"]) / 100 * 0.35
        us = np.linspace(cut, 1.1, 12)
        tail_mask = np.zeros(hair.shape, np.uint8)
        for u in us:
            q = bf.to_img(np.array([u, u]), np.array([-1.4, 1.4]))
            cv2.line(tail_mask, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), 255,
                     max(int(bf.length * 0.03), 2))
        tail_mask = ((tail_mask > 0) & (hair > 0.2)).astype(np.uint8) * 255
        if tail_mask.any():
            for c in range(3):
                edited_lab[..., c] = cv2.inpaint(edited_lab[..., c].astype(np.float32), tail_mask, max(iod * 0.02, 2), cv2.INPAINT_TELEA)
    strands = _strands(_seed(ctx, side), p, profile, float(bf.h.mean() / max(bf.length, 1.0)))
    if strands:
        pts_uv = [bf.to_img(s[:, 0], s[:, 1]) for s in strands]
        allp = np.vstack(pts_uv)
        x0, y0 = np.floor(allp.min(0) - 4).astype(int)
        x1, y1 = np.ceil(allp.max(0) + 4).astype(int)
        H, W = lab.shape[:2]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 > x0 + 2 and y1 > y0 + 2:
            ss = 3
            alpha8 = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
            rng = np.random.default_rng(_seed(ctx, side) + 1)
            width = max(int(round(0.0045 * iod * ss)), 1)
            for q in pts_uv:
                poly = np.round((q - [x0, y0]) * ss * 4).astype(np.int32)
                cv2.polylines(alpha8, [poly], False, int(rng.uniform(140, 240)), width, cv2.LINE_AA, shift=2)
            alpha = cv2.resize(alpha8.astype(np.float32) / 255.0, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            sharp = cv2.Laplacian(lab[y0:y1, x0:x1, 0], cv2.CV_32F).var()
            if sharp < 20:  # match soft focus
                alpha = ops.gauss(alpha, 0.7)
            keep = 1 - (p["strand_preservation"] / 100) * hair[y0:y1, x0:x1]
            a = np.clip(alpha * keep, 0, 1)[..., None]
            jitter = (np.random.default_rng(7).normal(0, 2.5, a.shape[:2]))[..., None] * np.array([1, 0, 0])
            strand_col = target[None, None, :] + jitter
            edited_lab[y0:y1, x0:x1] = edited_lab[y0:y1, x0:x1] * (1 - a) + strand_col * a
    region = ops.gauss(np.clip(zone + (np.abs(edited_lab - lab).sum(axis=2) > 0.5), 0, 1).astype(np.float32), 0.01 * iod)
    ctx.commit(ops.lab2bgr(edited_lab), region)


def _side_params(ctx: FaceContext, side: str) -> dict:
    return ctx.params("eyebrows", "left" if side == "L" else "right") or {}


def _historical_match(ctx: FaceContext, sp: dict) -> dict:
    """Raise density/colour toward the age profile's measured brow density and darkness."""
    rm = float(sp.get("reference_match", 0) or 0) / 100.0
    if not rm:
        return sp
    from aevex.ml.face_deaging.node import targets

    t = targets(ctx).get("eyebrows")
    if not t:
        return sp
    sp = dict(sp)
    fill = rm * min(100.0, 250.0 * t["density_gap"])
    sp["sparse_fill"] = max(float(sp.get("sparse_fill", 0) or 0), fill)
    sp["density"] = max(float(sp.get("density", 0) or 0), 0.6 * fill)
    sp["color_strength"] = max(float(sp.get("color_strength", 0) or 0), rm * min(100.0, 300.0 * t["contrast_gap"]))
    return sp


def apply(ctx: FaceContext, p: dict) -> None:
    lab = None
    for side in ("R", "L"):
        sp = _historical_match(ctx, _side_params(ctx, side))
        if not any(float(sp.get(k, 0) or 0) for k in APPEAR_KEYS):
            continue
        if lab is None:
            lab = ops.bgr2lab(ctx.work)
        _appearance(ctx, sp, side, brow_frame(ctx.lm, side, ctx.regions.ey), lab)
        lab = ops.bgr2lab(ctx.work)


def shape(ctx: FaceContext, p: dict) -> None:
    from aevex.ml.geometry_deformation.node import plan_for

    plan = plan_for(ctx)
    ey = ctx.regions.ey
    frames = {s: brow_frame(ctx.lm, s, ey) for s in ("R", "L")}
    origin = ctx.lm[M.MID_BROW]
    ex = ctx.regions.ex
    for side, bf in frames.items():
        sp = _side_params(ctx, side)
        us = np.linspace(0, 1, 9)
        pts = bf.to_img(us, np.zeros_like(us))
        idx = (us * (SAMPLES - 1)).astype(int)
        nrm = bf.n[idx]
        lift = float(sp.get("lift", 0) or 0) / 100 * 0.07 * ctx.iod
        arch = float(sp.get("arch", 0) or 0) / 100 * 0.05 * ctx.iod * np.exp(-((us - 0.65) / 0.22) ** 2)
        disp = nrm * (lift + arch)[:, None]
        sym = float(sp.get("symmetry", 0) or 0) / 100
        if sym:
            other = frames["L" if side == "R" else "R"]
            mine = (pts - origin) @ np.column_stack([ex, ey])
            theirs = (other.to_img(us, np.zeros_like(us)) - origin) @ np.column_stack([ex, ey])
            theirs[:, 0] *= -1  # mirror across the facial midline
            target = (mine + theirs) / 2
            delta_local = (target - mine) * sym
            disp = disp + delta_local[:, :1] * ex + delta_local[:, 1:] * ey
        plan.add(pts, disp, 0.10 * ctx.iod)


def _active_shape(p: dict) -> bool:
    return True  # per-side params are checked inside; the node is cheap when nothing moves


def _active_appearance(p: dict) -> bool:
    return True


features.register("eyebrows.density", "experimental",
                  "deterministic directional strand synthesis in brow-local coordinates; existing strands preserved")
features.register("eyebrows.color", "available", "Lab recolouring of measured brow hair; grey-strand recolouring")
features.register("eyebrows.shape", "available", "bounded deformation of the brow (lift, arch, symmetry); eyes pinned")

NODE = register_node(Node("eyebrows", "eyebrows", "appearance", apply, active=_active_appearance, sided=True))
SHAPE_NODE = register_node(Node("eyebrows_shape", "eyebrows", "geometry", shape, active=_active_shape, sided=True))
