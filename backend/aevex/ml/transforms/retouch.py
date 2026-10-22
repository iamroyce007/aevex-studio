"""Shared retouching operators on Lab lightness, with every scale given relative to inter-ocular distance.

Band split (same convention as the skin-details engine):
  fine = L − G(2·0.006·IOD)     pores, strands, micro texture
  mid  = G(2·0.006) − G(0.05)   blemishes, fine/medium wrinkles, uneven texture
  low  = G(0.05) − G(0.10)      folds, undulation, soft shading
  base = G(0.10·IOD)            illumination and facial volume
Smoothing attenuates mid/low only away from structural edges (nose sides, jaw contour), so the
face keeps its shape; the fine band is re-injected so retouched skin keeps real pores. Removed marks
(lines, scars, spots) are covered with texture cloned from the person's clean skin nearby (texture_cover).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from aevex.ml.imaging import ops

SP, SB, SL = 0.006, 0.025, 0.10


@dataclass
class Bands:
    fine: np.ndarray
    mid: np.ndarray
    low: np.ndarray
    base: np.ndarray

    def join(self) -> np.ndarray:
        return self.base + self.low + self.mid + self.fine


def split(L: np.ndarray, iod: float) -> Bands:
    g_p, g_b, g_l = ops.gauss(L, 2 * SP * iod), ops.gauss(L, 2 * SB * iod), ops.gauss(L, SL * iod)
    return Bands(L - g_p, g_p - g_b, g_b - g_l, g_l)


def structural_edges(L: np.ndarray, iod: float) -> np.ndarray:
    """1 on shape-defining edges (lightness change > ~12 L units across 0.05·IOD), 0 on flat skin."""
    g = ops.gauss(L, SB * iod)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return ops.smoothstep(np.sqrt(gx * gx + gy * gy) * 0.05 * iod, 5.0, 12.0)


def highlights(L: np.ndarray, a: np.ndarray, b: np.ndarray, iod: float, ref_L: float) -> np.ndarray:
    """Natural specular highlights: brighter than the surrounding skin and near-neutral in chroma."""
    raised = L - ops.gauss(L, SL * iod)
    neutral = 1 - ops.smoothstep(np.hypot(a - ops.gauss(a, SB * iod), b - ops.gauss(b, SB * iod)), 2.0, 6.0)
    return ops.smoothstep(raised, 1.5, 6.0) * ops.smoothstep(L - ref_L, -2.0, 8.0) * neutral


def crease_depth(L: np.ndarray, iod: float, r_rel: float) -> np.ndarray:
    """Depth (L units) of elongated dark valleys of half-width ≈ r_rel·IOD; isotropic pores score ≈ 0."""
    r = r_rel * iod
    _, el = ops.hessian_ridges(L, max(r * 0.5, 0.7))
    # real furrows are curved and cross each other (elongation ~0.3-0.6); only near-isotropic pits stay out
    return ops.blackhat(L, r) * ops.smoothstep(el, 0.12, 0.5)


def deep_crease_fill(L: np.ndarray, iod: float, scales=(0.012, 0.03, 0.06, 0.09)) -> np.ndarray:
    """Valley fill across fine→deep furrow widths, combined by maximum (overlapping scales never overfill)."""
    return np.maximum.reduce([crease_depth(L, iod, r) for r in scales])


def ridge_height(L: np.ndarray, iod: float, r_rel: float) -> np.ndarray:
    """Height of elongated bright ridges (the lit edge that accompanies a wrinkle)."""
    r = r_rel * iod
    _, el = ops.hessian_ridges(-L, max(r * 0.5, 0.7))
    return ops.tophat(L, r) * el


def fold_depth(L: np.ndarray, iod: float, core_rel: float = 0.035, flat_rel: float = 0.16) -> np.ndarray:
    """Shading deficit of a broad fold relative to its smoothed surroundings (≥ 0)."""
    return np.maximum(ops.gauss(L, flat_rel * iod) - ops.gauss(L, core_rel * iod), 0)


def smooth(L: np.ndarray, iod: float, amount: float, *, keep: np.ndarray | float = 0.0, pores: float = 0.7,
           enhance: float = 0.0, edges: np.ndarray | None = None) -> np.ndarray:
    """Edge-aware, texture-preserving smoothing.

    amount  0..1 mid/low-band attenuation (blemish/undulation scale)
    keep    per-pixel 0..1 exemption (e.g. highlights to preserve)
    pores   0..1 share of the original fine band kept under smoothing
    enhance 0..1 extra fine-band gain (texture enhancement)
    """
    bd = split(L, iod)
    e = structural_edges(L, iod) if edges is None else edges
    w = amount * (1 - e) * (1 - keep)
    bd.mid = bd.mid * (1 - 0.85 * w)
    bd.low = bd.low * (1 - 0.4 * w)
    bd.fine = bd.fine * (1 - 0.6 * w * (1 - pores)) * (1 + 0.8 * enhance)
    return bd.join()


def reinject_fine(L_new: np.ndarray, L_orig: np.ndarray, iod: float, share: float | np.ndarray) -> np.ndarray:
    """Replace ``share`` (scalar or per pixel) of the edited fine band by the original one (keeps real
    pores after fills)."""
    if np.isscalar(share) and share <= 0:
        return L_new
    s = 2 * SP * iod
    f_new, f_orig = L_new - ops.gauss(L_new, s), L_orig - ops.gauss(L_orig, s)
    return L_new + share * (f_orig - f_new)


TEXTURE_S = 0.018  # IOD: the texture layer (pores, grain, micro relief) that covering copies


def texture_cover(L_new: np.ndarray, L_orig: np.ndarray, iod: float, defect: np.ndarray, ex: np.ndarray,
                  ey: np.ndarray, amount: float = 1.0, exclude: np.ndarray | None = None) -> np.ndarray:
    """Cover removed marks (lines, wrinkles, scars, nicks, spots) with this person's own skin texture.

    Healing-brush principle: the corrected shading of ``L_new`` stays; inside ``defect`` (0..1) its
    texture layer is replaced by texture cloned from clean skin nearby. Sixteen candidate offsets (two
    rings, 0.05 and 0.10 IOD, in face-local axes so the clone moves with the face) are blended per pixel
    by how clean the source is, with a fixed priority so one source dominates instead of averaging into
    blur. The clone is contrast-matched to the clean skin around the mark.
    """
    d = np.clip(defect, 0, 1).astype(np.float32)
    if exclude is not None:  # never cover jewellery, never clone it onto skin
        d = d * (1 - np.clip(exclude, 0, 1))
    if amount <= 0 or not (d > 0.05).any():
        return L_new
    t = TEXTURE_S * iod
    tex_orig = (L_orig - ops.gauss(L_orig, t)).astype(np.float32)
    clean = 1.0 - np.clip(ops.gauss(d, 0.01 * iod) * 1.5, 0, 1)
    if exclude is not None:
        clean = clean * (1 - np.clip(ops.gauss(exclude.astype(np.float32), 0.01 * iod) * 2, 0, 1))
    h, w = d.shape
    acc = np.zeros_like(tex_orig)
    wsum = np.full_like(tex_orig, 1e-6)
    k = 0
    for ring in (0.05, 0.10):
        for i in range(8):
            ang = (i + 0.5 * (ring > 0.06)) * np.pi / 4
            off = ring * iod * (np.cos(ang) * np.asarray(ex, np.float32) + np.sin(ang) * np.asarray(ey, np.float32))
            mat = np.float32([[1, 0, off[0]], [0, 1, off[1]]])  # dst(x) = src(x + off)
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            tk = cv2.warpAffine(tex_orig, mat, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT)
            ck = cv2.warpAffine(clean, mat, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT)
            c2 = ck * ck
            wk = c2 * c2 * c2 * (0.3 ** k)
            acc += wk * tk
            wsum += wk
            k += 1
    src = acc / wsum
    win = 0.08 * iod  # contrast of the surrounding clean texture vs the clone
    # where little clean skin is nearby, fall back toward the original texture's own contrast
    target = np.sqrt((ops.gauss(tex_orig ** 2 * clean, win) + 0.1 * ops.gauss(tex_orig ** 2, win)) / (ops.gauss(clean, win) + 0.1))
    have = np.sqrt(ops.gauss(src ** 2, win)) + 1e-3
    src = src * np.clip(target / have, 0.6, 2.5)
    cover = np.clip(ops.gauss(d, 0.006 * iod) * amount, 0, 1)
    tex_new = L_new - ops.gauss(L_new, t)
    return L_new + cover * (src - tex_new)


def to_lin(L: np.ndarray | float) -> np.ndarray:
    """Lab lightness → relative luminance Y (cube law; the toe below L≈8 is ignored)."""
    return ((np.maximum(L, 0) + 16) / 116) ** 3


def from_lin(Y: np.ndarray | float) -> np.ndarray:
    return 116 * np.cbrt(np.clip(Y, 0, 1)) - 16


def scale_albedo(L: np.ndarray, ratio: np.ndarray | float) -> np.ndarray:
    """Multiply surface reflectance by ``ratio`` under unchanged lighting: shading, rim light and strand
    texture scale with it. Already-bright pixels are not pushed past ~L 97."""
    Y = to_lin(L)
    return from_lin(np.minimum(Y * ratio, np.maximum(Y, 0.92)))


def scene_luminance(target_L: float, ref_L: float, nominal_ref_L: float) -> float:
    """Luminance a target colour (specified for a well-exposed shot) should have in this scene, using a
    reference surface (skin, sclera) whose nominal lightness is ``nominal_ref_L``."""
    return float(to_lin(target_L) * to_lin(ref_L) / to_lin(nominal_ref_L))


def hex_to_lab(color: str) -> np.ndarray:
    c = (color or "#000000").lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = (int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return ops.bgr2lab(np.array([[[b, g, r]]], np.float32))[0, 0]


def face_uv(shape: tuple[int, int], origin: np.ndarray, ex: np.ndarray, ey: np.ndarray, iod: float) -> tuple[np.ndarray, np.ndarray]:
    """Face-anchored coordinates (units of IOD) so procedural patterns move with the head, not the frame."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    dx, dy = xx - origin[0], yy - origin[1]
    return (dx * ex[0] + dy * ex[1]) / iod, (dx * ey[0] + dy * ey[1]) / iod


def anchored_noise(u: np.ndarray, v: np.ndarray, seed: int, scale: float = 0.12, octaves: int = 2) -> np.ndarray:
    """Smooth deterministic 0..1 value noise over face-local coordinates (cell size ``scale`` IOD)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(u.shape, np.float32)
    total = 0.0
    for o in range(octaves):
        table = rng.random((256, 256), dtype=np.float32)
        cell = scale / (2.0 ** o)
        gu, gv = u / cell, v / cell
        i0, j0 = np.floor(gu).astype(np.int64), np.floor(gv).astype(np.int64)
        fu, fv = gu - i0, gv - j0
        su, sv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
        t = lambda di, dj: table[(i0 + di) % 256, (j0 + dj) % 256]  # noqa: E731
        n = (t(0, 0) * (1 - su) + t(1, 0) * su) * (1 - sv) + (t(0, 1) * (1 - su) + t(1, 1) * su) * sv
        amp = 0.5 ** o
        acc += amp * n
        total += amp
    return ops.smoothstep(acc / total, 0.25, 0.75)

