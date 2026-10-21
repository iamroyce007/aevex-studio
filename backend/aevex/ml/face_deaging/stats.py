"""Lighting-relative micro-detail measurements of one face image (no identity information).

Every quantity is divided by the local illumination (base lightness), so values from footage shot
decades apart under different lighting are comparable. Used to summarise an age profile and to
derive per-frame 'Historical match' targets for the deterministic micro-detail modules.
"""

from __future__ import annotations

import numpy as np

from aevex.ml.face.regions import FaceRegions
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch

KEYS = ("forehead_lines", "crows_feet", "under_eye_lines", "under_eye_dark", "nasolabial", "pores", "texture", "spots",
        "redness", "brow_contrast", "brow_density")


def _mean(x: np.ndarray, m: np.ndarray, thr: float = 0.5) -> float | None:
    sel = m > thr
    return float(x[sel].mean()) if sel.sum() >= 30 else None


def micro_stats(img: np.ndarray, lm_px: np.ndarray, seg=None) -> dict[str, float]:
    """Measurements for the face ``lm_px`` in ``img`` (uint8/uint16 BGR). Missing regions are omitted."""
    from aevex.ml.skin_details.node import Maps

    reg = FaceRegions(img.shape, lm_px, seg)
    reg.attach_image(img)
    x0, y0, x1, y1 = reg.roi
    lab = ops.bgr2lab(ops.to_float(img[y0:y1, x0:x1]))
    L, a = lab[..., 0], lab[..., 1]
    iod = reg.iod_full
    norm = ops.gauss(L, retouch.SL * iod) + 5
    lines = (retouch.crease_depth(L, iod, 0.012) + retouch.crease_depth(L, iod, 0.03)) / norm
    bd = retouch.split(L, iod)
    m = {n: reg.full(n) for n in ("forehead", "crows_feet", "under_eye", "nasolabial", "cheeks", "brows", "face_skin")}
    out: dict[str, float | None] = {
        "forehead_lines": _mean(lines, m["forehead"]),
        "crows_feet": _mean(lines, m["crows_feet"]),
        "under_eye_lines": _mean(lines, m["under_eye"]),
        "nasolabial": _mean(retouch.fold_depth(L, iod, 0.04, 0.18) / norm, m["nasolabial"]),
        "pores": _mean(np.abs(bd.fine) / norm, m["cheeks"]),
        "texture": _mean(np.abs(bd.mid) / norm, m["cheeks"]),
    }
    cheek_L = ops.masked_median(L, m["cheeks"])
    ue_L = ops.masked_median(ops.gauss(L, 0.05 * iod), m["under_eye"])
    if cheek_L and ue_L is not None:
        out["under_eye_dark"] = max(cheek_L - ue_L, 0.0) / (cheek_L + 5)
    skin = m["face_skin"]
    if (skin > 0.5).sum() >= 100:
        folds = np.maximum(reg.full("nasolabial"), reg.full("marionette"))
        mp = Maps(lab, iod, skin, folds)
        out["spots"] = _mean(mp.dark_spots + mp.post_acne, skin)
        out["redness"] = _mean(mp.red_excess / 10.0, skin)
    brow = m["brows"]
    brow_L = ops.masked_median(L, brow, 0.6)
    if brow_L is not None and cheek_L:
        out["brow_contrast"] = max(cheek_L - brow_L, 0.0) / (cheek_L + 5)
        sel = brow > 0.6
        out["brow_density"] = float((L[sel] < 0.8 * cheek_L).mean())
    return {k: round(v, 5) for k, v in out.items() if v is not None}


def match_amounts(profile: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    """How much of each current detail must be removed to match the profile (0 = already matches or the
    profile shows more of it; the reference is never used to add detail)."""
    out = {}
    for k in KEYS:
        if k in profile and k in current and current[k] > 1e-6:
            out[k] = float(np.clip(1.0 - profile[k] / current[k], 0.0, 1.0))
    return out
