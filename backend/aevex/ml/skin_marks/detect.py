"""Object-level skin mark detection and heuristic classification (cosmetic, not medical).

Multi-scale blob search (LoG-like DoG) on Lab L within core face skin, then per-candidate descriptors
(radius, contrast against a surrounding ring, chroma shift, shading asymmetry for raised features,
local cluster density) and a transparent rule-based classification into mole / freckle / spot /
birthmark / wart (raised) / acne. These are cosmetic categories for editing defaults only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from aevex.ml.imaging import ops


@dataclass
class MarkCandidate:
    x: float
    y: float
    radius: float  # pixels
    kind: str
    confidence: float
    identity_defining: bool
    descriptor: dict = field(default_factory=dict)


def _ring_stats(L, a, b, cx, cy, r):
    h, w = L.shape
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inner = d2 <= r * r
    ring = (d2 > (1.6 * r) ** 2) & (d2 <= (2.6 * r) ** 2)
    if inner.sum() < 3 or ring.sum() < 8:
        return None
    ang = np.arctan2(yy - cy, xx - cx)[ring] if ring.any() else None
    return {
        "dL": float(L[inner].mean() - np.median(L[ring])),
        "da": float(a[inner].mean() - np.median(a[ring])),
        "db": float(b[inner].mean() - np.median(b[ring])),
        "ring_std": float(L[ring].std()),
        "inner_std": float(L[inner].std()),
        # raised features shade one side brighter than the other (dipole across the mark)
        "asym": float(np.abs(np.polyfit(np.cos(ang), L[ring], 1)[0]) if ang is not None and len(ang) > 8 else 0.0),
    }


def classify(desc: dict, r_rel: float, neighbours: int) -> tuple[str, float, bool]:
    """Rules are relative to the surrounding skin's own variation (ring_std), so textured or wrinkled
    skin does not turn into hundreds of 'marks'."""
    dL, da, db, asym, ring = desc["dL"], desc["da"], desc["db"], desc["asym"], max(desc["ring_std"], 0.8)
    contrast = abs(dL)
    stands_out = contrast > 3.0 * ring
    chroma = float(np.hypot(da, db))
    raised = asym > max(5.0, 2.5 * ring) and contrast < 12 and r_rel >= 0.015
    if da > 6 and da > 3 * ring and r_rel < 0.05 and dL > -10:
        return "acne", min(1.0, da / 12), False
    if r_rel >= 0.06 and chroma > 8 and chroma > 3 * ring and desc["inner_std"] < 6:
        return "birthmark", min(1.0, chroma / 15), True
    if raised:
        return "wart", min(1.0, asym / (4 * ring)), False
    if not stands_out:
        return "other", 0.0, False
    if dL < -10 and 0.01 <= r_rel <= 0.06:
        prominent = r_rel > 0.02 and dL < -14
        return "mole", min(1.0, -dL / 25), prominent
    if dL < -3 and r_rel < 0.025 and db > 0.5:
        return ("freckle" if neighbours >= 2 else "spot"), min(1.0, -dL / 10), False
    if dL < -3 and r_rel < 0.06:
        return "spot", min(1.0, -dL / 12), False
    return "other", 0.0, False


def detect_marks(bgr: np.ndarray, skin_mask: np.ndarray, iod: float, *, max_marks: int = 80) -> list[MarkCandidate]:
    """Detect marks in a face crop. ``skin_mask`` is 0..1 in crop coordinates."""
    img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * (100 / 255), lab[..., 1] - 128, lab[..., 2] - 128
    k = max(int(0.03 * iod), 2) * 2 + 1
    core = cv2.erode((skin_mask > 0.6).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    cands: list[tuple[float, float, float, float]] = []
    for r_rel in (0.012, 0.02, 0.035, 0.06, 0.09):
        sigma = max(r_rel * iod / 1.41, 0.7)
        resp = ops.gauss(L, sigma * 1.6) - ops.gauss(L, sigma)  # positive for dark blobs
        raised = ops.gauss(L, sigma) - ops.gauss(L, sigma * 1.6)  # positive for bright (raised) blobs
        for field_, thr in ((resp, 1.8), (raised, 2.5)):
            peaks = (field_ == cv2.dilate(field_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))) & (field_ > thr) & core
            ys, xs = np.nonzero(peaks)
            for y, x in zip(ys, xs):
                cands.append((float(x), float(y), r_rel * iod, float(field_[y, x])))
    # non-maximum suppression across scales
    cands.sort(key=lambda c: -c[3])
    kept: list[tuple[float, float, float, float]] = []
    for c in cands:
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > (0.8 * max(c[2], k[2])) ** 2 for k in kept):
            kept.append(c)
        if len(kept) >= max_marks * 3:
            break
    centres = np.array([[k[0], k[1]] for k in kept]) if kept else np.zeros((0, 2))
    out: list[MarkCandidate] = []
    for x, y, r, score in kept:
        desc = _ring_stats(L, a, b, x, y, r)
        if desc is None or desc["inner_std"] > 25:
            continue
        r_rel = r / iod
        neighbours = int((np.linalg.norm(centres - [x, y], axis=1) < 0.15 * iod).sum() - 1) if len(centres) else 0
        kind, conf, ident = classify(desc, r_rel, neighbours)
        if kind == "other" or (abs(desc["dL"]) < 2.5 and kind not in ("wart", "acne", "birthmark")):
            continue
        out.append(MarkCandidate(x, y, r, kind, round(conf * min(1.0, score / 4), 3), ident,
                                 {**{k: round(v, 2) for k, v in desc.items()}, "radius_rel": round(r_rel, 4), "neighbours": neighbours}))
    out.sort(key=lambda m: -m.confidence)
    return out[:max_marks]
