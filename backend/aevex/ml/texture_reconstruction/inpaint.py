"""Texture-preserving local reconstruction (for marks, raised features and small defects).

The smooth component (colour, shading, the raised feature's own shadow/highlight) is reconstructed by
harmonic fill from the surrounding skin (OpenCV Telea inpainting per Lab channel); the fine skin
texture inside the region is then transplanted from the best neighbouring donor patch (lowest
feature-ness, still on skin), so the result is not a smooth blob.
"""

from __future__ import annotations

import cv2
import numpy as np

from aevex.ml.imaging import ops


def reconstruct(patch_bgr: np.ndarray, cx: float, cy: float, r: float, skin: np.ndarray | None = None) -> np.ndarray:
    """Return a version of ``patch_bgr`` (float32 0..1) with the disk (cx, cy, r) reconstructed."""
    h, w = patch_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), max(int(round(r * 1.35)), 1), 255, -1, cv2.LINE_AA)
    lab = ops.bgr2lab(patch_bgr)
    filled = np.dstack([cv2.inpaint(lab[..., c].astype(np.float32), mask, max(r, 2.0), cv2.INPAINT_TELEA) for c in range(3)])
    sigma_f = max(r * 0.25, 0.6)
    fine = lab[..., 0] - ops.gauss(lab[..., 0], sigma_f)
    # donor search: 8 directions at 2.6 r, prefer smooth, feature-free skin
    best, best_score = None, np.inf
    dog = np.abs(ops.gauss(lab[..., 0], max(r / 1.41, 0.7) * 1.6) - ops.gauss(lab[..., 0], max(r / 1.41, 0.7)))
    R = int(round(r * 1.35)) + 1
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        dx, dy = int(round(np.cos(ang) * 2.6 * r)), int(round(np.sin(ang) * 2.6 * r))
        sx, sy = int(round(cx)) + dx, int(round(cy)) + dy
        if sx - R < 0 or sy - R < 0 or sx + R >= w or sy + R >= h:
            continue
        win = (slice(sy - R, sy + R + 1), slice(sx - R, sx + R + 1))
        score = float(dog[win].mean() + 0.5 * np.abs(fine[win]).std())
        if skin is not None:
            score += 10.0 * float(1 - skin[win].mean())
        if score < best_score:
            best, best_score = (dx, dy), score
    out = filled.copy()
    if best is not None:
        donor_fine = np.roll(np.roll(fine, -best[1], axis=0), -best[0], axis=1)
        m = mask.astype(np.float32) / 255.0
        out[..., 0] = filled[..., 0] + donor_fine * m
    return ops.lab2bgr(out)


def edit_mark(work: np.ndarray, x: float, y: float, r: float, mode: str, amount: float,
              skin: np.ndarray | None = None) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Compute the edited patch for one mark. Returns (box, edited_patch, soft_mask) or None."""
    h, w = work.shape[:2]
    R = int(r * 4.5) + 3
    x0, y0, x1, y1 = max(int(x) - R, 0), max(int(y) - R, 0), min(int(x) + R + 1, w), min(int(y) + R + 1, h)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = work[y0:y1, x0:x1]
    sk = skin[y0:y1, x0:x1] if skin is not None else None
    removed = reconstruct(patch, x - x0, y - y0, r, sk)
    soft = np.zeros(patch.shape[:2], np.float32)
    cv2.circle(soft, (int(round(x - x0)), int(round(y - y0))), max(int(round(r * 1.45)), 1), 1.0, -1, cv2.LINE_AA)
    soft = ops.gauss(soft, max(r * 0.3, 0.6))
    if mode == "enhance":
        edited = np.clip(patch + (patch - removed) * 0.6 * amount, 0, 1)
        return (x0, y0, x1, y1), edited, soft
    gain = amount * (1.0 if mode == "remove" else 0.55)
    return (x0, y0, x1, y1), removed, soft * gain
