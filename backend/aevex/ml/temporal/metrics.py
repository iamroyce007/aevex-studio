"""Temporal quality metrics for edited video (used by tests and the evaluation pipeline)."""

from __future__ import annotations

import cv2
import numpy as np


def correction_flicker(originals: list[np.ndarray], edited: list[np.ndarray],
                       rois: list[tuple[int, int, int, int]] | None = None) -> float:
    """Mean motion-compensated change of the correction layer (edited − original) between frames.

    The previous frame's correction is warped to the current frame with optical flow computed on the
    *original* frames, so real motion is not counted; what remains is the edit changing over time
    (flicker, crawling masks, popping). Measured on pixels where either correction is non-zero.
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    errs = []
    prev = prev_img = None
    for k, (img, out) in enumerate(zip(originals, edited)):
        d = out.astype(np.float32) - img.astype(np.float32)
        x0, y0, x1, y1 = rois[k] if rois else (0, 0, img.shape[1], img.shape[0])
        if prev is not None:
            g1 = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            g0 = cv2.cvtColor(prev_img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            f = dis.calc(g1, g0, None)
            h, w = g1.shape
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            warped = cv2.remap(np.ascontiguousarray(prev[y0:y1, x0:x1]), gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR)
            cur = d[y0:y1, x0:x1]
            act = (np.abs(cur).max(2) > 0.5) | (np.abs(warped).max(2) > 0.5)
            if act.any():
                errs.append(float(np.abs(cur - warped)[act].mean()))
        prev, prev_img = d, img
    return float(np.mean(errs)) if errs else 0.0
