"""Temporal stabilisation of the *correction layer* (edited − original), not of the video itself.

Per face track, the previous frame's correction is warped to the current frame with DIS optical flow
and blended with the current correction where the warp is trustworthy:
  * forward–backward flow consistency (rejects occlusion/disocclusion),
  * photometric agreement of the warped previous frame (rejects expression changes, blinks, lighting).
Because only the correction is blended, the underlying performance is always the current frame's,
which avoids the ghosting of naive frame averaging.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FLOW_IOD = 64.0  # flow computed at a scale where inter-ocular distance ≈ 64 px


@dataclass
class _State:
    gray: np.ndarray  # small-scale grayscale of the full previous ROI
    delta: np.ndarray  # full-res float32 correction in frame coordinates (ROI crop)
    roi: tuple[int, int, int, int]
    scale: float


class CorrectionStabilizer:
    def __init__(self, strength: float = 60.0):
        self.max_w = 0.75 * float(np.clip(strength, 0, 100)) / 100.0
        self.state: dict[int, _State] = {}
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def reset(self) -> None:
        self.state.clear()

    @staticmethod
    def _gray(img: np.ndarray, roi, scale) -> np.ndarray:
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        if crop.dtype != np.uint8:
            crop = (crop >> 8).astype(np.uint8)
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (max(int((x1 - x0) * scale), 8), max(int((y1 - y0) * scale), 8)), interpolation=cv2.INTER_AREA)

    def stabilise(self, track: int, original: np.ndarray, edited: np.ndarray, ctx) -> np.ndarray:
        if self.max_w <= 0:
            return edited
        roi = ctx.roi
        x0, y0, x1, y1 = roi
        scale = min(1.0, FLOW_IOD / max(ctx.iod, 1.0))
        maxv = 255.0 if original.dtype == np.uint8 else 65535.0
        delta = (edited[y0:y1, x0:x1].astype(np.float32) - original[y0:y1, x0:x1].astype(np.float32)) / maxv
        gray = self._gray(original, roi, scale)
        prev = self.state.get(track)
        out_delta = delta
        if prev is not None and abs(prev.scale - scale) / scale < 0.25:
            # previous gray/delta re-expressed in the current ROI's coordinates (ROIs move with the face)
            px0, py0, px1, py1 = prev.roi
            H, W = original.shape[:2]
            canvas_g = np.zeros((int(H * scale) + 2, int(W * scale) + 2), np.uint8)
            gx0, gy0 = int(px0 * scale), int(py0 * scale)
            ph, pw = prev.gray.shape
            canvas_g[gy0:gy0 + ph, gx0:gx0 + pw] = prev.gray[: canvas_g.shape[0] - gy0, : canvas_g.shape[1] - gx0]
            cx0, cy0 = int(x0 * scale), int(y0 * scale)
            prev_g = np.ascontiguousarray(canvas_g[cy0:cy0 + gray.shape[0], cx0:cx0 + gray.shape[1]])
            if prev_g.shape == gray.shape:
                bw = self._dis.calc(gray, prev_g, None)  # current → previous
                fw = self._dis.calc(prev_g, gray, None)
                h, w = gray.shape
                gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                mx, my = gx + bw[..., 0], gy + bw[..., 1]
                fw_at = cv2.remap(fw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e3)
                fb_err = np.linalg.norm(bw + fw_at, axis=2)
                warped_g = cv2.remap(prev_g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                photo_err = np.abs(warped_g.astype(np.float32) - gray.astype(np.float32))
                valid = np.exp(-(fb_err / 0.6) ** 2) * np.exp(-(photo_err / 10.0) ** 2)
                # warp previous full-res delta
                canvas_d = np.zeros((H, W, 3), np.float32)
                canvas_d[py0:py1, px0:px1] = prev.delta
                prev_d = canvas_d[y0:y1, x0:x1]
                full_h, full_w = y1 - y0, x1 - x0
                flow_full = cv2.resize(bw, (full_w, full_h), interpolation=cv2.INTER_LINEAR) / scale
                fx, fy = np.meshgrid(np.arange(full_w, dtype=np.float32), np.arange(full_h, dtype=np.float32))
                warped_d = cv2.remap(prev_d, fx + flow_full[..., 0], fy + flow_full[..., 1], cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                valid_full = cv2.resize(valid, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
                active = (np.abs(delta).max(axis=2) > 1e-4) | (np.abs(warped_d).max(axis=2) > 1e-4)
                wgt = (self.max_w * valid_full * active)[..., None]
                out_delta = delta * (1 - wgt) + warped_d * wgt
        self.state[track] = _State(gray, out_delta, roi, scale)
        result = edited.copy()
        base = original[y0:y1, x0:x1].astype(np.float32) / maxv
        result[y0:y1, x0:x1] = (np.clip(base + out_delta, 0, 1) * maxv + 0.5).astype(original.dtype)
        return result
