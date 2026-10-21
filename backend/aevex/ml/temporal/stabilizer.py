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
    small: np.ndarray  # grayscale of the whole previous frame at ``scale`` (frame-aligned grid)
    delta: np.ndarray  # full-res float32 correction (ROI crop)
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
    def _small(img: np.ndarray, scale: float) -> np.ndarray:
        if img.dtype != np.uint8:
            img = (img >> 8).astype(np.uint8)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        return cv2.resize(g, (max(int(round(w * scale)), 8), max(int(round(h * scale)), 8)), interpolation=cv2.INTER_AREA)

    def stabilise(self, track: int, original: np.ndarray, edited: np.ndarray, ctx) -> np.ndarray:
        if self.max_w <= 0:
            return edited
        roi = ctx.roi
        x0, y0, x1, y1 = roi
        H, W = original.shape[:2]
        prev = self.state.get(track)
        scale = min(1.0, FLOW_IOD / max(ctx.iod, 1.0))
        if prev is not None and abs(prev.scale - scale) / scale < 0.25:
            scale = prev.scale  # same small grid as the previous frame, so the two images are aligned
        else:
            prev = None
        maxv = 255.0 if original.dtype == np.uint8 else 65535.0
        delta = (edited[y0:y1, x0:x1].astype(np.float32) - original[y0:y1, x0:x1].astype(np.float32)) / maxv
        small = self._small(original, scale)
        sx, sy = small.shape[1] / W, small.shape[0] / H  # exact small-grid scale per axis
        out_delta = delta
        if prev is not None and prev.small.shape == small.shape:
            # flow on the small grid around the union of both ROIs (frame-aligned in both images)
            ux0, uy0 = min(x0, prev.roi[0]), min(y0, prev.roi[1])
            ux1, uy1 = max(x1, prev.roi[2]), max(y1, prev.roi[3])
            cx0, cy0 = max(int(np.floor(ux0 * sx)) - 2, 0), max(int(np.floor(uy0 * sy)) - 2, 0)
            cx1, cy1 = min(int(np.ceil(ux1 * sx)) + 2, small.shape[1]), min(int(np.ceil(uy1 * sy)) + 2, small.shape[0])
            cur_g = np.ascontiguousarray(small[cy0:cy1, cx0:cx1])
            prev_g = np.ascontiguousarray(prev.small[cy0:cy1, cx0:cx1])
            bw = self._dis.calc(cur_g, prev_g, None)  # current → previous
            fw = self._dis.calc(prev_g, cur_g, None)
            h, w = cur_g.shape
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            mx, my = gx + bw[..., 0], gy + bw[..., 1]
            fw_at = cv2.remap(fw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e3)
            fb_err = np.linalg.norm(bw + fw_at, axis=2)
            warped_g = cv2.remap(prev_g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            photo_err = np.abs(warped_g.astype(np.float32) - cur_g.astype(np.float32))
            valid = (np.exp(-(fb_err / 0.6) ** 2) * np.exp(-(photo_err / 10.0) ** 2)).astype(np.float32)
            # sample flow and validity exactly at every full-res ROI pixel (pixel centres on the small grid)
            fx, fy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
            u = (fx + 0.5) * sx - 0.5 - cx0
            v = (fy + 0.5) * sy - 0.5 - cy0
            flow = cv2.remap(bw, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            valid_full = cv2.remap(valid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # previous delta lives in frame coordinates; warp it to the current pixels
            canvas_d = np.zeros((H, W, 3), np.float32)
            px0, py0, px1, py1 = prev.roi
            canvas_d[py0:py1, px0:px1] = prev.delta
            warped_d = cv2.remap(canvas_d, fx + flow[..., 0] / sx, fy + flow[..., 1] / sy, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            active = (np.abs(delta).max(axis=2) > 1e-4) | (np.abs(warped_d).max(axis=2) > 1e-4)
            wgt = (self.max_w * valid_full * active)[..., None]
            out_delta = delta * (1 - wgt) + warped_d * wgt
        self.state[track] = _State(small, out_delta, roi, scale)
        result = edited.copy()
        base = original[y0:y1, x0:x1].astype(np.float32) / maxv
        result[y0:y1, x0:x1] = (np.clip(base + out_delta, 0, 1) * maxv + 0.5).astype(original.dtype)
        return result
