"""Head-crop semantic segmentation (MediaPipe selfie-multiclass: hair, face-skin, body-skin, clothes, other).

Running the 256×256 model on a head-centred crop instead of the full frame gives usable hair and
neck boundaries for faces that are small in frame.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from aevex.ml.adapters.registry import verified_path

CLASSES = ("background", "hair", "body_skin", "face_skin", "clothes", "other")


@dataclass
class Segmentation:
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels
    probs: np.ndarray  # (h, w, 6) float32 in ROI pixels

    def channel(self, name: str) -> np.ndarray:
        return self.probs[..., CLASSES.index(name)]


def head_crop_box(lm_px: np.ndarray, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    p = lm_px[:468, :2]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    fw, fh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.35 * fh
    side = 2.9 * max(fw, fh)
    bx0, by0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    bx1, by1 = int(min(cx + side / 2, frame_w)), int(min(cy + side / 2, frame_h))
    return bx0, by0, bx1, by1


class MultiClassSegmenter:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(verified_path("mediapipe_selfie_multiclass"))),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._mp = mp
        self._seg = vision.ImageSegmenter.create_from_options(opts)
        self._lock = threading.Lock()

    def segment(self, bgr: np.ndarray, box: tuple[int, int, int, int]) -> Segmentation:
        x0, y0, x1, y1 = box
        crop = bgr[y0:y1, x0:x1]
        if crop.dtype != np.uint8:
            crop = (crop >> 8).astype(np.uint8)
        side = 512
        small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            res = self._seg.segment(img)
        # OpenCV 5 treats >4-channel arrays as N-d, so resize per class.
        probs = np.stack([cv2.resize(m.numpy_view().astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                          for m in res.confidence_masks], axis=-1)
        return Segmentation(box, probs)

    def close(self) -> None:
        self._seg.close()


_shared: MultiClassSegmenter | None = None
_shared_lock = threading.Lock()


def shared_segmenter() -> MultiClassSegmenter | None:
    global _shared
    with _shared_lock:
        if _shared is None:
            try:
                _shared = MultiClassSegmenter()
            except FileNotFoundError:
                return None
        return _shared
