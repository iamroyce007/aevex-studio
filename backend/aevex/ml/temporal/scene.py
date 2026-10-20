"""Shot-boundary detection (content-difference detector in HSV, as popularized by PySceneDetect)."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_THRESHOLD = 27.0


class SceneCutDetector:
    def __init__(self, size: tuple[int, int] = (96, 54)):
        self.size = size
        self._prev: np.ndarray | None = None

    def score(self, bgr: np.ndarray) -> float:
        """Mean absolute HSV difference to the previous frame (0..255). First frame scores 0."""
        img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        if self._prev is None:
            self._prev = hsv
            return 0.0
        d = np.abs(hsv - self._prev)
        d[..., 0] = np.minimum(d[..., 0], 180 - d[..., 0]) * (255 / 90)  # circular hue
        self._prev = hsv
        return float(d.mean())

    def reset(self) -> None:
        self._prev = None


def cuts_from_scores(scores: np.ndarray, sensitivity: float = 50.0) -> np.ndarray:
    """Boolean cut flags. ``sensitivity`` 0..100 maps to a threshold of 45..15 (higher = more cuts)."""
    thr = DEFAULT_THRESHOLD * (1.6 - 1.05 * sensitivity / 100.0)
    s = np.asarray(scores, np.float32)
    # Also require a local spike, so sustained fast motion does not register as many cuts.
    pad = np.pad(s, 3, mode="edge")
    local = np.array([np.median(pad[i : i + 7]) for i in range(len(s))])
    return (s > thr) & (s > 2.5 * local + 3)
