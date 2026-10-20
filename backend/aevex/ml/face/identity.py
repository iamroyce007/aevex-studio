"""Identity embeddings for *within-project / within-character* consistency only.

Default: OpenCV Zoo SFace (Apache-2.0). Embeddings are compared only against the same project's
tracks or the same character's authorized references, never against external galleries.
Similarity is one signal among several; it is never presented as proof of identity.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from aevex.ml.adapters.registry import verified_path
from aevex.ml.face.mesh import ARCFACE_TEMPLATE, five_points

SAME_PERSON_COSINE = 0.363  # OpenCV SFace reference threshold (LFW)


def align_112(bgr: np.ndarray, lm_px: np.ndarray) -> np.ndarray:
    src = five_points(lm_px)
    m, _ = cv2.estimateAffinePartial2D(src, ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if m is None:
        raise ValueError("alignment failed")
    img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
    return cv2.warpAffine(img, m, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class SFaceEmbedder:
    dim = 128

    def __init__(self):
        self._rec = cv2.FaceRecognizerSF.create(str(verified_path("opencv_sface")), "")
        self._lock = threading.Lock()

    def embed_aligned(self, crop112: np.ndarray) -> np.ndarray:
        with self._lock:
            feat = self._rec.feature(crop112).reshape(-1).astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-8)

    def embed(self, bgr: np.ndarray, lm_px: np.ndarray) -> np.ndarray:
        return self.embed_aligned(align_112(bgr, lm_px))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
