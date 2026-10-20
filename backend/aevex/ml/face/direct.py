"""Scale-robust face landmarking: YuNet detection + MediaPipe landmark network on aligned ROIs.

MediaPipe's bundled short-range detector misses small (wide-shot) and strongly turned faces. Here
YuNet (OpenCV Zoo, MIT) proposes faces at any scale, and the MediaPipe face-landmark network
(extracted from ``face_landmarker.task``, Apache-2.0) runs on a rotation-aligned 256×256 crop,
exactly like MediaPipe's own tracking stage. Tracks re-centre their ROI from previous landmarks.
"""

from __future__ import annotations

import threading
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from aevex.core.config import get_settings
from aevex.ml.adapters.registry import verified_path

INPUT = 256
ROI_SCALE = 1.5


@dataclass
class ROI:
    cx: float
    cy: float
    size: float  # side length in pixels
    angle: float  # radians, rotation that makes the eye line horizontal


@lru_cache
def _extracted_landmark_model() -> Path:
    task = verified_path("mediapipe_face_landmarker")
    out_dir = get_settings().models_dir / ".extracted"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "face_landmarks_detector.tflite"
    if not out.exists():
        with zipfile.ZipFile(task) as zf:
            out.write_bytes(zf.read("face_landmarks_detector.tflite"))
    return out


def _yunet_path() -> Path:
    return verified_path("opencv_yunet")


def roi_from_points(right_eye: np.ndarray, left_eye: np.ndarray, center: np.ndarray, extent: float) -> ROI:
    d = left_eye - right_eye
    angle = float(np.arctan2(d[1], d[0]))
    return ROI(float(center[0]), float(center[1]), float(extent * ROI_SCALE), angle)


def roi_from_landmarks(lm_px: np.ndarray) -> ROI:
    pts = lm_px[:468, :2]
    r = pts[[33, 133]].mean(0)
    l = pts[[263, 362]].mean(0)
    angle = float(np.arctan2(l[1] - r[1], l[0] - r[0]))
    c, s = np.cos(-angle), np.sin(-angle)
    rot = (pts - pts.mean(0)) @ np.array([[c, -s], [s, c]], np.float32).T
    w, h = rot.max(0) - rot.min(0)
    mid = (rot.max(0) + rot.min(0)) / 2  # box centre in the eye-aligned frame, mapped back below
    ci, si = np.cos(angle), np.sin(angle)
    center = pts.mean(0) + np.array([mid[0] * ci - mid[1] * si, mid[0] * si + mid[1] * ci])
    return ROI(float(center[0]), float(center[1]), float(max(w, h) * ROI_SCALE), angle)


def _roi_matrix(roi: ROI) -> np.ndarray:
    """Affine mapping image pixels → INPUT×INPUT crop (rotated so the eye line is horizontal)."""
    s = INPUT / roi.size
    c, si = np.cos(-roi.angle) * s, np.sin(-roi.angle) * s
    m = np.array([[c, -si, 0.0], [si, c, 0.0]], np.float64)
    m[:, 2] = np.array([INPUT / 2, INPUT / 2]) - m[:, :2] @ np.array([roi.cx, roi.cy])
    return m


class FaceDetectorYuNet:
    def __init__(self, score_threshold: float = 0.6):
        path = _yunet_path()
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold, 0.3, 5000)
        self._lock = threading.Lock()

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        """(N, 15): x, y, w, h, 5×(x, y) [right eye, left eye, nose, right mouth, left mouth], score."""
        h, w = bgr.shape[:2]
        scale = 1.0
        img = bgr
        if max(h, w) > 1920:  # YuNet cost is linear in pixels; faces stay detectable after this
            scale = 1920 / max(h, w)
            img = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._det.setInputSize((img.shape[1], img.shape[0]))
            _, faces = self._det.detect(img)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32)
        faces[:, :14] /= scale
        return faces


class LandmarkNetwork:
    """MediaPipe 478-point landmark network on aligned crops (thread-safe)."""

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        self._it = Interpreter(model_path=str(_extracted_landmark_model()), num_threads=2)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]["index"]
        outs = {tuple(d["shape"]): d["index"] for d in self._it.get_output_details()}
        self._lm_idx = outs[(1, 1, 1, 1434)]
        self._score_idx = outs[(1, 1, 1, 1)]
        self._lock = threading.Lock()

    def run(self, bgr: np.ndarray, roi: ROI) -> tuple[np.ndarray, float]:
        """Return landmarks in image pixels (478, 3) and presence probability."""
        m = _roi_matrix(roi)
        crop = cv2.warpAffine(bgr, m, (INPUT, INPUT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        with self._lock:
            self._it.set_tensor(self._in, x)
            self._it.invoke()
            raw = self._it.get_tensor(self._lm_idx).reshape(478, 3).astype(np.float64)
            logit = float(self._it.get_tensor(self._score_idx).reshape(-1)[0])
        inv = cv2.invertAffineTransform(m)
        xy = raw[:, :2] @ inv[:, :2].T + inv[:, 2]
        z = raw[:, 2] * (roi.size / INPUT)
        presence = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([xy, z]).astype(np.float32), presence


BLENDSHAPE_SUBSET = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251,
    263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318,
    321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386,
    387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
]  # from mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc


@lru_cache
def _extracted_blendshape_model() -> Path:
    task = verified_path("mediapipe_face_landmarker")
    out = get_settings().models_dir / ".extracted" / "face_blendshapes.tflite"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        with zipfile.ZipFile(task) as zf:
            out.write_bytes(zf.read("face_blendshapes.tflite"))
    return out


class BlendshapeNetwork:
    """52 ARKit-style blendshapes from landmarks in image pixels (matches MediaPipe exactly)."""

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        self._it = Interpreter(model_path=str(_extracted_blendshape_model()), num_threads=1)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]["index"]
        self._out = self._it.get_output_details()[0]["index"]
        self._lock = threading.Lock()

    def run(self, lm_px: np.ndarray) -> np.ndarray:
        pts = lm_px[BLENDSHAPE_SUBSET, :2].astype(np.float32)[None]
        with self._lock:
            self._it.set_tensor(self._in, pts)
            self._it.invoke()
            return self._it.get_tensor(self._out).astype(np.float32).copy()
