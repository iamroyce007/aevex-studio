"""MediaPipe Face Landmarker adapter (478 landmarks, 52 blendshapes, transformation matrices).

Adapter interface: ``detect(image_bgr, timestamp_ms | None) -> list[FaceObservation]`` with
landmarks normalized to [0,1] image coordinates, so any replacement detector producing the
MediaPipe 478-point topology plugs in unchanged.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from aevex.core.config import get_settings
from aevex.ml.adapters.registry import verified_path

BLENDSHAPE_NAMES: list[str] = []


@dataclass
class FaceObservation:
    landmarks: np.ndarray  # (478, 3) float32: x, y normalized; z relative depth (MediaPipe units)
    blendshapes: np.ndarray  # (52,) float32
    matrix: np.ndarray  # (4, 4) float32 facial transformation matrix (MediaPipe metric space)
    bbox: np.ndarray  # (4,) float32 normalized x0, y0, x1, y1 (landmark extent)
    score: float = 1.0

    def px(self, width: int, height: int) -> np.ndarray:
        out = self.landmarks.copy()
        out[:, 0] *= width
        out[:, 1] *= height
        out[:, 2] *= width
        return out


class MediaPipeFaceLandmarker:
    def __init__(self, *, video: bool, max_faces: int | None = None, min_detection: float = 0.4,
                 min_presence: float = 0.4, min_tracking: float = 0.4):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        s = get_settings()
        delegate = BaseOptions.Delegate.GPU if s.mediapipe_delegate == "gpu" else BaseOptions.Delegate.CPU
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(verified_path("mediapipe_face_landmarker")), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=max_faces or s.max_faces,
            min_face_detection_confidence=min_detection,
            min_face_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._video = video
        self._last_ts = -1
        self._lock = threading.Lock()

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[FaceObservation]:
        if image_bgr.dtype != np.uint8:
            image_bgr = (image_bgr >> 8).astype(np.uint8)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            if self._video:
                ts = int(timestamp_ms or 0)
                if ts <= self._last_ts:
                    ts = self._last_ts + 1
                self._last_ts = ts
                res = self._lm.detect_for_video(img, ts)
            else:
                res = self._lm.detect(img)
        out: list[FaceObservation] = []
        for i, lms in enumerate(res.face_landmarks):
            arr = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
            bs = np.array([c.score for c in res.face_blendshapes[i]], np.float32) if res.face_blendshapes else np.zeros(52, np.float32)
            if not BLENDSHAPE_NAMES and res.face_blendshapes:
                BLENDSHAPE_NAMES.extend(c.category_name for c in res.face_blendshapes[i])
            mat = np.asarray(res.facial_transformation_matrixes[i], np.float32) if res.facial_transformation_matrixes else np.eye(4, dtype=np.float32)
            bbox = np.array([arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()], np.float32)
            out.append(FaceObservation(arr, bs, mat, bbox))
        return out

    def close(self) -> None:
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def blendshape_index(name: str) -> int:
    """Index of a named blendshape (MediaPipe order is stable)."""
    names = BLENDSHAPE_NAMES or _DEFAULT_NAMES
    return names.index(name)


_DEFAULT_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
    "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]
