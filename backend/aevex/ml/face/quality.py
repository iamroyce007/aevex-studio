"""Per-face image quality metrics (used for track thumbnails, reference ranking and evaluation)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from aevex.ml.face.mesh import FACE_OVAL, interocular


@dataclass
class FaceQuality:
    face_px: float  # inter-ocular distance in source pixels
    sharpness: float  # variance of Laplacian on a 128-px-normalized face crop
    motion_blur: float  # 0 (none) .. 1 (strong): gradient anisotropy
    exposure: float  # mean face luminance 0..1
    contrast: float  # face luminance std 0..1
    clipping: float  # fraction of clipped face pixels (≤2 or ≥253)
    lighting_balance: float  # |left-right| luminance difference 0..1 (0 = even)
    yaw: float
    pitch: float
    roll: float
    expression: float  # 0 neutral .. 1 strong (blink, open jaw, smile)
    presence: float
    occlusion: float  # 0 .. 1 share of the face oval not classified as skin/face (when segmentation available)

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


EXPRESSION_KEYS = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight", "browInnerUp",
                   "mouthPucker", "eyeSquintLeft", "eyeSquintRight")


def expression_intensity(blend: np.ndarray | None) -> float:
    if blend is None or not np.any(blend):
        return 0.0
    from aevex.ml.face.landmarker import _DEFAULT_NAMES

    idx = [_DEFAULT_NAMES.index(k) for k in EXPRESSION_KEYS]
    return float(np.clip(np.max(blend[idx]), 0, 1))


def face_crop_gray(bgr: np.ndarray, lm_px: np.ndarray, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Face-oval crop resized to ``size`` and the oval mask in that crop."""
    pts = lm_px[FACE_OVAL, :2]
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros((size, size), np.uint8), np.zeros((size, size), np.uint8)
    img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pts - [x0, y0]).astype(np.int32)], 255)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA), cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def measure(bgr: np.ndarray, lm_px: np.ndarray, *, scale_to_source: float = 1.0, euler=(0.0, 0.0, 0.0),
            blend: np.ndarray | None = None, presence: float = 1.0, skin_fraction: float | None = None) -> FaceQuality:
    gray, mask = face_crop_gray(bgr, lm_px)
    m = mask > 0
    if m.sum() < 50:
        return FaceQuality(0, 0, 1, 0, 0, 1, 1, *euler, 1, presence, 1)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # Structure tensor anisotropy: motion blur suppresses gradients along one direction.
    jxx, jyy, jxy = float((gx * gx)[m].mean()), float((gy * gy)[m].mean()), float((gx * gy)[m].mean())
    tr = jxx + jyy + 1e-6
    disc = np.sqrt(max((jxx - jyy) ** 2 + 4 * jxy * jxy, 0.0))
    aniso = disc / tr
    g = gray[m].astype(np.float32) / 255.0
    half = gray.shape[1] // 2
    left = gray[:, :half][m[:, :half]].astype(np.float32).mean() / 255 if m[:, :half].any() else 0
    right = gray[:, half:][m[:, half:]].astype(np.float32).mean() / 255 if m[:, half:].any() else 0
    return FaceQuality(
        face_px=interocular(lm_px) * scale_to_source,
        sharpness=float(lap[m].var()),
        motion_blur=float(np.clip((aniso - 0.35) / 0.5, 0, 1)),
        exposure=float(g.mean()),
        contrast=float(g.std()),
        clipping=float(((g <= 2 / 255) | (g >= 253 / 255)).mean()),
        lighting_balance=float(abs(left - right)),
        yaw=euler[0], pitch=euler[1], roll=euler[2],
        expression=expression_intensity(blend),
        presence=presence,
        occlusion=float(1 - skin_fraction) if skin_fraction is not None else 0.0,
    )


def quality_score(q: FaceQuality, *, prefer_neutral: bool = True) -> float:
    """0..1 ranking score. Each term is a soft gate so one bad property sinks the frame."""
    res = np.clip((q.face_px - 20) / 100, 0, 1)
    sharp = np.clip(np.log1p(q.sharpness) / np.log1p(400), 0, 1)
    blur = 1 - q.motion_blur
    expo = np.exp(-((q.exposure - 0.5) / 0.25) ** 2) * (1 - np.clip(q.clipping * 4, 0, 1))
    light = 1 - np.clip(q.lighting_balance * 2.5, 0, 0.8)
    pose = np.exp(-((abs(q.yaw) / 30) ** 2 + (abs(q.pitch) / 25) ** 2))
    expr = 1 - 0.7 * q.expression if prefer_neutral else 1.0
    occ = 1 - np.clip(q.occlusion * 1.5, 0, 1)
    return float(res ** 0.5 * sharp * blur * expo * light * pose * expr * occ * np.clip(q.presence, 0, 1))
