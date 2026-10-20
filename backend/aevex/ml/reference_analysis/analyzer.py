"""Reference media analysis: faces → landmarks, pose, quality, aligned crops, identity embeddings.

Works on stills and videos. Videos are sampled (default 4 fps) and tracked; for each track the best
frames per time window are kept so archival films do not explode storage. Nothing here estimates
age from appearance: ages come only from recording dates and verified birth dates.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from aevex.ml.face.identity import align_112
from aevex.ml.face.mesh import ARCFACE_TEMPLATE, five_points
from aevex.ml.face.pose import Camera, estimate_pose
from aevex.ml.face.quality import FaceQuality, measure, quality_score
from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
from aevex.ml.face.tracker import FaceTracker
from aevex.services.media_ingestion.images import load_still
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.frames import FrameDecoder

CROP = 512
# ArcFace 5-point template re-scaled to a 512 crop with head margin (IOD = 30% of width).
_k = (0.30 * CROP) / float(ARCFACE_TEMPLATE[1, 0] - ARCFACE_TEMPLATE[0, 0])
REF_TEMPLATE = (ARCFACE_TEMPLATE - ARCFACE_TEMPLATE.mean(0)) * _k + np.array([CROP / 2, CROP * 0.52], np.float32)


@dataclass
class RefFace:
    frame_index: int
    time_s: float
    track: int
    landmarks: np.ndarray  # (478, 3) source pixels
    landmarks_crop: np.ndarray  # (478, 2) aligned-crop pixels
    crop: np.ndarray  # (512, 512, 3) uint8 aligned face
    embedding: np.ndarray | None
    pose: dict
    quality: FaceQuality
    score: float
    bbox: list[float]
    blendshapes: np.ndarray
    extras: dict = field(default_factory=dict)


def align_crop(bgr: np.ndarray, lm_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, _ = cv2.estimateAffinePartial2D(five_points(lm_px), REF_TEMPLATE, method=cv2.LMEDS)
    if m is None:
        raise ValueError("alignment failed")
    img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
    crop = cv2.warpAffine(img, m, (CROP, CROP), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    pts = lm_px[:, :2] @ m[:, :2].T + m[:, 2]
    return crop, pts.astype(np.float32), m


def _skin_fraction(bgr: np.ndarray, lm: np.ndarray) -> float | None:
    seg = shared_segmenter()
    if seg is None:
        return None
    h, w = bgr.shape[:2]
    s = seg.segment(bgr, head_crop_box(lm, w, h))
    from aevex.ml.face.mesh import FACE_OVAL

    x0, y0, _, _ = s.roi
    mask = np.zeros(s.probs.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(lm[FACE_OVAL, :2] - [x0, y0]).astype(np.int32)], 1)
    if mask.sum() == 0:
        return None
    skin = s.channel("face_skin") + s.channel("body_skin")
    return float(np.clip(skin[mask > 0], 0, 1).mean())


class ReferenceAnalyzer:
    def __init__(self, *, sample_fps: float = 4.0, window_s: float = 1.0, per_window: int = 1, max_faces_kept: int = 300):
        self.tracker = FaceTracker(detect_every=1)
        self.sample_fps = sample_fps
        self.window_s = window_s
        self.per_window = per_window
        self.max_kept = max_faces_kept

    def _face(self, img: np.ndarray, frame_index: int, t: float, ob, cam: Camera) -> RefFace | None:
        try:
            pose = estimate_pose(ob.landmarks, cam)
        except (ValueError, cv2.error):
            return None
        yaw, pitch, roll = pose.euler_deg()
        q = measure(img, ob.landmarks, euler=(yaw, pitch, roll), blend=ob.blendshapes, presence=ob.presence,
                    skin_fraction=_skin_fraction(img, ob.landmarks))
        try:
            crop, lm_crop, _ = align_crop(img, ob.landmarks)
        except ValueError:
            return None
        emb = None
        if self.tracker.embedder is not None:
            try:
                emb = self.tracker.embedder.embed_aligned(align_112(img, ob.landmarks))
            except (ValueError, cv2.error):
                emb = None
        return RefFace(frame_index, t, ob.track_id, ob.landmarks, lm_crop, crop, emb,
                       {"yaw": round(yaw, 2), "pitch": round(pitch, 2), "roll": round(roll, 2), "error": round(pose.error, 4)},
                       q, quality_score(q), [float(v) for v in ob.bbox], ob.blendshapes)

    def analyze_still(self, path: Path) -> list[RefFace]:
        img = load_still(path)
        if img.dtype != np.uint8:
            img = (img >> 8).astype(np.uint8)
        h, w = img.shape[:2]
        if max(h, w) > 2560:
            s = 2560 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cam = Camera.approximate(img.shape[1], img.shape[0])
        faces = [self._face(img, 0, 0.0, ob, cam) for ob in self.tracker.process(0, img, cut=True)]
        return [f for f in faces if f is not None]

    def analyze_video(self, path: Path, info: MediaInfo, *, on_progress: Callable[[float], None] | None = None,
                      should_cancel: Callable[[], bool] | None = None) -> list[RefFace]:
        dec = FrameDecoder(path, info, depth=8, max_side=1280, square_pixels=True)
        cam = Camera.approximate(dec.width, dec.height)
        step = max(1, int(round((info.video.fps or 25) / self.sample_fps))) if info.video else 1
        duration = (info.video.duration or info.duration or 1.0) if info.video else 1.0
        windows: dict[tuple[int, int], list[RefFace]] = {}
        from aevex.ml.temporal.scene import SceneCutDetector

        scene = SceneCutDetector()
        prev_score: list[float] = []
        for fr in dec:
            if fr.index % step:
                continue
            sc = scene.score(fr.image)
            cut = len(prev_score) > 2 and sc > 27 and sc > 2.5 * float(np.median(prev_score[-6:])) + 3
            prev_score.append(sc)
            for ob in self.tracker.process(fr.index, fr.image, cut=cut):
                face = self._face(fr.image, fr.index, fr.time, ob, cam)
                if face is None:
                    continue
                key = (face.track, int(fr.time // self.window_s))
                bucket = windows.setdefault(key, [])
                bucket.append(face)
                bucket.sort(key=lambda f: -f.score)
                del bucket[self.per_window:]
            if on_progress:
                on_progress(min(fr.time / max(duration, 1e-3), 0.99))
            if should_cancel and should_cancel():
                dec.close()
                raise InterruptedError()
        faces = [f for b in windows.values() for f in b]
        faces.sort(key=lambda f: -f.score)
        return faces[: self.max_kept]

    def iter_faces(self, path: Path, info: MediaInfo | None, **kw) -> Iterator[RefFace]:
        if info is not None and info.kind == "video":
            yield from self.analyze_video(path, info, **kw)
        else:
            yield from self.analyze_still(path)
