"""Multi-face tracking with identity association.

Per frame: existing tracks re-run the landmark network on an ROI predicted from their previous
landmarks plus optical-flow motion; YuNet detections that are not explained by a track start new
observations; new observations are matched to lost tracks by identity embedding (re-entry after
occlusion or a cut) before a new track ID is issued.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from aevex.ml.face.direct import BlendshapeNetwork, FaceDetectorYuNet, LandmarkNetwork, roi_from_landmarks, roi_from_points
from aevex.ml.face.identity import SFaceEmbedder, cosine


@dataclass
class Observation:
    track_id: int
    landmarks: np.ndarray  # (478, 3) pixels
    presence: float
    blendshapes: np.ndarray  # (52,)
    bbox: np.ndarray  # (4,) pixels x0 y0 x1 y1


@dataclass
class _Track:
    id: int
    landmarks: np.ndarray | None = None
    last_frame: int = -1
    embedding: np.ndarray | None = None
    emb_n: int = 0
    frames: int = 0


@dataclass
class TrackerStats:
    detections_unlandmarkable: int = 0
    unlandmarkable_frames: list[int] = field(default_factory=list)
    reidentified: int = 0


def _bbox(lm: np.ndarray) -> np.ndarray:
    p = lm[:468, :2]
    return np.array([*p.min(0), *p.max(0)], np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


FLOW_POINTS = [1, 4, 6, 33, 133, 263, 362, 61, 291, 152, 10, 234, 454, 168, 199, 50, 280]


class FaceTracker:
    def __init__(self, *, detect_every: int = 3, presence_threshold: float = 0.5, reid_threshold: float = 0.42,
                 embed_every: int = 12, use_embeddings: bool = True, min_face_px: float = 24.0):
        self.detector = FaceDetectorYuNet()
        self.net = LandmarkNetwork()
        self.blend = BlendshapeNetwork()
        self.embedder: SFaceEmbedder | None = None
        if use_embeddings:
            try:
                self.embedder = SFaceEmbedder()
            except FileNotFoundError:
                self.embedder = None
        self.detect_every = detect_every
        self.thr = presence_threshold
        self.reid_thr = reid_threshold
        self.embed_every = embed_every
        self.min_face_px = min_face_px
        self.tracks: dict[int, _Track] = {}
        self._next_id = 0
        self._prev_gray: np.ndarray | None = None
        self.stats = TrackerStats()

    # -- helpers -----------------------------------------------------------------------------
    def _flow_shift(self, gray: np.ndarray, lm: np.ndarray) -> np.ndarray:
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            return np.zeros(2, np.float32)
        p0 = lm[FLOW_POINTS, :2].astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.reshape(-1) == 1
        if ok.sum() < 5:
            return np.zeros(2, np.float32)
        return np.median((p1 - p0).reshape(-1, 2)[ok], axis=0)

    def _embed(self, bgr: np.ndarray, lm: np.ndarray) -> np.ndarray | None:
        if self.embedder is None:
            return None
        try:
            return self.embedder.embed(bgr, lm)
        except (ValueError, cv2.error):
            return None

    def _new_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        self.tracks[tid] = _Track(tid)
        return tid

    # -- main --------------------------------------------------------------------------------
    def reset_motion(self) -> None:
        """Scene cut: drop motion state; identities stay available for re-identification."""
        for t in self.tracks.values():
            t.landmarks = None
        self._prev_gray = None

    def process(self, frame_index: int, bgr: np.ndarray, *, cut: bool = False) -> list[Observation]:
        img = bgr if bgr.dtype == np.uint8 else (bgr >> 8).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cut:
            self.reset_motion()
        obs: list[Observation] = []
        lost_any = False
        for t in self.tracks.values():
            if t.landmarks is None:
                continue
            shift = self._flow_shift(gray, t.landmarks)
            roi = roi_from_landmarks(t.landmarks)
            roi.cx += float(shift[0])
            roi.cy += float(shift[1])
            lm, pres = self.net.run(img, roi)
            if pres >= self.thr:
                obs.append(Observation(t.id, lm, pres, self.blend.run(lm), _bbox(lm)))
            else:
                t.landmarks = None
                lost_any = True
        active = {o.track_id for o in obs}
        if frame_index % self.detect_every == 0 or lost_any or not obs or cut:
            for det in self.detector.detect(img):
                if max(det[2], det[3]) < self.min_face_px:
                    continue
                dbox = np.array([det[0], det[1], det[0] + det[2], det[1] + det[3]], np.float32)
                if any(_iou(dbox, o.bbox) > 0.25 for o in obs):
                    continue
                roi = roi_from_points(det[4:6], det[6:8], det[:2] + det[2:4] / 2, max(det[2], det[3]))
                lm, pres = self.net.run(img, roi)
                if pres >= self.thr:
                    lm, pres = self.net.run(img, roi_from_landmarks(lm))
                if pres < self.thr:
                    self.stats.detections_unlandmarkable += 1
                    if not self.stats.unlandmarkable_frames or self.stats.unlandmarkable_frames[-1] != frame_index:
                        self.stats.unlandmarkable_frames.append(frame_index)
                    continue
                box = _bbox(lm)
                if any(_iou(box, o.bbox) > 0.4 for o in obs):
                    continue
                emb = self._embed(img, lm)
                tid = None
                if emb is not None:
                    best, best_sim = None, self.reid_thr
                    for t in self.tracks.values():
                        if t.id in active or t.embedding is None:
                            continue
                        sim = cosine(emb, t.embedding)
                        if sim > best_sim:
                            best, best_sim = t.id, sim
                    if best is not None:
                        tid = best
                        self.stats.reidentified += 1
                if tid is None:
                    tid = self._new_id()
                tr = self.tracks[tid]
                if emb is not None and tr.embedding is None:
                    tr.embedding, tr.emb_n = emb, 1
                active.add(tid)
                obs.append(Observation(tid, lm, pres, self.blend.run(lm), box))
        # de-duplicate tracks that converged onto the same face (keep the older id)
        obs.sort(key=lambda o: o.track_id)
        kept: list[Observation] = []
        for o in obs:
            if all(_iou(o.bbox, k.bbox) < 0.5 for k in kept):
                kept.append(o)
        for o in kept:
            t = self.tracks[o.track_id]
            t.landmarks = o.landmarks
            t.last_frame = frame_index
            t.frames += 1
            if t.frames % self.embed_every == 1 and t.emb_n < 50:
                e = self._embed(img, o.landmarks)
                if e is not None:
                    t.embedding = e if t.embedding is None else (t.embedding * t.emb_n + e) / (t.emb_n + 1)
                    t.embedding /= np.linalg.norm(t.embedding) + 1e-8
                    t.emb_n += 1
        for tid in {o.track_id for o in obs} - {o.track_id for o in kept}:
            self.tracks[tid].landmarks = None
        self._prev_gray = gray
        return kept

    def embeddings(self) -> dict[int, np.ndarray]:
        return {t.id: t.embedding for t in self.tracks.values() if t.embedding is not None}
