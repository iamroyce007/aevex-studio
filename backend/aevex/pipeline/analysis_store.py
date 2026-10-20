"""Compact, encrypted per-project analysis data (frame times, cuts, per-face landmarks/pose/blendshapes)."""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from aevex.core.storage import get_storage

Q = 65535.0


@dataclass
class AnalysisBuilder:
    width: int
    height: int
    frame_times: list[float] = field(default_factory=list)
    frame_pts: list[int] = field(default_factory=list)
    scene_scores: list[float] = field(default_factory=list)
    obs_frame: list[int] = field(default_factory=list)
    obs_track: list[int] = field(default_factory=list)
    obs_xy: list[np.ndarray] = field(default_factory=list)
    obs_z: list[np.ndarray] = field(default_factory=list)
    obs_presence: list[float] = field(default_factory=list)
    obs_blend: list[np.ndarray] = field(default_factory=list)
    obs_rvec: list[np.ndarray] = field(default_factory=list)
    obs_tvec: list[np.ndarray] = field(default_factory=list)
    obs_pose_err: list[float] = field(default_factory=list)
    obs_quality: list[float] = field(default_factory=list)

    def add_frame(self, t: float, pts: int, scene_score: float) -> None:
        self.frame_times.append(t)
        self.frame_pts.append(pts)
        self.scene_scores.append(scene_score)

    def add_obs(self, frame: int, track: int, lm_px: np.ndarray, presence: float, blend: np.ndarray,
                rvec: np.ndarray, tvec: np.ndarray, pose_err: float, quality: float) -> None:
        xy = lm_px[:, :2] / np.array([self.width, self.height], np.float32)
        self.obs_frame.append(frame)
        self.obs_track.append(track)
        self.obs_xy.append(np.clip(np.round(xy * Q), 0, Q).astype(np.uint16))
        self.obs_z.append((lm_px[:, 2] / self.width).astype(np.float16))
        self.obs_presence.append(presence)
        self.obs_blend.append(blend.astype(np.float16))
        self.obs_rvec.append(rvec.astype(np.float32))
        self.obs_tvec.append(tvec.astype(np.float32))
        self.obs_pose_err.append(pose_err)
        self.obs_quality.append(quality)

    def to_bytes(self, extra: dict | None = None) -> bytes:
        m = len(self.obs_frame)
        arrays = {
            "width": np.int32(self.width),
            "height": np.int32(self.height),
            "frame_times": np.asarray(self.frame_times, np.float64),
            "frame_pts": np.asarray(self.frame_pts, np.int64),
            "scene_scores": np.asarray(self.scene_scores, np.float32),
            "obs_frame": np.asarray(self.obs_frame, np.int32),
            "obs_track": np.asarray(self.obs_track, np.int16),
            "obs_xy": np.stack(self.obs_xy) if m else np.zeros((0, 478, 2), np.uint16),
            "obs_z": np.stack(self.obs_z) if m else np.zeros((0, 478), np.float16),
            "obs_presence": np.asarray(self.obs_presence, np.float16),
            "obs_blend": np.stack(self.obs_blend) if m else np.zeros((0, 52), np.float16),
            "obs_rvec": np.stack(self.obs_rvec) if m else np.zeros((0, 3), np.float32),
            "obs_tvec": np.stack(self.obs_tvec) if m else np.zeros((0, 3), np.float32),
            "obs_pose_err": np.asarray(self.obs_pose_err, np.float16),
            "obs_quality": np.asarray(self.obs_quality, np.float16),
        }
        for k, v in (extra or {}).items():
            arrays[k] = v
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return buf.getvalue()


class Analysis:
    """Read-only view used by previews and renders."""

    def __init__(self, data: dict[str, np.ndarray]):
        self.width = int(data["width"])
        self.height = int(data["height"])
        self.frame_times = data["frame_times"]
        self.frame_pts = data["frame_pts"]
        self.scene_scores = data["scene_scores"]
        self.obs_frame = data["obs_frame"]
        self.obs_track = data["obs_track"]
        self._xy = data["obs_xy"]
        self._z = data["obs_z"]
        self.obs_presence = data["obs_presence"].astype(np.float32)
        self.obs_blend = data["obs_blend"].astype(np.float32)
        self.obs_rvec = data["obs_rvec"]
        self.obs_tvec = data["obs_tvec"]
        self.obs_pose_err = data["obs_pose_err"].astype(np.float32)
        self.obs_quality = data["obs_quality"].astype(np.float32)
        self.extra = {k: v for k, v in data.items() if k.startswith("x_")}
        order = np.lexsort((self.obs_track, self.obs_frame))
        self._sorted_frames = self.obs_frame[order]
        self._order = order

    @property
    def frame_count(self) -> int:
        return len(self.frame_times)

    def landmarks_norm(self, i: int) -> np.ndarray:
        xy = self._xy[i].astype(np.float32) / Q
        return np.column_stack([xy, self._z[i].astype(np.float32)])

    def landmarks_px(self, i: int, width: int, height: int) -> np.ndarray:
        lm = self.landmarks_norm(i)
        lm[:, 0] *= width
        lm[:, 1] *= height
        lm[:, 2] *= width
        return lm

    def observations_at(self, frame: int) -> list[int]:
        lo = np.searchsorted(self._sorted_frames, frame, "left")
        hi = np.searchsorted(self._sorted_frames, frame, "right")
        return [int(i) for i in self._order[lo:hi]]

    def observation(self, frame: int, track: int) -> int | None:
        for i in self.observations_at(frame):
            if int(self.obs_track[i]) == track:
                return i
        return None

    def track_ids(self) -> list[int]:
        return sorted({int(t) for t in np.unique(self.obs_track)})

    def track_frames(self, track: int) -> np.ndarray:
        return np.sort(self.obs_frame[self.obs_track == track])

    def frame_at_time(self, t: float) -> int:
        i = int(np.searchsorted(self.frame_times, t))
        if i <= 0:
            return 0
        if i >= len(self.frame_times):
            return len(self.frame_times) - 1
        return i if abs(self.frame_times[i] - t) < abs(self.frame_times[i - 1] - t) else i - 1


_cache: OrderedDict[str, Analysis] = OrderedDict()
_lock = threading.Lock()


def save_analysis(key: str, builder: AnalysisBuilder, extra: dict | None = None) -> None:
    get_storage().put_bytes(key, builder.to_bytes(extra), encrypt=True)  # contains biometric-derived data
    with _lock:
        _cache.pop(key, None)


def load_analysis(key: str) -> Analysis:
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    raw = get_storage().get_bytes(key)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        a = Analysis({k: z[k] for k in z.files})
    with _lock:
        _cache[key] = a
        while len(_cache) > 8:
            _cache.popitem(last=False)
    return a


def invalidate(key: str) -> None:
    with _lock:
        _cache.pop(key, None)
