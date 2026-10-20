"""Random access to individual decoded frames (proxy or source) with an LRU cache."""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from aevex.core.storage import get_storage
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.frames import FrameDecoder

_lock = threading.Lock()
_frames: OrderedDict[tuple, np.ndarray] = OrderedDict()
MAX_CACHED = 24


class FrameNotFound(LookupError):
    pass


def get_frame(storage_key: str, info: MediaInfo, time_s: float, *, max_side: int | None = None, depth: int = 8,
              frame_tolerance: float | None = None) -> np.ndarray:
    """Decode the frame displayed at ``time_s`` (normalized timeline)."""
    ck = (storage_key, round(time_s, 6), max_side, depth)
    with _lock:
        if ck in _frames:
            _frames.move_to_end(ck)
            return _frames[ck]
    fps = info.video.fps if info.video and info.video.fps else 25.0
    tol = frame_tolerance or 0.5 / fps
    with get_storage().local_copy(storage_key) as path:
        dec = FrameDecoder(path, info, depth=depth, max_side=max_side, square_pixels=True,
                           start_time=max(time_s - 0.5, 0.0), end_time=time_s + 2.0 / fps)
        best, best_d = None, 1e9
        for fr in dec:
            d = abs(fr.time - time_s)
            if d < best_d:
                best, best_d = fr.image.copy(), d
            if fr.time > time_s + tol:
                dec.close()
                break
    if best is None or best_d > max(tol * 2, 0.06):
        raise FrameNotFound(f"no frame at t={time_s:.4f}s")
    with _lock:
        _frames[ck] = best
        while len(_frames) > MAX_CACHED:
            _frames.popitem(last=False)
    return best


def clear_cache(prefix: str | None = None) -> None:
    with _lock:
        for k in [k for k in _frames if prefix is None or k[0].startswith(prefix)]:
            _frames.pop(k, None)
