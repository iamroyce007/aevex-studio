"""Per-frame locations of tracked skin features (marks) and manual correction keyframes.

Location = mesh anchor (follows expressions and pose) + manual correction offset (interpolated
between correction keyframes) + a small snap to the blob centre at the feature's scale, smoothed over
time with a One-Euro filter so the edit does not jitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aevex.ml.feature_tracking.anchors import face_frame, locate
from aevex.ml.imaging import ops
from aevex.ml.temporal.landmarks import OneEuro


@dataclass
class FeaturePosition:
    x: float
    y: float
    radius: float
    visible: bool


def correction_offset(corrections: list[dict], frame: int) -> tuple[float, float]:
    """Offset keyframes (inter-ocular units): hold before the first / after the last, linear between."""
    if not corrections:
        return 0.0, 0.0
    cs = sorted(corrections, key=lambda c: c["frame"])
    if frame <= cs[0]["frame"]:
        return cs[0]["dx"], cs[0]["dy"]
    if frame >= cs[-1]["frame"]:
        return cs[-1]["dx"], cs[-1]["dy"]
    for a, b in zip(cs, cs[1:]):
        if a["frame"] <= frame <= b["frame"]:
            t = (frame - a["frame"]) / max(b["frame"] - a["frame"], 1)
            return a["dx"] + (b["dx"] - a["dx"]) * t, a["dy"] + (b["dy"] - a["dy"]) * t
    return 0.0, 0.0


def snap_to_blob(L: np.ndarray, x: float, y: float, r: float, dark: bool = True) -> tuple[float, float]:
    """Move (x, y) to the strongest blob response within 0.6·r (keeps the edit centred on the mark)."""
    R = int(max(r * 2.5, 4))
    h, w = L.shape
    x0, y0, x1, y1 = int(max(x - R, 0)), int(max(y - R, 0)), int(min(x + R + 1, w)), int(min(y + R + 1, h))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return x, y
    patch = L[y0:y1, x0:x1]
    sigma = max(r / 1.41, 0.7)
    resp = ops.gauss(patch, sigma * 1.6) - ops.gauss(patch, sigma)
    if not dark:
        resp = -resp
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = (xx - x) ** 2 + (yy - y) ** 2 <= (0.6 * r + 1) ** 2
    if not near.any():
        return x, y
    resp = np.where(near, resp, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(resp)), resp.shape)
    if not np.isfinite(resp[iy, ix]) or resp[iy, ix] <= 0:
        return x, y
    return float(x0 + ix), float(y0 + iy)


class MarkTracker:
    def __init__(self):
        self.filters: dict[str, OneEuro] = {}

    def reset(self) -> None:
        self.filters.clear()

    def locate(self, feature: dict, lm_px: np.ndarray, frame: int, t: float, L: np.ndarray | None = None,
               origin: tuple[int, int] = (0, 0)) -> FeaturePosition:
        pos, visible = locate(feature["anchor"], lm_px)
        _, ex, ey, iod = face_frame(lm_px)
        dx, dy = correction_offset(feature.get("corrections") or [], frame)
        pos = pos + (dx * ex + dy * ey) * iod
        r = float(feature["radius_rel"]) * iod
        manual_fix = bool(feature.get("corrections"))
        if L is not None and not manual_fix:
            lx, ly = snap_to_blob(L, pos[0] - origin[0], pos[1] - origin[1], r,
                                  dark=feature.get("kind") not in ("wart", "skin_tag", "bump"))
            pos = np.array([lx + origin[0], ly + origin[1]])
        f = self.filters.setdefault(feature["id"], OneEuro(min_cutoff=2.0, beta=0.5))
        pos = f(np.asarray(pos, np.float64), t, scale=iod / 100.0)
        return FeaturePosition(float(pos[0]), float(pos[1]), r, visible)
