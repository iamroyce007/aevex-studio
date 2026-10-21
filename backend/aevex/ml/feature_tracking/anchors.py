"""Attach points to the tracked face: canonical-mesh barycentric anchors (or face-local affine coords).

A point anchored on frame A is re-located on frame B from B's landmarks, so masks, strokes and skin
marks follow expressions and head rotation without per-frame tracking drift.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from aevex.ml.face.mesh import canonical_mesh


@lru_cache
def _tris() -> np.ndarray:
    return canonical_mesh().triangles


def _bary(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], axis=-1)


def face_frame(lm_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    r = lm_px[[33, 133], :2].mean(0)
    l = lm_px[[263, 362], :2].mean(0)
    iod = float(np.linalg.norm(l - r)) + 1e-6
    ex = (l - r) / iod
    ey = np.array([-ex[1], ex[0]])
    return lm_px[1, :2].astype(np.float64), ex, ey, iod


def anchor_point(point: np.ndarray, lm_px: np.ndarray) -> dict:
    """Anchor ``point`` (x, y pixels) to the mesh of ``lm_px``; affine fallback outside the mesh."""
    p = np.asarray(point, np.float64)
    tri = _tris()
    pts = lm_px[:468, :2].astype(np.float64)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    bary = _bary(p[None], a, b, c)
    inside = np.all(bary >= -1e-4, axis=1)
    if inside.any():
        # several overlapping triangles can contain p on strongly turned faces: take the most frontal (largest area)
        idx = np.nonzero(inside)[0]
        area = np.abs(np.cross(b[idx] - a[idx], c[idx] - a[idx]))
        k = int(idx[np.argmax(area)])
        return {"tri": k, "bary": [round(float(x), 6) for x in bary[k]]}
    o, ex, ey, iod = face_frame(lm_px)
    d = p - o
    return {"affine": [round(float(d @ ex / iod), 6), round(float(d @ ey / iod), 6)]}


def locate(anchor: dict, lm_px: np.ndarray) -> tuple[np.ndarray, bool]:
    """Pixel position of an anchor on a frame, and whether its surface faces the camera."""
    if "tri" in anchor:
        t = _tris()[anchor["tri"]]
        pts = lm_px[t, :2].astype(np.float64)
        w = np.asarray(anchor["bary"], np.float64)
        pos = (w[:, None] * pts).sum(0)
        visible = _facing(lm_px, t)
        return pos, visible
    o, ex, ey, iod = face_frame(lm_px)
    u, v = anchor["affine"]
    return o + (u * ex + v * ey) * iod, True


def _facing(lm_px: np.ndarray, t: np.ndarray) -> bool:
    """Front-facing test from the projected winding of the triangle relative to a reference triangle."""
    def cross(q: np.ndarray) -> float:
        return float((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[0, 0]))

    frontal = canonical_mesh().vertices[t, :2] * np.array([1.0, -1.0])  # canonical y-up → image y-down
    ref_sign = np.sign(cross(frontal))
    return bool(ref_sign == 0 or np.sign(cross(lm_px[t, :2])) == ref_sign)


def locate_many(anchors: list[dict], lm_px: np.ndarray) -> np.ndarray:
    return np.array([locate(a, lm_px)[0] for a in anchors]) if anchors else np.zeros((0, 2))
