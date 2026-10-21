"""Canonical-mesh UV space: unwrap a face image into a fixed texture atlas and render atlas data back
onto any frame of the same face.

The atlas is rasterized once (texel → mesh triangle + barycentric weights). Unwrapping a frame is a
single remap through the frame's landmarks; per-texel confidence falls with foreshortening and is
zero on triangles turned away from the camera. Rendering rasterizes the frame's mesh back-to-front
(by landmark depth), so the nose correctly hides the far cheek on turned heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from aevex.ml.face.mesh import canonical_mesh

UV_SIZE = 512


@dataclass(frozen=True)
class UVRaster:
    size: int
    tri: np.ndarray  # (S, S) int32 triangle index, -1 outside the face
    bary: np.ndarray  # (S, S, 3) float32
    uv_px: np.ndarray  # (468, 2) vertex positions in atlas pixels
    iod: float  # inter-ocular distance in atlas pixels (scale reference for band filters)


def _bary(p, a, b, c) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], axis=-1).astype(np.float32)


def _raster(shape: tuple[int, int], pts: np.ndarray, tris: np.ndarray, order: np.ndarray | None = None) -> np.ndarray:
    """Triangle-index image (−1 = none); later triangles in ``order`` overwrite earlier ones."""
    ids = np.zeros(shape, np.uint16)
    for k in (order if order is not None else range(len(tris))):
        cv2.fillConvexPoly(ids, np.round(pts[tris[k]] * 4).astype(np.int32), int(k) + 1, cv2.LINE_8, shift=2)
    return ids.astype(np.int32) - 1


@lru_cache
def uv_raster(size: int = UV_SIZE) -> UVRaster:
    mesh = canonical_mesh()
    uv = mesh.uv[:468] * (size - 1)
    tri = _raster((size, size), uv, mesh.triangles)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    bary = np.zeros((size, size, 3), np.float32)
    sel = tri >= 0
    t = mesh.triangles[tri[sel]]
    bary[sel] = _bary(np.stack([xx[sel], yy[sel]], -1), uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]])
    iod = float(np.linalg.norm(uv[[263, 362]].mean(0) - uv[[33, 133]].mean(0)))
    return UVRaster(size, tri, bary, uv.astype(np.float32), iod)


def _signed_area(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


@lru_cache
def _uv_area() -> np.ndarray:
    r = uv_raster()
    return _signed_area(r.uv_px, canonical_mesh().triangles)


def triangle_confidence(lm_px: np.ndarray) -> np.ndarray:
    """Per-triangle visibility in [0, 1]: front-facing and not foreshortened (relative to this face's own
    frontal triangles); 0 for triangles turned away from the camera."""
    tris = canonical_mesh().triangles
    area = _signed_area(lm_px[:468, :2].astype(np.float64), tris)
    ref = _uv_area()
    ratio = area / np.where(np.abs(ref) < 1e-9, 1e-9, ref)
    front = ratio > 0
    if not front.any():
        return np.zeros(len(tris), np.float32)
    scale = np.percentile(ratio[front], 90)
    return (np.clip(ratio / max(scale, 1e-9), 0, 1) ** 2 * front).astype(np.float32)


def unwrap(img: np.ndarray, lm_px: np.ndarray, size: int = UV_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """(atlas float32 in img's units, confidence (S, S)) for one face image."""
    r = uv_raster(size)
    tris = canonical_mesh().triangles
    sel = r.tri >= 0
    t = tris[np.maximum(r.tri, 0)]
    pts = lm_px[:468, :2].astype(np.float32)
    pos = (r.bary[..., :, None] * pts[t]).sum(axis=2)
    atlas = cv2.remap(img.astype(np.float32), pos[..., 0], pos[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tconf = triangle_confidence(lm_px)
    conf = tconf[np.maximum(r.tri, 0)] * sel
    h, w = img.shape[:2]
    inside = (pos[..., 0] >= 0) & (pos[..., 0] <= w - 1) & (pos[..., 1] >= 0) & (pos[..., 1] <= h - 1)
    # occlusion: a texel is seen only if its own triangle is the frontmost one at its image position
    x0, y0 = np.floor(pts.min(0)).astype(int) - 1
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
    front = np.nonzero(tconf > 0)[0]
    depth = lm_px[:468, 2][tris].mean(1) if lm_px.shape[1] > 2 else np.zeros(len(tris))
    vis_ids = _raster((y1 - y0, x1 - x0), pts.astype(np.float64) - [x0, y0], tris, front[np.argsort(-depth[front])])
    px = np.clip(np.round(pos[..., 0]).astype(int) - x0, 0, x1 - x0 - 1)
    py = np.clip(np.round(pos[..., 1]).astype(int) - y0, 0, y1 - y0 - 1)
    seen = vis_ids[py, px] == r.tri
    seen = cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # tolerate shared triangle edges
    return atlas, (conf * inside * seen).astype(np.float32)


def render(maps: np.ndarray, lm_px: np.ndarray, roi: tuple[int, int, int, int], size: int = UV_SIZE
           ) -> tuple[np.ndarray, np.ndarray]:
    """Sample atlas ``maps`` (S, S[, C]) at every ROI pixel covered by the visible face mesh.

    Returns (values (h, w[, C]) float32, coverage (h, w) in [0, 1] = mesh visibility at that pixel)."""
    r = uv_raster(size)
    tris = canonical_mesh().triangles
    x0, y0, x1, y1 = roi
    pts = lm_px[:468, :2].astype(np.float64) - [x0, y0]
    conf = triangle_confidence(lm_px)
    depth = lm_px[:468, 2][tris].mean(1) if lm_px.shape[1] > 2 else np.zeros(len(tris))
    front = np.nonzero(conf > 0)[0]
    order = front[np.argsort(-depth[front])]  # far (large z) first, near last
    tid = _raster((y1 - y0, x1 - x0), pts, tris, order)
    sel = tid >= 0
    yy, xx = np.nonzero(sel)
    t = tris[tid[sel]]
    b = _bary(np.stack([xx, yy], -1).astype(np.float64), pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]])
    uv = (b[..., None] * r.uv_px[t].astype(np.float64)).sum(1)
    mx = np.full(sel.shape, -1, np.float32)
    my = np.full(sel.shape, -1, np.float32)
    mx[sel], my[sel] = uv[:, 0], uv[:, 1]
    vals = cv2.remap(maps.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cov = np.zeros(sel.shape, np.float32)
    cov[sel] = conf[tid[sel]]
    return vals, cov
