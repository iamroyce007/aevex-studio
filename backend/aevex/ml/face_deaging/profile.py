"""Age-profile appearance model: what this person's skin looked like at one age, in UV space.

Built only from the profile's own approved reference frames (same person, natural styling). Each
frame is unwrapped to the canonical UV atlas; bands are computed with confidence-normalised
filtering and divided by local illumination so lighting does not transfer:
  mid   wrinkle/undulation band (0.012–0.05·IOD) / base     → weighted mean over frames
  fine  pore band (< 0.012·IOD) / base                       → best-view frame per texel (keeps pores sharp)
  a,b   chroma deviation from the frame's mean skin colour   → weighted mean (pigmentation pattern)
plus per-texel confidence (coverage × visibility × not facial hair), lighting-relative micro-detail
statistics, and a frontal contour shape (face oval in an eye/nose-aligned frame, units of IOD).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np

from aevex.ml.face import mesh as M
from aevex.ml.face.regions import FaceRegions
from aevex.ml.face_deaging import uv
from aevex.ml.face_deaging.stats import micro_stats
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch

STABLE = [33, 133, 263, 362, 168, 6, 197]  # eye corners + nose bridge: little expression motion
CONTOUR = M.FACE_OVAL
VERSION = 1


@dataclass
class ProfileModel:
    mid: np.ndarray  # (S, S) float32
    fine: np.ndarray  # (S, S) float32
    ab: np.ndarray  # (S, S, 2) float32
    conf: np.ndarray  # (S, S) float32 in [0, 1]
    stats: dict[str, float] = field(default_factory=dict)
    shape: np.ndarray | None = None  # (len(STABLE) + len(CONTOUR), 2) frontal, IOD units
    n_frames: int = 0
    reg: np.ndarray | None = None  # (S, S) uint8 registration image (base-normalised detail)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, version=VERSION, mid=self.mid.astype(np.float16), fine=self.fine.astype(np.float16),
                            ab=self.ab.astype(np.float16), conf=self.conf.astype(np.float16),
                            shape=self.shape if self.shape is not None else np.zeros((0, 2), np.float32),
                            n_frames=self.n_frames, reg=self.reg if self.reg is not None else detail_u8(self.mid + self.fine, self.conf))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes, stats: dict | None = None) -> ProfileModel:
        with np.load(io.BytesIO(data)) as z:
            shape = z["shape"].astype(np.float32)
            return cls(z["mid"].astype(np.float32), z["fine"].astype(np.float32), z["ab"].astype(np.float32),
                       z["conf"].astype(np.float32), dict(stats or {}), shape if len(shape) else None, int(z["n_frames"]),
                       z["reg"] if "reg" in z.files else None)

    def maps(self) -> np.ndarray:
        """(S, S, 5): mid, fine, a, b, conf — rendered together onto a frame."""
        return np.dstack([self.mid, self.fine, self.ab, self.conf]).astype(np.float32)


def blend(a: ProfileModel, b: ProfileModel, w: float) -> ProfileModel:
    """Interpolate two profiles (w = 0 → a, 1 → b), weighting by each texel's confidence."""
    ca, cb = a.conf * (1 - w), b.conf * w
    tot = ca + cb + 1e-6
    mix = lambda x, y: (x * ca[..., None] + y * cb[..., None]) / tot[..., None] if x.ndim == 3 else (x * ca + y * cb) / tot  # noqa: E731
    stats = {k: (1 - w) * a.stats[k] + w * b.stats[k] for k in a.stats if k in b.stats}
    shape = None
    if a.shape is not None and b.shape is not None:
        shape = (1 - w) * a.shape + w * b.shape
    if shape is None:
        shape = a.shape if w < 0.5 else b.shape
    mid, fine, conf = mix(a.mid, b.mid), mix(a.fine, b.fine), (ca + cb).astype(np.float32)
    return ProfileModel(mid, fine, mix(a.ab, b.ab), conf, stats, shape, a.n_frames + b.n_frames, detail_u8(mid + fine, conf))


def frontal_shape(lm_px: np.ndarray) -> np.ndarray:
    """Stable points + face contour in an eye/nose-aligned frame (similarity-normalised, IOD units)."""
    pts = lm_px[:, :2].astype(np.float64)
    r, l = pts[[33, 133]].mean(0), pts[[263, 362]].mean(0)
    iod = np.linalg.norm(l - r) + 1e-9
    ex = (l - r) / iod
    ey = np.array([-ex[1], ex[0]])
    o = (r + l) / 2
    sel = pts[STABLE + CONTOUR] - o
    return np.column_stack([sel @ ex, sel @ ey]) / iod


def _nconv(x: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    num = ops.gauss(x * w, sigma)
    den = ops.gauss(w, sigma)
    return num / (den + 1e-6)


def detail_u8(detail: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Lighting-invariant registration image: base-normalised detail, neutral where unseen."""
    return np.clip(128 + 1200 * detail * (conf > 0.05), 0, 255).astype(np.uint8)


_dis = None


def register(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Dense flow (S, S, 2) such that moving(x + flow(x)) ≈ fixed(x); small residual misalignment of
    landmark-driven unwraps (a few atlas pixels), bounded so it never drags features far."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = _dis.calc(fixed, moving, None)
    flow = cv2.GaussianBlur(flow, (0, 0), 2.0)
    mag = np.linalg.norm(flow, axis=2, keepdims=True)
    return flow * np.minimum(1.0, 6.0 / np.maximum(mag, 1e-6))


def warp(x: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(x.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@dataclass
class _Acc:
    size: int = uv.UV_SIZE
    mid: np.ndarray | None = None
    ab: np.ndarray | None = None
    wsum: np.ndarray | None = None
    fine: np.ndarray | None = None
    best: np.ndarray | None = None
    stats: list[tuple[float, dict]] = field(default_factory=list)
    shapes: list[tuple[float, np.ndarray]] = field(default_factory=list)
    ref: np.ndarray | None = None
    n: int = 0

    def __post_init__(self):
        s = self.size
        self.mid, self.wsum, self.fine, self.best = (np.zeros((s, s), np.float32) for _ in range(4))
        self.ab = np.zeros((s, s, 2), np.float32)


def frame_detail(img: np.ndarray, lm_px: np.ndarray, size: int = uv.UV_SIZE
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """One face image → UV (mid, fine, ab deviation, confidence), illumination-normalised; facial and
    scalp hair carry no confidence. None when too little skin is visible."""
    if lm_px.shape[1] == 2:
        lm_px = np.column_stack([lm_px, np.zeros(len(lm_px), np.float32)])
    atlas, conf = uv.unwrap(ops.to_float(img), lm_px, size)
    from aevex.ml.face.segmenter import head_crop_box, shared_segmenter

    segm = shared_segmenter()  # hair and accessories in a reference must not become "skin" to transfer
    seg = segm.segment(img, head_crop_box(lm_px, img.shape[1], img.shape[0])) if segm is not None else None
    reg = FaceRegions(img.shape, lm_px, seg)
    reg.attach_image(img)
    hair = np.zeros(img.shape[:2], np.float32)
    x0, y0, x1, y1 = reg.roi
    hair[y0:y1, x0:x1] = np.maximum.reduce([reg.full("facial_hair"), reg.full("hair"), reg.full("ornaments")])  # never transfer jewellery
    hair_uv, _ = uv.unwrap(hair, lm_px, size)
    w = conf * np.clip(1 - 1.5 * hair_uv, 0, 1)
    core = w > 0.3
    if w.max() <= 0.05 or core.sum() < 200:
        return None
    lab = ops.bgr2lab(atlas)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    iod = uv.uv_raster(size).iod
    base = _nconv(L, w, retouch.SL * iod)
    g_p = _nconv(L, w, 2 * retouch.SP * iod)
    g_b = _nconv(L, w, 2 * retouch.SB * iod)
    norm = base + 5
    a_s, b_s = _nconv(a, w, retouch.SB * iod), _nconv(b, w, retouch.SB * iod)
    ab = np.dstack([a_s - np.median(a[core]), b_s - np.median(b[core])])
    return (g_p - g_b) / norm, (L - g_p) / norm, ab, w


class ProfileBuilder:
    """Accumulate reference frames one at a time (memory stays constant), then ``finish()``."""

    def __init__(self, size: int = uv.UV_SIZE):
        self.acc = _Acc(size)
        self.r = uv.uv_raster(size)

    def add(self, img: np.ndarray, lm_px: np.ndarray, weight: float = 1.0, yaw: float = 0.0, pitch: float = 0.0) -> bool:
        """Add one face image (uint8 BGR) with its 478 landmarks (x, y[, z] pixels). Returns False if unusable."""
        d = frame_detail(img, lm_px, self.acc.size)
        if d is None:
            return False
        mid, fine, ab, w = d
        if lm_px.shape[1] == 2:
            lm_px = np.column_stack([lm_px, np.zeros(len(lm_px), np.float32)])
        A = self.acc
        reg_img = detail_u8(mid + fine, w)
        if A.ref is None:
            A.ref = reg_img  # frames are added best-first; the first one anchors the atlas alignment
        else:
            flow = register(reg_img, A.ref)
            mid, fine, w = warp(mid, flow), warp(fine, flow), warp(w, flow)
            ab = np.dstack([warp(ab[..., 0], flow), warp(ab[..., 1], flow)])
        wk = (w ** 2) * weight
        A.mid += wk * mid
        A.ab += wk[..., None] * ab
        A.wsum += wk
        better = wk > A.best
        A.fine[better] = fine[better]
        A.best[better] = wk[better]
        try:
            A.stats.append((weight, micro_stats(img, lm_px)))
        except (ValueError, IndexError, ZeroDivisionError):
            pass
        if abs(yaw) < 15 and abs(pitch) < 15:
            A.shapes.append((weight, frontal_shape(lm_px)))
        A.n += 1
        return True

    def finish(self) -> ProfileModel:
        A = self.acc
        if A.n == 0:
            raise ValueError("no usable reference frames")
        den = A.wsum + 1e-6
        conf = (1 - np.exp(-A.wsum / 0.3)).astype(np.float32)
        conf = cv2.erode(conf, np.ones((3, 3), np.uint8))  # atlas borders are unreliable
        stats: dict[str, float] = {}
        keys = {k for _, s in A.stats for k in s}
        for k in keys:
            vals = np.array([s[k] for _, s in A.stats if k in s])
            ws = np.array([w for w, s in A.stats if k in s])
            order = np.argsort(vals)
            cw = np.cumsum(ws[order])
            stats[k] = round(float(vals[order][np.searchsorted(cw, cw[-1] / 2)]), 5)  # weighted median
        shape = None
        if A.shapes:
            ws = np.array([w for w, _ in A.shapes])
            shape = (np.stack([s for _, s in A.shapes]) * ws[:, None, None]).sum(0) / ws.sum()
        mid = A.mid / den
        return ProfileModel(mid, A.fine, A.ab / den[..., None], conf, stats,
                            shape.astype(np.float32) if shape is not None else None, A.n, detail_u8(mid + A.fine, conf))
