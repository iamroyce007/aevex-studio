"""Per-frame facial region masks built from landmarks (face-local geometry) + segmentation.

All masks live in a head ROI (``self.roi`` in frame pixels). They are computed at a working scale
(inter-ocular distance ≤ 256 px) and upsampled on demand, which bounds cost and memory for 4K
close-ups. Geometry is expressed in a face-local frame (eye axis ``ex``, face-down ``ey``, unit =
inter-ocular distance or eye width), so masks follow roll, scale and yaw foreshortening.
"""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np

from aevex.ml.face import mesh as M
from aevex.ml.face.segmenter import Segmentation
from aevex.ml.imaging import ops

WORK_IOD = 140.0  # masks are soft; this keeps lash bands ≥ 5 px while bounding cost


def _bezier(p0, p1, p2, n=24):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2


class FaceRegions:
    def __init__(self, frame_shape: tuple[int, ...], lm_px: np.ndarray, seg: Segmentation | None = None):
        fh_, fw_ = frame_shape[:2]
        self.frame_shape = (fh_, fw_)
        self.lm_full = lm_px
        p = lm_px[:468, :2]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        fw, fh = x1 - x0, y1 - y0
        self.face_w, self.face_h = float(fw), float(fh)
        rx0, ry0 = int(max(x0 - 0.9 * fw, 0)), int(max(y0 - 0.9 * fh, 0))
        rx1, ry1 = int(min(x1 + 0.9 * fw, fw_)), int(min(y1 + 1.5 * fh, fh_))
        self.roi = (rx0, ry0, rx1, ry1)
        self.roi_shape = (ry1 - ry0, rx1 - rx0)
        r_eye = lm_px[[33, 133], :2].mean(0)
        l_eye = lm_px[[263, 362], :2].mean(0)
        self.iod_full = float(np.linalg.norm(l_eye - r_eye)) + 1e-6
        self.s = min(1.0, WORK_IOD / self.iod_full)
        self.shape = (max(int(round(self.roi_shape[0] * self.s)), 1), max(int(round(self.roi_shape[1] * self.s)), 1))
        # landmarks in working (ROI, scaled) coordinates
        self.p = (lm_px[:, :2] - [rx0, ry0]) * self.s
        self.iod = self.iod_full * self.s
        ex = (l_eye - r_eye) / self.iod_full
        self.ex = ex.astype(np.float64)
        self.ey = np.array([-ex[1], ex[0]], np.float64)  # face "down"
        self.seg = seg
        self._full_cache: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- helpers
    def P(self, idx) -> np.ndarray:  # noqa: N802
        return self.p[idx]

    def blank(self) -> np.ndarray:
        return np.zeros(self.shape, np.float32)

    def poly(self, pts: np.ndarray) -> np.ndarray:
        m = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(pts) * 4).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=2)
        return m.astype(np.float32) / 255.0

    def thick_line(self, pts: np.ndarray, width: float) -> np.ndarray:
        m = np.zeros(self.shape, np.uint8)
        cv2.polylines(m, [np.round(np.asarray(pts) * 4).astype(np.int32)], False, 255, max(int(round(width)), 1),
                      lineType=cv2.LINE_AA, shift=2)
        return m.astype(np.float32) / 255.0

    def soften(self, m: np.ndarray, rel: float) -> np.ndarray:
        return ops.gauss(m, max(rel * self.iod, 0.5))

    def dilate(self, m: np.ndarray, rel: float) -> np.ndarray:
        r = max(int(round(rel * self.iod)), 1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(m, k)

    def seg_channel(self, name: str) -> np.ndarray | None:
        if self.seg is None:
            return None
        sx0, sy0, sx1, sy1 = self.seg.roi
        rx0, ry0, rx1, ry1 = self.roi
        ch = self.seg.channel(name)
        out = np.zeros(self.roi_shape, np.float32)
        ix0, iy0, ix1, iy1 = max(sx0, rx0), max(sy0, ry0), min(sx1, rx1), min(sy1, ry1)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0] = ch[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0]
        return cv2.resize(out, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_AREA)

    def full(self, name: str) -> np.ndarray:
        """Mask ``name`` at full ROI resolution."""
        if name not in self._full_cache:
            m = getattr(self, name)
            self._full_cache[name] = m if m.shape == self.roi_shape else cv2.resize(m, (self.roi_shape[1], self.roi_shape[0]), interpolation=cv2.INTER_LINEAR)
        return self._full_cache[name]

    def eye_frame(self, side: str):
        lower = M.R_EYE_LOWER if side == "R" else M.L_EYE_LOWER
        upper = M.R_EYE_UPPER if side == "R" else M.L_EYE_UPPER
        outer, inner = self.P(lower[0]), self.P(lower[-1])
        width = float(np.linalg.norm(outer - inner)) + 1e-6
        out_dir = -self.ex if side == "R" else self.ex
        return self.P(lower), self.P(upper), outer, inner, width, out_dir

    def band_below(self, side: str, d1: float, d2: float, ext_out: float = 0.15, ext_in: float = 0.05,
                   medial_only: bool = False) -> np.ndarray:
        lower, _, outer, inner, w, o = self.eye_frame(side)
        lid = lower
        if medial_only:
            lid = lid[len(lid) // 2:]
        lid = np.vstack([lid[0] + o * ext_out * w * (0 if medial_only else 1), lid, lid[-1] - o * ext_in * w])
        top = lid + self.ey * d1 * w
        bot = lid + self.ey * d2 * w
        return self.poly(np.vstack([top, bot[::-1]]))

    # ---------------------------------------------------------------- basic regions
    @cached_property
    def face_oval(self) -> np.ndarray:
        return self.soften(self.poly(self.P(M.FACE_OVAL)), 0.02)

    @cached_property
    def eye_r(self) -> np.ndarray:
        return self.poly(self.P(M.R_EYE))

    @cached_property
    def eye_l(self) -> np.ndarray:
        return self.poly(self.P(M.L_EYE))

    @cached_property
    def eyes(self) -> np.ndarray:
        return np.maximum(self.eye_r, self.eye_l)

    def _iris(self, center: int, ring: list[int], eye: np.ndarray) -> np.ndarray:
        c = self.P(center)
        r = float(np.mean(np.linalg.norm(self.P(ring) - c, axis=1)))
        m = np.zeros(self.shape, np.uint8)
        cv2.circle(m, (int(round(c[0] * 4)), int(round(c[1] * 4))), max(int(round(r * 4)), 1), 255, -1, cv2.LINE_AA, shift=2)
        return (m.astype(np.float32) / 255.0) * eye

    @cached_property
    def iris_r(self) -> np.ndarray:
        return self._iris(M.R_IRIS_CENTER, M.R_IRIS, self.eye_r)

    @cached_property
    def iris_l(self) -> np.ndarray:
        return self._iris(M.L_IRIS_CENTER, M.L_IRIS, self.eye_l)

    @cached_property
    def iris(self) -> np.ndarray:
        return np.maximum(self.iris_r, self.iris_l)

    @cached_property
    def sclera(self) -> np.ndarray:
        return np.clip(self.eyes - self.dilate(self.iris, 0.01), 0, 1)

    def _brow(self, upper, lower) -> np.ndarray:
        return self.poly(np.vstack([self.P(upper), self.P(lower)[::-1]]))

    @cached_property
    def brow_r(self) -> np.ndarray:
        return self._brow(M.R_BROW_UPPER, M.R_BROW_LOWER)

    @cached_property
    def brow_l(self) -> np.ndarray:
        return self._brow(M.L_BROW_UPPER, M.L_BROW_LOWER)

    @cached_property
    def brows(self) -> np.ndarray:
        return np.maximum(self.brow_r, self.brow_l)

    @cached_property
    def lips(self) -> np.ndarray:
        return self.poly(self.P(M.LIPS_OUTER))

    @cached_property
    def mouth_inner(self) -> np.ndarray:
        return self.poly(self.P(M.LIPS_INNER))

    @cached_property
    def nostrils(self) -> np.ndarray:
        hull = cv2.convexHull(self.P([64, 98, 97, 2, 326, 327, 294, 19, 94, 48, 278]).astype(np.float32))
        return self.soften(self.poly(hull.reshape(-1, 2)), 0.02)

    # ---------------------------------------------------------------- skin
    @cached_property
    def forehead(self) -> np.ndarray:
        brow_top = np.vstack([self.P(M.R_BROW_UPPER), self.P(M.L_BROW_UPPER)[::-1]])
        arc = self.P([54, 103, 67, 109, 10, 338, 297, 332, 284])
        hair = self.seg_channel("hair")
        lift = 0.55 if self.seg is not None else 0.2
        top = arc - self.ey * lift * self.iod
        m = self.poly(np.vstack([brow_top, top[::-1]]))
        m = np.clip(m - self.dilate(self.brows, 0.05), 0, 1)
        if self.seg is not None:
            skin = np.clip(self.seg_channel("face_skin") + self.seg_channel("body_skin"), 0, 1)
            above_oval = np.clip(m - self.poly(self.P(M.FACE_OVAL)), 0, 1)
            m = m - above_oval * (1 - skin)
            m = m * (1 - 0.95 * np.clip(hair * 1.5, 0, 1))
        return self.soften(np.clip(m, 0, 1), 0.04)

    @cached_property
    def exclusions(self) -> np.ndarray:
        """Eyes, brows, lips, nostrils (dilated): never touched by skin filters."""
        ex = np.maximum.reduce([self.dilate(self.eyes, 0.05), self.dilate(self.brows, 0.03),
                                self.dilate(self.lips, 0.015), self.nostrils])
        return self.soften(ex, 0.025)

    @cached_property
    def face_skin(self) -> np.ndarray:
        m = np.maximum(self.poly(self.P(M.FACE_OVAL)), self.forehead)
        if self.seg is not None:
            hair, other = self.seg_channel("hair"), self.seg_channel("other")
            m = m * (1 - 0.9 * np.clip(hair * 1.4, 0, 1)) * (1 - 0.8 * np.clip(other * 1.4, 0, 1))
        m = np.clip(m - self.exclusions - self.facial_hair, 0, 1)
        return self.soften(m, 0.03)

    @cached_property
    def lower_face(self) -> np.ndarray:
        """Beard zone: face oval below the nose tip (cheek beard + moustache + chin), nose and lips excluded."""
        oval = self.poly(self.P(M.FACE_OVAL))
        tip = self.P(1)
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]].astype(np.float32)
        below = ((xx - tip[0]) * self.ey[0] + (yy - tip[1]) * self.ey[1]) > 0
        nose = cv2.convexHull(self.P([1, 4, 5, 45, 275, 48, 278, 64, 294, 98, 327, 2, 129, 358, 219, 439]).astype(np.float32))
        nose_m = self.dilate(self.poly(nose.reshape(-1, 2)), 0.03)
        return np.clip(oval * below - nose_m - self.dilate(self.lips, 0.01), 0, 1)

    @cached_property
    def facial_hair(self) -> np.ndarray:
        """Beard/moustache likelihood: brightness differs from (darker or greyer than) and texture exceeds the cheek skin.

        Heuristic (no licensed facial-hair segmenter is integrated); used to protect facial hair from
        skin filters and to describe reference footage. Combined with the segmenter's hair channel.
        """
        img = getattr(self, "_image_small", None)
        zone = self.lower_face
        if img is None or zone.sum() < 20:
            return self.blank()
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[..., 0]
        hp = L - cv2.GaussianBlur(L, (0, 0), max(0.012 * self.iod, 0.6))
        fine_tex = cv2.GaussianBlur(np.abs(hp), (0, 0), max(0.03 * self.iod, 0.8))
        # Skin reference from areas that are skin even on full-bearded people: upper cheeks + forehead.
        ref_zone = (self._ellipse(self.P(117) + self.ey * 0.05 * self.iod, 0.13 * self.iod, 0.08 * self.iod)
                    + self._ellipse(self.P(346) + self.ey * 0.05 * self.iod, 0.13 * self.iod, 0.08 * self.iod)
                    + self._ellipse(self.P(151), 0.25 * self.iod, 0.10 * self.iod)) > 0.5
        if ref_zone.sum() < 10:
            return self.blank()
        l_ref = float(np.median(L[ref_zone]))
        t_ref = float(np.percentile(fine_tex[ref_zone], 30)) + 0.3
        rough = np.clip((fine_tex - 1.6 * t_ref) / (1.5 * t_ref + 0.5), 0, 1)
        rough_strong = np.clip((fine_tex - 2.5 * t_ref) / (2.0 * t_ref + 0.5), 0, 1)
        deviation = np.clip((np.abs(L - l_ref) - 5.0) / 15.0, 0, 1)  # dark OR grey/white hair
        score = cv2.GaussianBlur(np.maximum(rough * deviation, rough_strong), (0, 0), max(0.04 * self.iod, 1.0))
        score = np.clip((score - 0.15) / 0.3, 0, 1)
        if self.seg is not None:
            score = np.maximum(score, np.clip((self.seg_channel("hair") - 0.3) / 0.4, 0, 1))
        return self.soften(score * zone, 0.03)

    # ---------------------------------------------------------------- periorbital
    def _side(self, name: str, side: str) -> np.ndarray:
        return getattr(self, f"{name}_{side.lower()}")

    def _ue(self, d1, d2, side, soft=0.05, **kw) -> np.ndarray:
        m = self.band_below(side, d1, d2, **kw)
        return self.soften(np.clip(m - self.dilate(self.eyes, 0.02), 0, 1), soft)

    @cached_property
    def lash_line_lower(self) -> np.ndarray:
        return np.maximum(self.band_below("R", -0.02, 0.07, 0.0, 0.0), self.band_below("L", -0.02, 0.07, 0.0, 0.0))

    @cached_property
    def under_eye_bag(self) -> np.ndarray:  # puffy lower lid / bag: just below the lash line
        m = np.maximum(self._ue(0.07, 0.38, "R"), self._ue(0.07, 0.38, "L"))
        return m * self.face_skin_soft

    @cached_property
    def tear_trough(self) -> np.ndarray:  # medial lid–cheek groove
        m = np.maximum(self._ue(0.28, 0.58, "R", medial_only=True, ext_in=0.18),
                       self._ue(0.28, 0.58, "L", medial_only=True, ext_in=0.18))
        return m * self.face_skin_soft

    @cached_property
    def orbital_contour(self) -> np.ndarray:  # lower orbital rim shadow band
        m = np.maximum(self._ue(0.45, 0.9, "R", ext_out=0.3), self._ue(0.45, 0.9, "L", ext_out=0.3))
        return m * self.face_skin_soft

    @cached_property
    def under_eye(self) -> np.ndarray:  # full infraorbital zone (dark circles, pigment)
        m = np.maximum(self._ue(0.06, 0.85, "R", ext_out=0.25, soft=0.07), self._ue(0.06, 0.85, "L", ext_out=0.25, soft=0.07))
        return m * self.face_skin_soft

    @cached_property
    def face_skin_soft(self) -> np.ndarray:
        return np.clip(self.face_skin * 1.3, 0, 1)

    def _crows(self, side: str) -> np.ndarray:
        _, _, outer, _, w, o = self.eye_frame(side)
        e = self.ey
        pts = [outer + w * (0.10 * o - 0.30 * e), outer + w * (0.62 * o - 0.50 * e), outer + w * (0.80 * o + 0.08 * e),
               outer + w * (0.58 * o + 0.52 * e), outer + w * (0.10 * o + 0.30 * e)]
        m = np.clip(self.poly(np.array(pts)) - self.dilate(self.eyes, 0.04), 0, 1)
        return self.soften(m, 0.05)

    @cached_property
    def crows_feet(self) -> np.ndarray:
        return np.maximum(self._crows("R"), self._crows("L")) * self.face_skin_soft

    @cached_property
    def lash_line_upper(self) -> np.ndarray:
        out = self.blank()
        for side in ("R", "L"):
            _, upper, _, _, w, _ = self.eye_frame(side)
            top = upper - self.ey * 0.12 * w
            out = np.maximum(out, self.poly(np.vstack([upper + self.ey * 0.02 * w, top[::-1]])))
        return out

    # ---------------------------------------------------------------- folds & contour
    def _nasolabial(self, side: str) -> np.ndarray:
        o = -self.ex if side == "R" else self.ex
        alar = self.P(M.R_ALAR if side == "R" else M.L_ALAR)
        mouth = self.P(M.R_MOUTH if side == "R" else M.L_MOUTH)
        start = alar + o * 0.06 * self.iod - self.ey * 0.02 * self.iod
        end = mouth + o * 0.10 * self.iod + self.ey * 0.12 * self.iod
        mid = (start + end) / 2 + o * 0.10 * self.iod
        return self.thick_line(_bezier(start, mid, end), 0.16 * self.iod)

    @cached_property
    def nasolabial(self) -> np.ndarray:
        m = np.maximum(self._nasolabial("R"), self._nasolabial("L"))
        return self.soften(m, 0.05) * self.face_skin_soft

    def _marionette(self, side: str) -> np.ndarray:
        o = -self.ex if side == "R" else self.ex
        mouth = self.P(M.R_MOUTH if side == "R" else M.L_MOUTH)
        start = mouth + o * 0.04 * self.iod + self.ey * 0.05 * self.iod
        end = start + self.ey * 0.55 * self.iod + o * 0.06 * self.iod
        return self.thick_line(np.vstack([start, (start + end) / 2 + o * 0.03 * self.iod, end]), 0.13 * self.iod)

    @cached_property
    def marionette(self) -> np.ndarray:
        m = np.maximum(self._marionette("R"), self._marionette("L"))
        return self.soften(m, 0.05) * self.face_skin_soft

    @cached_property
    def perioral(self) -> np.ndarray:
        ring = np.clip(self.dilate(self.lips, 0.16) - self.dilate(self.lips, 0.02), 0, 1)
        return self.soften(ring, 0.04) * self.face_skin_soft

    @cached_property
    def smile_lines(self) -> np.ndarray:
        return np.maximum(self.marionette, self.perioral)

    def _ellipse(self, center, rx, ry) -> np.ndarray:
        m = np.zeros(self.shape, np.uint8)
        ang = float(np.degrees(np.arctan2(self.ex[1], self.ex[0])))
        cv2.ellipse(m, (int(round(center[0] * 4)), int(round(center[1] * 4))), (int(rx * 4), int(ry * 4)), ang, 0, 360, 255, -1,
                    cv2.LINE_AA, shift=2)
        return m.astype(np.float32) / 255.0

    @cached_property
    def cheeks(self) -> np.ndarray:
        m = np.maximum(self._ellipse(self.P(M.R_CHEEK) - self.ey * 0.08 * self.iod, 0.36 * self.iod, 0.30 * self.iod),
                       self._ellipse(self.P(M.L_CHEEK) - self.ey * 0.08 * self.iod, 0.36 * self.iod, 0.30 * self.iod))
        m = np.clip(m - self.nasolabial, 0, 1)
        return self.soften(m, 0.08) * self.face_skin_soft

    @cached_property
    def jowls(self) -> np.ndarray:
        center = self.P(M.FACE_OVAL).mean(0)
        out = self.blank()
        for ids in (M.R_JOWL + [149], M.L_JOWL + [378]):
            jaw = self.P(ids)
            inner = jaw + (center - jaw) * 0.28
            outer = jaw - (center - jaw) * 0.06
            out = np.maximum(out, self.poly(np.vstack([outer, inner[::-1]])))
        return self.soften(out, 0.06)

    @cached_property
    def jawline(self) -> np.ndarray:
        return self.soften(self.thick_line(self.P(M.JAW), 0.22 * self.iod), 0.05)

    # ---------------------------------------------------------------- hair & neck
    @cached_property
    def head_zone(self) -> np.ndarray:
        """Ellipse around this person's head (keeps other people's hair out of the hair mask)."""
        c = self.P(M.FACE_OVAL).mean(0) - self.ey * 0.25 * self.face_h * self.s
        m = np.zeros(self.shape, np.uint8)
        ang = float(np.degrees(np.arctan2(self.ex[1], self.ex[0])))
        axes = (int(0.95 * self.face_w * self.s * 4), int(1.15 * self.face_h * self.s * 4))
        cv2.ellipse(m, (int(round(c[0] * 4)), int(round(c[1] * 4))), axes, ang, 0, 360, 255, -1, cv2.LINE_AA, shift=2)
        return self.soften(m.astype(np.float32) / 255.0, 0.2)

    @cached_property
    def ornaments(self) -> np.ndarray:
        """Jewellery and accessories on this person (chains, pendants, earrings, nose pins, collar metal).

        The segmenter's accessory ("other") class finds the larger pieces; on the neck, where thin chains are
        below its 256 px resolution, a pixel test adds structures whose colour is far from this person's skin
        or that glint like metal, with fine contrast. The target footage decides what is jewellery: edits never
        paint over these pixels, the face warp does not drag them, and texture is never cloned from or onto them."""
        img = getattr(self, "_image_small", None)
        out = self.blank()
        if self.seg is not None:
            out = np.maximum(out, np.clip((self.seg_channel("other") - 0.35) / 0.3, 0, 1) * self.dilate(self.head_zone, 0.3))
        if img is not None and self.neck.any():
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            L, a, b = lab[..., 0] * (100 / 255), lab[..., 1] - 128, lab[..., 2] - 128
            core = self.face_skin > 0.8
            if core.sum() > 40:
                ar, br = float(np.median(a[core])), float(np.median(b[core]))
                chroma = np.hypot(a - ar, b - br)
                hp = L - cv2.GaussianBlur(L, (0, 0), max(0.02 * self.iod, 0.6))
                contrast = cv2.GaussianBlur(np.abs(hp), (0, 0), max(0.008 * self.iod, 0.5))
                glint = L - cv2.GaussianBlur(L, (0, 0), max(0.04 * self.iod, 0.8))
                metal = np.maximum(np.clip((chroma - 10) / 10, 0, 1), np.clip((glint - 10) / 12, 0, 1)) * np.clip((contrast - 2) / 4, 0, 1)
                zone = self.dilate(self.neck, 0.1) * (1 - self.dilate(self.facial_hair, 0.02)) * (1 - self.face_skin)  # chains reach past the neck edge
                # A chain is thin: off-skin colour with skin-coloured pixels close by on both sides, so closing the
                # skin-coloured area over small gaps covers it. A collar or a beard is a large region of another
                # colour; closing never fills it, so its edge does not count.
                lr = float(np.median(L[core]))
                skin_like = ((chroma < 12) & (np.abs(L - lr) < 30)).astype(np.float32)
                thin = (1 - self.dilate(1 - self.dilate(skin_like, 0.04), 0.04)) * (1 - skin_like)
                zone = zone * np.clip(self.dilate(thin, 0.004), 0, 1)
                if self.seg is not None:
                    zone = zone * (1 - self.dilate((self.seg_channel("hair") > 0.5).astype(np.float32), 0.02))
                cand = metal * zone
                # jewellery is never a lone speck: drop detections smaller than a short stretch of fine chain
                n, lab_, stats, _ = cv2.connectedComponentsWithStats((cand > 0.5).astype(np.uint8), connectivity=8)
                min_area = max(4.0, (0.02 * self.iod) ** 2)  # self.iod is already at the working scale
                small = np.isin(lab_, [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] < min_area])
                cand[small] = 0
                out = np.maximum(out, cand)
        return np.clip(self.soften(self.dilate(out, 0.008), 0.004) * 1.4, 0, 1)

    @cached_property
    def face_occluders(self) -> np.ndarray:
        """Hair in front of the face that a face warp must not drag: fringes over the forehead and strands hanging
        beside the face. Beards and moustaches (hair on the lower face, which the segmenter also calls hair) move
        with the face, so the face outline below the eyes is excluded."""
        oval = self.dilate(self.poly(self.P(M.FACE_OVAL)), 0.04)
        eye = self.P([33, 263]).mean(0)
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]].astype(np.float32)
        below_eyes = (((xx - eye[0]) * self.ey[0] + (yy - eye[1]) * self.ey[1]) > 0).astype(np.float32)
        return self.soften(np.clip(self.hair - oval * below_eyes, 0, 1), 0.01)

    @cached_property
    def hair(self) -> np.ndarray:
        """Hair connected to this person's head: segments touching the head zone are kept whole (long
        hair past the shoulders stays), other people's hair elsewhere in the crop is dropped."""
        hp = self.seg_channel("hair")
        if hp is None:
            return self.blank()
        m = np.clip((hp - 0.25) / 0.5, 0, 1)
        n, labels = cv2.connectedComponents((hp > 0.4).astype(np.uint8), connectivity=8)
        core = self.head_zone > 0.5
        keep = np.zeros(n, bool)
        keep[np.unique(labels[core & (labels > 0)])] = True
        attached = self.soften(self.dilate(keep[labels].astype(np.float32), 0.04), 0.02)
        return np.clip(m * np.maximum(attached, self.head_zone) - self.dilate(self.eyes, 0.05), 0, 1)

    @cached_property
    def below_jaw(self) -> np.ndarray:
        jaw = self.P(M.JAW)
        drop = self.ey * 1.3 * self.face_h * self.s
        widen = self.ex * 0.25 * self.face_w * self.s
        left_end, right_end = jaw[0], jaw[-1]
        pts = np.vstack([jaw, right_end + widen + drop, left_end - widen + drop])
        return self.poly(pts)

    @cached_property
    def neck(self) -> np.ndarray:
        region = np.clip(self.below_jaw - self.dilate(self.poly(self.P(M.FACE_OVAL)), 0.02), 0, 1)
        body = self.seg_channel("body_skin")
        if body is not None:
            m = region * np.clip((body - 0.2) / 0.5, 0, 1)
        else:
            m = region * self._skin_color_model(region)
        return self.soften(m, 0.03)

    def _skin_color_model(self, region: np.ndarray) -> np.ndarray:
        """Fallback when no segmentation: Mahalanobis distance to face-skin colour (YCrCb chroma)."""
        img = getattr(self, "_image_small", None)
        if img is None:
            return region * 0.0
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        sel = self.face_skin > 0.8
        if sel.sum() < 50:
            return region * 0.0
        cc = ycc[..., 1:][sel]
        mu, cov = cc.mean(0), np.cov(cc.T) + np.eye(2) * 4
        inv = np.linalg.inv(cov)
        d = ycc[..., 1:] - mu
        md = np.einsum("...i,ij,...j->...", d, inv, d)
        return np.clip(1.5 - md / 6.0, 0, 1)

    def attach_image(self, frame_bgr: np.ndarray) -> None:
        """Provide the frame (used by colour fallbacks and debug overlays)."""
        x0, y0, x1, y1 = self.roi
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.dtype != np.uint8:
            crop = (crop >> 8).astype(np.uint8)
        self._image_small = cv2.resize(crop, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_AREA)


REGION_NAMES = [
    "face_skin", "forehead", "under_eye", "under_eye_bag", "tear_trough", "orbital_contour", "crows_feet",
    "nasolabial", "marionette", "perioral", "cheeks", "jowls", "jawline", "brows", "lash_line_upper",
    "lash_line_lower", "iris", "sclera", "lips", "hair", "neck", "facial_hair", "ornaments", "face_occluders",
]

DEBUG_COLORS = {
    "face_skin": (90, 160, 90), "forehead": (60, 200, 200), "under_eye": (200, 120, 255), "under_eye_bag": (255, 80, 200),
    "tear_trough": (255, 200, 60), "orbital_contour": (120, 120, 255), "crows_feet": (60, 140, 255),
    "nasolabial": (255, 120, 60), "marionette": (40, 220, 120), "perioral": (200, 200, 60), "cheeks": (180, 90, 255),
    "jowls": (90, 60, 255), "jawline": (255, 255, 120), "brows": (0, 90, 255), "lash_line_upper": (255, 0, 120),
    "lash_line_lower": (255, 0, 200), "iris": (255, 180, 0), "sclera": (255, 255, 255), "lips": (60, 60, 255),
    "hair": (0, 200, 255), "neck": (255, 120, 120), "facial_hair": (0, 255, 255), "lower_face": (255, 0, 255),
    "ornaments": (0, 215, 255), "face_occluders": (255, 255, 0),
}


def visualize(frame_bgr: np.ndarray, regions: FaceRegions, names: list[str] | None = None, alpha: float = 0.55) -> np.ndarray:
    out = frame_bgr.copy() if frame_bgr.dtype == np.uint8 else (frame_bgr >> 8).astype(np.uint8)
    x0, y0, x1, y1 = regions.roi
    roi = out[y0:y1, x0:x1].astype(np.float32)
    for name in names or REGION_NAMES:
        m = regions.full(name)[..., None] * alpha
        roi = roi * (1 - m) + np.array(DEBUG_COLORS[name], np.float32) * m
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out
