"""Local adjustment brush: each stroke's effect stays inside the stroke and does what it says."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import requires_face_models, requires_testdata
from tests.test_edits import _OneFaceAnalysis, face  # noqa: F401 - fixture

from aevex.ml.feature_tracking.masks import anchor_document
from aevex.ml.imaging import ops
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.schemas.edit import EditDocument

pytestmark = [requires_face_models, requires_testdata]
load_modules()


def stroke(face, effect, ids=(205,), amount=100, radius=0.1, mode="add", sid=None):
    img, ff, _ = face
    h, w = img.shape[:2]
    pts = [(float(ff.landmarks[i, 0]) / w, float(ff.landmarks[i, 1]) / h) for i in ids]
    if len(pts) == 1:
        pts = [pts[0], (pts[0][0] + 0.004, pts[0][1])]
    return {"id": sid or f"{effect}-{mode}", "frame": 0, "mode": mode, "points": pts, "radius": radius, "feather": 0.4,
            "target": effect, "amount": amount}


def run(face, strokes, img=None):
    base, ff, seg = face
    img = base if img is None else img
    doc = EditDocument.model_validate({"modules": {"brush": {"params": {}, "masks": strokes}}})
    anchor_document(doc, _OneFaceAnalysis([ff.landmarks]), img.shape[1], img.shape[0])
    return process_face(img, FaceFrame(0, 0, ff.landmarks, ff.blendshapes), doc, seg, stages=("appearance", "geometry"))


def near(img, ff, idx, r):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    c = ff.landmarks[idx, :2]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 < r * r


def test_empty_brush_is_a_noop(face):
    img = face[0]
    out, _ = run(face, [])
    assert np.array_equal(out, img)


def test_smooth_changes_only_the_painted_area(face):
    img, ff, _ = face
    out, ctx = run(face, [stroke(face, "smooth")])
    ch = np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 2
    inside = near(img, ff, 205, 0.1 * ctx.iod * 2.2)
    assert ch.sum() > 200 and (ch & ~inside).sum() == 0
    L0, L1 = ops.bgr2lab(ops.to_float(img))[..., 0], ops.bgr2lab(ops.to_float(out))[..., 0]
    core = near(img, ff, 205, 0.06 * ctx.iod)
    from aevex.ml.transforms import retouch

    assert retouch.split(L1, ctx.iod).mid[core].std() < retouch.split(L0, ctx.iod).mid[core].std()


def test_lighten_and_darken_change_light_inside(face):
    img, ff, _ = face
    lo, ctx = run(face, [stroke(face, "lighten")])
    dk, _ = run(face, [stroke(face, "darken")])
    core = near(img, ff, 205, 0.05 * ctx.iod)
    L = lambda x: ops.bgr2lab(ops.to_float(x))[..., 0][core].mean()  # noqa: E731
    assert L(lo) > L(img) + 3 and L(dk) < L(img) - 3


def test_heal_removes_a_spot_and_keeps_texture(face):
    img, ff, _ = face
    spotted = img.copy()
    c = tuple(int(v) for v in ff.landmarks[205, :2])
    import cv2

    cv2.circle(spotted, c, 6, (40, 40, 60), -1, cv2.LINE_AA)  # synthetic dark spot
    out, ctx = run(face, [stroke(face, "heal", radius=0.06)], img=spotted)
    spot = near(img, ff, 205, 5)
    ring = near(img, ff, 205, 16) & ~near(img, ff, 205, 10)
    L = lambda x, m: ops.bgr2lab(ops.to_float(x))[..., 0][m]  # noqa: E731
    assert abs(L(out, spot).mean() - L(img, ring).mean()) < 0.35 * abs(L(spotted, spot).mean() - L(img, ring).mean())
    assert L(out, spot).std() > 0.3  # not a flat blob


def test_eraser_cuts_the_effect_out(face):
    img, ff, _ = face
    paint = stroke(face, "lighten", ids=(205, 50, 101), radius=0.12, sid="paint")
    erase = stroke(face, "lighten", ids=(50,), radius=0.06, mode="subtract", sid="erase")
    out, ctx = run(face, [paint, erase])
    L = lambda x, m: ops.bgr2lab(ops.to_float(x))[..., 0][m].mean()  # noqa: E731
    erased, painted = near(img, ff, 50, 0.03 * ctx.iod), near(img, ff, 205, 0.03 * ctx.iod)
    assert L(out, painted) > L(img, painted) + 3
    assert abs(L(out, erased) - L(img, erased)) < 1.0


def test_lift_moves_the_painted_area_up(face):
    _, ff, _ = face
    _, ctx = run(face, [stroke(face, "lift", ids=(172, 136, 150), radius=0.12)])
    d = ctx.extras["geometry_disp"]
    p = np.round(ctx.lm[[136]]).astype(int)[0]
    up = -ctx.regions.ey
    assert float(d[p[1], p[0]] @ up) > 0.01 * ctx.iod
